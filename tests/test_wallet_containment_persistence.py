# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Sequence, restart, simulated write interruption at a commit stage,
state-integrity, and recovery tests for the offline experimental Bitcoin
wallet governance simulator.

Directory flushing is best-effort where supported; these fault-injection tests
simulate write interruptions at commit stages and do not prove durability
through a real power cut.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pytest

from ailee.domains.wallet_governance import (
    ANCHOR_SCHEMA_ID,
    PERSISTENCE_SCHEMA_ID,
    WAL_SCHEMA_ID,
    ContainmentReleaseToken,
    GeometricWalletObserver,
    HmacTestFixtureVerifier,
    IndependentContainmentGuard,
    IntentRecord,
    MigrationState,
    MigrationTransitionEvidence,
    NetworkMode,
    PQKeyPair,
    PQSignatureAlgorithm,
    PersistentWalletSimulator,
    RecoveryRequest,
    ScriptType,
    Secp256k1EcdsaVerifier,
    StandardsPQVerifier,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    WalletDenialReason,
    WalletExecutionOutcome,
    WalletLedgerState,
    WalletPolicyConfig,
    WalletStateIntegrityError,
    WalletStateStore,
)
from ailee.domains.wallet_governance.persistence import (
    ANCHOR_FILENAME,
    STATE_FILENAME,
    WAL_FILENAME,
    _canonical_json_bytes,
    _compute_mac,
    _sha256_hex,
)


def _fresh_addr(tag: str) -> str:
    return f"bcrt1q{tag:<34}".replace(" ", "0")


def _make_tx(
    verifier: HmacTestFixtureVerifier,
    *,
    request_id: str,
    nonce: int,
    input_tag: str,
    change_tag: str,
    recipient_tag: str = "recip",
    input_sats: int = 5_000_000,
    spend_sats: int = 2_000_000,
    fee_sats: int = 2_000,
    tx_vbytes: int = 200,
    policy_version: int = 2,
    network: NetworkMode = NetworkMode.REGTEST,
    recipient_override: Optional[str] = None,
    pubkey_tag: Optional[str] = None,
    created_at_ms: int = 1_780_500_000_000,
) -> WalletCandidateTx:
    key_byte = (pubkey_tag or input_tag).encode("ascii").hex()[:64].ljust(64, "a")
    pubkey_hex = "02" + key_byte[:64]
    recip_addr = recipient_override or _fresh_addr(recipient_tag)
    chg_sats = input_sats - spend_sats - fee_sats
    outputs = [TxOutputSpec(recip_addr, spend_sats, is_change=False)]
    if chg_sats > 0:
        outputs.append(TxOutputSpec(_fresh_addr(change_tag), chg_sats, is_change=True))
    draft = WalletCandidateTx(
        request_id=request_id,
        network=network,
        action_kind=WalletActionKind.SPEND,
        inputs=(
            TxInputSpec(
                txid="cc" * 32,
                vout=0,
                amount_sats=input_sats,
                script_type=ScriptType.P2WPKH_UNEXPOSED,
                pubkey_hex=pubkey_hex,
                address=_fresh_addr(input_tag),
                already_exposed_on_chain=False,
            ),
        ),
        outputs=tuple(outputs),
        fee_sats=fee_sats,
        tx_vbytes=tx_vbytes,
        nonce=nonce,
        created_at_ms=created_at_ms,
        policy_version_claimed=policy_version,
        classical_pubkey_hex=pubkey_hex,
        classical_signature_hex="00",
    )
    sig = verifier.sign(draft.canonical_message_bytes(), pubkey_hex)
    return replace(draft, classical_signature_hex=sig)


def _intent(
    request_id: str,
    *,
    spend_sats: int = 2_000_000,
    max_fee_sats: int = 30_000,
    change_tags: Tuple[str, ...] = ("chg1", "chg2", "chg3", "chg4", "chg5"),
    clean_env: bool = True,
    now_ms: int = 1_780_500_001_000,
) -> IntentRecord:
    return IntentRecord(
        request_id=request_id,
        expected_recipient_address=_fresh_addr("recip"),
        expected_spend_sats=spend_sats,
        max_fee_sats=max_fee_sats,
        owned_change_addresses=tuple(_fresh_addr(t) for t in change_tags),
        required_quorum_approvals=1,
        obtained_quorum_approvals=1,
        environment_attested_clean=clean_env,
        current_time_ms=now_ms,
    )


def _observer() -> GeometricWalletObserver:
    return GeometricWalletObserver(zonotope_scale=0.85, sqrt2_radius_norm=0.70)


def _sim_init(tmp_path: Path, **kwargs: Any) -> PersistentWalletSimulator:
    return PersistentWalletSimulator.initialize(
        tmp_path / "wallet_state",
        classical_verifier=HmacTestFixtureVerifier(),
        geometric_observer=_observer(),
        **kwargs,
    )


def _sim_open(tmp_path: Path, **kwargs: Any) -> PersistentWalletSimulator:
    return PersistentWalletSimulator.open(
        tmp_path / "wallet_state",
        classical_verifier=HmacTestFixtureVerifier(),
        geometric_observer=_observer(),
        **kwargs,
    )


def test_sequence_ledger_and_containment_persist_across_restarts(tmp_path: Path):
    verifier = HmacTestFixtureVerifier()
    sim1 = _sim_init(tmp_path)

    # Step 1: authorized tx1 before restart
    tx1 = _make_tx(
        verifier, request_id="seq-1", nonce=1, input_tag="in1", change_tag="chg1"
    )
    d1 = sim1.evaluate_tx(tx1, _intent("seq-1"))
    assert d1.execution_authorized

    # Restart 1: ledger state persists (replay, nonce rollback, address reuse blocked)
    sim2 = _sim_open(tmp_path)
    assert sim2.status().last_nonce == 1
    assert sim2.status().rolling_spent_sats == 2_000_000

    replay = sim2.evaluate_tx(tx1, _intent("seq-1"))
    assert not replay.execution_authorized
    assert replay.reason is WalletDenialReason.REPLAY_OR_STALE_STATE

    reused = sim2.evaluate_tx(
        _make_tx(
            verifier, request_id="seq-2", nonce=2, input_tag="in1", change_tag="chg2"
        ),
        _intent("seq-2"),
    )
    assert not reused.execution_authorized
    assert reused.reason is WalletDenialReason.UNSAFE_ADDRESS_REUSE

    # Two rejections persisted across restart -> 3rd rejection after another restart latches containment
    assert sim2.status().consecutive_rejections == 2
    assert not sim2.containment.active

    sim3 = _sim_open(tmp_path)
    assert sim3.status().consecutive_rejections == 2
    bad_nonce = sim3.evaluate_tx(
        _make_tx(
            verifier, request_id="seq-3", nonce=1, input_tag="in3", change_tag="chg3"
        ),
        _intent("seq-3"),
    )
    assert not bad_nonce.execution_authorized
    assert bad_nonce.layer4_containment_active
    assert sim3.containment.active

    # Restart 3 & 4: valid transactions remain unconditionally blocked while contained
    for _ in range(2):
        sim_restarted = _sim_open(tmp_path)
        assert sim_restarted.containment.active
        valid_tx = _make_tx(
            verifier,
            request_id="seq-valid-after",
            nonce=5,
            input_tag="in4",
            change_tag="chg4",
        )
        blocked = sim_restarted.evaluate_tx(valid_tx, _intent("seq-valid-after"))
        assert not blocked.execution_authorized
        assert blocked.outcome is WalletExecutionOutcome.CONTAINED
        assert blocked.reason is WalletDenialReason.CONTAINMENT_ACTIVE


def test_bounded_regen_and_migration_anti_rollback_persist_across_restarts(
    tmp_path: Path,
):
    verifier = HmacTestFixtureVerifier()
    tight_observer = GeometricWalletObserver(
        zonotope_scale=0.18, sqrt2_radius_norm=0.25
    )
    sim1 = PersistentWalletSimulator.initialize(
        tmp_path / "wallet_state",
        classical_verifier=verifier,
        geometric_observer=tight_observer,
        enforce_migration_geometry=True,
    )

    # Geometric veto retries attempt 1 (high fee) and succeeds on attempt 2
    def gen(attempt: int) -> WalletCandidateTx:
        fee = 29_000 if attempt == 0 else 2_000
        return _make_tx(
            verifier,
            request_id="regen-1",
            nonce=1,
            input_tag="rin1",
            change_tag="chg1",
            fee_sats=fee,
            tx_vbytes=200,
        )

    dec, attempts = sim1.process_with_bounded_regen(gen, _intent("regen-1"))
    assert dec.execution_authorized and attempts == 2

    # Advance PQC migration state to QUANTUM_RESISTANT_CONFIGURATION before restart
    nominal_5d = (0.05, 0.05, 0.0, 0.1, 0.05)

    def ev(target: MigrationState, token=None) -> MigrationTransitionEvidence:
        return MigrationTransitionEvidence(
            target_state=target,
            classical_sig_valid=True,
            pq_sig_valid=True,
            intent_verified=True,
            environment_clean=True,
            destination_script=ScriptType.BIP360_P2MR_SIMULATED,
            pq_keys_registered=True,
            exposed_utxos_remaining=0,
            operational_state_5d=nominal_5d,
            containment_release_token=token,
        )

    for target in (
        MigrationState.EXPOSURE_ASSESSMENT,
        MigrationState.MIGRATION_PREPARATION,
        MigrationState.HYBRID_AUTHORIZATION,
        MigrationState.MIGRATION_VERIFICATION,
        MigrationState.QUANTUM_RESISTANT_CONFIGURATION,
    ):
        assert sim1.transition_migration(ev(target)).executed

    # Restart and attempt rollback to CLASSICAL_OPERATION -> blocked and latched
    sim2 = PersistentWalletSimulator.open(
        tmp_path / "wallet_state",
        classical_verifier=verifier,
        geometric_observer=tight_observer,
        enforce_migration_geometry=True,
    )
    assert (
        sim2.status().migration_state is MigrationState.QUANTUM_RESISTANT_CONFIGURATION
    )
    assert sim2.status().prohibited_classical_locked

    rollback_dec = sim2.transition_migration(ev(MigrationState.CLASSICAL_OPERATION))
    assert not rollback_dec.executed
    assert rollback_dec.reason == "UNSAFE_ROLLBACK_ATTEMPT"
    assert rollback_dec.containment_active

    # Restart again: containment and rollback lock remain active
    sim3 = PersistentWalletSimulator.open(
        tmp_path / "wallet_state",
        classical_verifier=verifier,
        geometric_observer=tight_observer,
        enforce_migration_geometry=True,
    )
    assert sim3.containment.active
    assert sim3.status().migration_state is MigrationState.CONTAINMENT
    assert sim3.status().prohibited_classical_locked


def _assert_fresh_blocked_recover_once_and_no_reuse(
    tmp_path: Path,
    verifier: HmacTestFixtureVerifier,
    *,
    blocked_nonce: int,
    rem_nonce: int,
    post_rec_nonce: int,
    second_trigger_nonce: int,
    prior_token: Optional[ContainmentReleaseToken] = None,
) -> None:
    """Verify containment on fresh simulator instances, recover once, and block reuse."""
    for idx in range(2):
        sim_fresh = _sim_open(tmp_path)
        assert sim_fresh.containment.active
        assert sim_fresh.status().integrity_compromised
        req_id = f"fresh-blocked-{blocked_nonce}-{idx}"
        blocked = sim_fresh.evaluate_tx(
            _make_tx(
                verifier,
                request_id=req_id,
                nonce=blocked_nonce + idx,
                input_tag=f"fb{blocked_nonce}_{idx}",
                change_tag="chg1",
            ),
            _intent(req_id),
        )
        assert not blocked.execution_authorized
        assert blocked.outcome is WalletExecutionOutcome.CONTAINED
        assert blocked.reason is WalletDenialReason.CONTAINMENT_ACTIVE

    sim_rec = _sim_open(tmp_path)
    if prior_token is not None:
        prior_denied = sim_rec.recover_containment(RecoveryRequest(token=prior_token))
        assert not prior_denied.recovered and prior_denied.containment_active

    # Ordinary recovery token (without integrity remediation ack) MUST fail
    normal_token = sim_rec.issue_release_token(
        "sec-ops", rem_nonce - 1, integrity_remediation=False
    )
    denied = sim_rec.recover_containment(RecoveryRequest(token=normal_token))
    assert not denied.recovered and denied.containment_active

    # Fresh authorized remediation request succeeds once
    rem_token = sim_rec.issue_release_token(
        "sec-ops", rem_nonce, integrity_remediation=True
    )
    recovered = sim_rec.recover_containment(
        RecoveryRequest(
            token=rem_token,
            environment_attested_clean=True,
            explicit_authorization=True,
            acknowledge_integrity_fault=True,
        )
    )
    assert recovered.recovered and not recovered.containment_active

    # Fresh instance allows valid execution and rejects immediate token reuse
    sim_clean = _sim_open(tmp_path)
    assert not sim_clean.containment.active
    post_id = f"post-rec-{post_rec_nonce}"
    assert sim_clean.evaluate_tx(
        _make_tx(
            verifier,
            request_id=post_id,
            nonce=post_rec_nonce,
            input_tag=f"pr{post_rec_nonce}",
            change_tag="chg4",
        ),
        _intent(post_id),
    ).execution_authorized

    reuse_clean = sim_clean.recover_containment(
        RecoveryRequest(token=rem_token, acknowledge_integrity_fault=True)
    )
    assert not reuse_clean.recovered
    assert reuse_clean.reason == "CONTAINMENT_NOT_ACTIVE"

    # Re-trigger containment and confirm reused remediation token still fails on fresh instance
    bad_id = f"retrigger-{second_trigger_nonce}"
    bad_tx = replace(
        _make_tx(
            verifier,
            request_id=bad_id,
            nonce=second_trigger_nonce,
            input_tag=f"rt{second_trigger_nonce}",
            change_tag="chg5",
        ),
        classical_signature_hex="deadbeef",
    )
    assert sim_clean.evaluate_tx(bad_tx, _intent(bad_id)).layer4_containment_active

    sim_recontained = _sim_open(tmp_path)
    assert sim_recontained.containment.active
    reuse_contained = sim_recontained.recover_containment(
        RecoveryRequest(token=rem_token, acknowledge_integrity_fault=True)
    )
    assert not reuse_contained.recovered and reuse_contained.containment_active
    assert reuse_contained.reason == "INVALID_OR_REPLAYED_RELEASE_TOKEN"


@pytest.mark.parametrize("fail_on_replace_call", [1, 2, 3, 4])
def test_simulated_write_interruption_at_commit_stage_blocks_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_on_replace_call: int
):
    verifier = HmacTestFixtureVerifier()
    sim1 = _sim_init(tmp_path)

    # First committed tx succeeds
    tx1 = _make_tx(
        verifier, request_id="ok-1", nonce=1, input_tag="in1", change_tag="chg1"
    )
    assert sim1.evaluate_tx(tx1, _intent("ok-1")).execution_authorized

    # Inject simulated write interruption on tx2 at a specific commit stage:
    # 1 = WAL pending replace, 2 = state replace, 3 = anchor replace, 4 = WAL commit clear
    real_replace = os.replace
    calls = {"count": 0}

    def flaky_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        calls["count"] += 1
        if calls["count"] == fail_on_replace_call:
            raise OSError(
                f"simulated write interruption at commit stage #{fail_on_replace_call}"
            )
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    tx2 = _make_tx(
        verifier, request_id="ok-2", nonce=2, input_tag="in2", change_tag="chg2"
    )
    interrupted_dec = sim1.evaluate_tx(tx2, _intent("ok-2"))
    monkeypatch.undo()

    # In-memory simulator MUST fail closed and NOT authorize unpersisted tx2
    assert not interrupted_dec.execution_authorized
    assert interrupted_dec.outcome is WalletExecutionOutcome.CONTAINED
    assert sim1.containment.active
    assert "ok-2" not in sim1.ledger.seen_request_ids

    _assert_fresh_blocked_recover_once_and_no_reuse(
        tmp_path,
        verifier,
        blocked_nonce=3,
        rem_nonce=11,
        post_rec_nonce=4,
        second_trigger_nonce=5,
    )


@pytest.mark.parametrize("fail_on_replace_call", [1, 2, 3, 4])
def test_simulated_write_interruption_during_containment_trigger_blocks_fresh_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_on_replace_call: int
):
    verifier = HmacTestFixtureVerifier()
    sim1 = _sim_init(tmp_path)

    real_replace = os.replace
    calls = {"count": 0}

    def flaky_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        calls["count"] += 1
        if calls["count"] == fail_on_replace_call:
            raise OSError(
                f"simulated write interruption during containment commit stage #{fail_on_replace_call}"
            )
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    down_tx = _make_tx(
        verifier,
        request_id="down-int",
        nonce=1,
        input_tag="in1",
        change_tag="chg1",
        policy_version=1,
    )
    interrupted_dec = sim1.evaluate_tx(down_tx, _intent("down-int"))
    monkeypatch.undo()

    assert not interrupted_dec.execution_authorized
    assert interrupted_dec.outcome is WalletExecutionOutcome.CONTAINED
    assert sim1.containment.active

    _assert_fresh_blocked_recover_once_and_no_reuse(
        tmp_path,
        verifier,
        blocked_nonce=2,
        rem_nonce=11,
        post_rec_nonce=3,
        second_trigger_nonce=4,
    )


def test_simulated_write_interruption_during_file_fsync_blocks_fresh_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    verifier = HmacTestFixtureVerifier()
    sim1 = _sim_init(tmp_path)

    real_fsync = os.fsync

    def fail_first_fsync(fd: int) -> None:
        raise OSError("simulated write interruption during staging file fsync")

    monkeypatch.setattr(os, "fsync", fail_first_fsync)
    tx1 = _make_tx(
        verifier, request_id="fsync-int", nonce=1, input_tag="in1", change_tag="chg1"
    )
    interrupted_dec = sim1.evaluate_tx(tx1, _intent("fsync-int"))
    monkeypatch.undo()
    assert real_fsync is os.fsync

    assert not interrupted_dec.execution_authorized
    assert interrupted_dec.outcome is WalletExecutionOutcome.CONTAINED
    assert sim1.containment.active
    assert "fsync-int" not in sim1.ledger.seen_request_ids

    _assert_fresh_blocked_recover_once_and_no_reuse(
        tmp_path,
        verifier,
        blocked_nonce=2,
        rem_nonce=11,
        post_rec_nonce=3,
        second_trigger_nonce=4,
    )


def test_truncated_or_missing_or_rolled_back_state_keeps_execution_blocked(
    tmp_path: Path,
):
    verifier = HmacTestFixtureVerifier()

    # 1. Opening an uninitialized/empty directory fails closed
    sim_missing = _sim_open(tmp_path)
    assert sim_missing.containment.active
    assert sim_missing.status().containment_reason == "missing_state_directory"
    assert not sim_missing.evaluate_tx(
        _make_tx(
            verifier, request_id="m-1", nonce=1, input_tag="in1", change_tag="chg1"
        ),
        _intent("m-1"),
    ).execution_authorized

    # 2. Initialize a real wallet, authorize tx1, save snapshot before containment
    state_dir = tmp_path / "wallet_real"
    sim = PersistentWalletSimulator.initialize(
        state_dir, classical_verifier=verifier, geometric_observer=_observer()
    )
    tx1 = _make_tx(
        verifier, request_id="r-1", nonce=1, input_tag="in1", change_tag="chg1"
    )
    assert sim.evaluate_tx(tx1, _intent("r-1")).execution_authorized
    pre_containment_snapshot = (state_dir / STATE_FILENAME).read_bytes()

    # Calling initialize(..., exist_ok=False) over existing wallet fails closed
    with pytest.raises(WalletStateIntegrityError):
        PersistentWalletSimulator.initialize(
            state_dir, classical_verifier=verifier, exist_ok=False
        )

    # Trigger containment via bad signature
    bad_tx = replace(
        _make_tx(
            verifier, request_id="r-bad", nonce=2, input_tag="in2", change_tag="chg2"
        ),
        classical_signature_hex="deadbeef",
    )
    assert sim.evaluate_tx(bad_tx, _intent("r-bad")).layer4_containment_active

    # Attacker attempts state rollback by overwriting wallet_state.json with seq=2 snapshot
    (state_dir / STATE_FILENAME).write_bytes(pre_containment_snapshot)
    sim_rb = PersistentWalletSimulator.open(state_dir, classical_verifier=verifier)
    assert sim_rb.containment.active
    assert sim_rb.status().integrity_compromised
    assert (
        sim_rb.status().containment_reason == "inconsistent_persisted_state_or_rollback"
    )
    assert not sim_rb.evaluate_tx(
        _make_tx(
            verifier,
            request_id="r-after-rb",
            nonce=3,
            input_tag="in3",
            change_tag="chg3",
        ),
        _intent("r-after-rb"),
    ).execution_authorized

    # Recover cleanly first and verify fresh instance blocks reuse
    rem_token = sim_rb.issue_release_token("sec-ops", 1, integrity_remediation=True)
    assert sim_rb.recover_containment(
        RecoveryRequest(token=rem_token, acknowledge_integrity_fault=True)
    ).recovered
    sim_rb_fresh = PersistentWalletSimulator.open(
        state_dir, classical_verifier=verifier
    )
    assert not sim_rb_fresh.containment.active
    assert not sim_rb_fresh.recover_containment(
        RecoveryRequest(token=rem_token, acknowledge_integrity_fault=True)
    ).recovered

    # 3. Truncated primary state file keeps execution blocked on fresh instance
    (state_dir / STATE_FILENAME).write_bytes(b'{"schema_id": "truncated')
    sim_trunc = PersistentWalletSimulator.open(state_dir, classical_verifier=verifier)
    assert sim_trunc.containment.active
    assert sim_trunc.status().containment_reason == "corrupted_persisted_state"
    assert not sim_trunc.evaluate_tx(
        _make_tx(
            verifier, request_id="t-blk", nonce=3, input_tag="in3", change_tag="chg3"
        ),
        _intent("t-blk"),
    ).execution_authorized

    # 4. Deleting state file mid-session catches missing state before execution and on restart
    rem_tok2 = sim_trunc.issue_release_token("sec-ops", 2, integrity_remediation=True)
    assert sim_trunc.recover_containment(
        RecoveryRequest(token=rem_tok2, acknowledge_integrity_fault=True)
    ).recovered
    (state_dir / STATE_FILENAME).unlink()
    mid_session_blocked = sim_trunc.evaluate_tx(
        _make_tx(
            verifier, request_id="mid-del", nonce=4, input_tag="in4", change_tag="chg4"
        ),
        _intent("mid-del"),
    )
    assert not mid_session_blocked.execution_authorized
    assert mid_session_blocked.outcome is WalletExecutionOutcome.CONTAINED
    assert sim_trunc.status().integrity_compromised

    sim_mid_fresh = PersistentWalletSimulator.open(
        state_dir, classical_verifier=verifier
    )
    assert sim_mid_fresh.containment.active
    assert sim_mid_fresh.status().integrity_compromised
    assert not sim_mid_fresh.evaluate_tx(
        _make_tx(
            verifier,
            request_id="mid-del-fresh",
            nonce=5,
            input_tag="in5",
            change_tag="chg5",
        ),
        _intent("mid-del-fresh"),
    ).execution_authorized
    assert not sim_mid_fresh.recover_containment(
        RecoveryRequest(token=rem_tok2, acknowledge_integrity_fault=True)
    ).recovered


def test_semantically_inconsistent_signed_state_fails_closed(tmp_path: Path):
    verifier = HmacTestFixtureVerifier()
    secret = b"test-secret-key"
    integrity_key = b"ailee-state-store-key/v1:" + secret

    def write_custom_bundle(
        sub: str,
        *,
        cont_overrides: Optional[Dict[str, Any]] = None,
        mig_overrides: Optional[Dict[str, Any]] = None,
        ledger_overrides: Optional[Dict[str, Any]] = None,
        anchor_overrides: Optional[Dict[str, Any]] = None,
    ) -> Path:
        sdir = tmp_path / sub
        sdir.mkdir(parents=True, exist_ok=True)
        body: Dict[str, Any] = {
            "schema_id": PERSISTENCE_SCHEMA_ID,
            "wallet_id": "w1",
            "state_seq": 2,
            "ledger": {
                "exposed_pubkeys": [],
                "used_addresses": [],
                "seen_request_ids": [],
                "last_nonce": 0,
                "rolling_spent_sats": 0,
                **(ledger_overrides or {}),
            },
            "containment": {
                "latched": False,
                "reason": None,
                "consecutive_rejections": 0,
                "containment_epoch": 0,
                "last_release_nonce": 0,
                "integrity_compromised": False,
                "failed_recovery_attempts": 0,
                **(cont_overrides or {}),
            },
            "migration": {
                "state": MigrationState.CLASSICAL_OPERATION.value,
                "prohibited_classical_locked": False,
                **(mig_overrides or {}),
            },
        }
        payload_sha = _sha256_hex(_canonical_json_bytes(body))
        state_mac = _compute_mac(
            integrity_key, "ailee-wallet-state-mac/v1", {"payload_sha256": payload_sha}
        )
        (sdir / STATE_FILENAME).write_bytes(
            _canonical_json_bytes(
                {**body, "payload_sha256": payload_sha, "mac_hex": state_mac}
            )
        )
        anchor_body = {
            "schema_id": ANCHOR_SCHEMA_ID,
            "wallet_id": "w1",
            "committed_seq": 2,
            "committed_digest": payload_sha,
            "containment_epoch": body["containment"]["containment_epoch"],
            "last_release_nonce": body["containment"]["last_release_nonce"],
            "prohibited_classical_locked": body["migration"][
                "prohibited_classical_locked"
            ],
            **(anchor_overrides or {}),
        }
        anchor_mac = _compute_mac(
            integrity_key, "ailee-wallet-anchor-mac/v1", anchor_body
        )
        (sdir / ANCHOR_FILENAME).write_bytes(
            _canonical_json_bytes({**anchor_body, "mac_hex": anchor_mac})
        )
        wal_body = {
            "schema_id": WAL_SCHEMA_ID,
            "wallet_id": "w1",
            "status": "COMMITTED",
            "committed_seq": 2,
            "committed_digest": payload_sha,
        }
        wal_mac = _compute_mac(integrity_key, "ailee-wallet-wal-mac/v1", wal_body)
        (sdir / WAL_FILENAME).write_bytes(
            _canonical_json_bytes({**wal_body, "mac_hex": wal_mac})
        )
        return sdir

    inconsistent_cases = [
        (
            "latched_without_mig_containment",
            {"latched": True, "reason": "x", "containment_epoch": 1},
            None,
            None,
        ),
        (
            "mig_containment_without_latch",
            None,
            {"state": MigrationState.CONTAINMENT.value},
            None,
        ),
        (
            "locked_classical_in_classical_state",
            None,
            {"prohibited_classical_locked": True},
            None,
        ),
        ("unlatched_with_3_rejections", {"consecutive_rejections": 3}, None, None),
        ("negative_last_nonce", None, None, {"last_nonce": -1}),
        ("bool_last_nonce", None, None, {"last_nonce": True}),
        ("integrity_comp_unlatched", {"integrity_compromised": True}, None, None),
    ]
    for name, c_ov, m_ov, l_ov in inconsistent_cases:
        sdir = write_custom_bundle(
            name, cont_overrides=c_ov, mig_overrides=m_ov, ledger_overrides=l_ov
        )
        sim = PersistentWalletSimulator.open(
            sdir,
            wallet_id="w1",
            classical_verifier=verifier,
            authority_secret=secret,
            integrity_key=integrity_key,
        )
        assert sim.containment.active, f"{name} failed to latch containment"
        assert (
            sim.status().integrity_compromised
        ), f"{name} did not mark integrity compromised"
        dec = sim.evaluate_tx(
            _make_tx(
                verifier,
                request_id=f"tx-{name}",
                nonce=1,
                input_tag="in1",
                change_tag="chg1",
            ),
            _intent(f"tx-{name}"),
        )
        assert (
            not dec.execution_authorized
            and dec.outcome is WalletExecutionOutcome.CONTAINED
        )


def test_repeated_recovery_requests_and_explicit_authorization_enforcement(
    tmp_path: Path,
):
    verifier = HmacTestFixtureVerifier()
    sim = _sim_init(tmp_path)

    # Trigger containment via downgrade attempt
    down_tx = _make_tx(
        verifier,
        request_id="down-1",
        nonce=1,
        input_tag="in1",
        change_tag="chg1",
        policy_version=1,
    )
    assert sim.evaluate_tx(down_tx, _intent("down-1")).layer4_containment_active

    valid_token = sim.issue_release_token("sec-ops", nonce=10)

    # 1. Missing explicit_authorization -> blocked
    no_auth = sim.recover_containment(
        RecoveryRequest(token=valid_token, explicit_authorization=False)
    )
    assert not no_auth.recovered and no_auth.containment_active
    assert no_auth.reason == "EXPLICIT_AUTHORIZATION_REQUIRED"

    # 2. Unclean environment -> blocked
    unclean = sim.recover_containment(
        RecoveryRequest(token=valid_token, environment_attested_clean=False)
    )
    assert not unclean.recovered and unclean.containment_active
    assert unclean.reason == "ENVIRONMENT_NOT_ATTESTED_CLEAN"

    # 3. Token issued with explicit_authorization=False -> blocked
    unauth_token = sim.containment.issue_release_token(
        "sec-ops", 11, explicit_authorization=False
    )
    bad_tok_auth = sim.recover_containment(RecoveryRequest(token=unauth_token))
    assert not bad_tok_auth.recovered and bad_tok_auth.containment_active

    # 4. Forged MAC token -> blocked
    forged = ContainmentReleaseToken("attacker", 999, "00" * 32, containment_epoch=1)
    forged_res = sim.recover_containment(RecoveryRequest(token=forged))
    assert not forged_res.recovered and forged_res.containment_active

    # 5. Valid explicit authorization clears containment
    ok_res = sim.recover_containment(RecoveryRequest(token=valid_token))
    assert ok_res.recovered and not ok_res.containment_active

    # 6. Repeated recovery request right after clearing returns recovered=False
    repeat_res = sim.recover_containment(RecoveryRequest(token=valid_token))
    assert not repeat_res.recovered
    assert repeat_res.reason == "CONTAINMENT_NOT_ACTIVE"

    # 7. Second containment incident (after restart) CANNOT be cleared by replayed token
    sim2 = _sim_open(tmp_path)
    mainnet_tx = _make_tx(
        verifier,
        request_id="main-2",
        nonce=2,
        input_tag="in2",
        change_tag="chg2",
        recipient_override="bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4",
    )
    assert sim2.evaluate_tx(mainnet_tx, _intent("main-2")).layer4_containment_active

    sim3 = _sim_open(tmp_path)
    replay_old = sim3.recover_containment(RecoveryRequest(token=valid_token))
    assert not replay_old.recovered and replay_old.containment_active
    assert replay_old.reason == "INVALID_OR_REPLAYED_RELEASE_TOKEN"

    # Lower/equal nonce minted even for the new epoch is also rejected
    stale_nonce_token = sim3.issue_release_token("sec-ops", nonce=10)
    stale_res = sim3.recover_containment(RecoveryRequest(token=stale_nonce_token))
    assert not stale_res.recovered and stale_res.containment_active

    # Fresh higher-nonce token bound to epoch 2 succeeds
    fresh_token = sim3.issue_release_token("sec-ops", nonce=12)
    recovered2 = sim3.recover_containment(RecoveryRequest(token=fresh_token))
    assert recovered2.recovered and not recovered2.containment_active

    # 8. Forged recovery token while unlatched triggers containment and persists across restarts
    forged_unlatched = sim3.recover_containment(RecoveryRequest(token=forged))
    assert not forged_unlatched.recovered and forged_unlatched.containment_active
    assert forged_unlatched.reason == "FORGED_RECOVERY_TOKEN_CONTAINED"

    sim4 = _sim_open(tmp_path)
    assert sim4.containment.active
    assert not sim4.evaluate_tx(
        _make_tx(
            verifier,
            request_id="blocked-4",
            nonce=3,
            input_tag="in3",
            change_tag="chg3",
        ),
        _intent("blocked-4"),
    ).execution_authorized


def test_real_secp256k1_and_mldsa65_persisted_sequence_across_restart(tmp_path: Path):
    crypto_ec = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ec")
    mldsa = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mldsa")
    hashes = pytest.importorskip("cryptography.hazmat.primitives.hashes")
    ser = pytest.importorskip("cryptography.hazmat.primitives.serialization")
    assert mldsa is not None

    c_priv = crypto_ec.generate_private_key(crypto_ec.SECP256K1())
    c_pub_hex = (
        c_priv.public_key()
        .public_bytes(ser.Encoding.X962, ser.PublicFormat.CompressedPoint)
        .hex()
    )
    pq_key = PQKeyPair(PQSignatureAlgorithm.ML_DSA_65)

    def sign_hybrid(draft: WalletCandidateTx) -> WalletCandidateTx:
        msg = draft.canonical_message_bytes()
        return replace(
            draft,
            classical_signature_hex=c_priv.sign(
                msg, crypto_ec.ECDSA(hashes.SHA256())
            ).hex(),
            pq_signature_hex=pq_key.sign(msg).hex(),
        )

    policy = WalletPolicyConfig(
        require_pq_hybrid=True,
        enrolled_pq_pubkeys=(pq_key.public_key_bytes.hex(),),
    )
    sim1 = PersistentWalletSimulator.initialize(
        tmp_path / "pqc_wallet",
        policy=policy,
        classical_verifier=Secp256k1EcdsaVerifier(),
        pq_verifier=StandardsPQVerifier(),
    )
    draft1 = WalletCandidateTx(
        request_id="pq-seq-1",
        network=NetworkMode.REGTEST,
        action_kind=WalletActionKind.MIGRATE_TO_PQ,
        inputs=(
            TxInputSpec(
                "dd" * 32,
                0,
                5_000_000,
                ScriptType.P2WPKH_UNEXPOSED,
                c_pub_hex,
                _fresh_addr("pqin1"),
            ),
        ),
        outputs=(
            TxOutputSpec(
                _fresh_addr("recip"),
                4_995_000,
                is_change=False,
                script_type=ScriptType.BIP360_P2MR_SIMULATED,
            ),
        ),
        fee_sats=5_000,
        tx_vbytes=250,
        nonce=1,
        created_at_ms=1_780_500_000_000,
        policy_version_claimed=3,
        classical_pubkey_hex=c_pub_hex,
        classical_signature_hex="00",
        pq_algorithm=PQSignatureAlgorithm.ML_DSA_65.value,
        pq_pubkey_hex=pq_key.public_key_bytes.hex(),
        pq_signature_hex="00",
    )
    tx1 = sign_hybrid(draft1)
    assert sim1.evaluate_tx(
        tx1, _intent("pq-seq-1", spend_sats=4_995_000)
    ).execution_authorized

    # Restart and verify replay is blocked while a valid bad-PQ-sig triggers durable containment
    sim2 = PersistentWalletSimulator.open(
        tmp_path / "pqc_wallet",
        policy=policy,
        classical_verifier=Secp256k1EcdsaVerifier(),
        pq_verifier=StandardsPQVerifier(),
    )
    assert not sim2.evaluate_tx(
        tx1, _intent("pq-seq-1", spend_sats=4_995_000)
    ).execution_authorized

    bad_pq = replace(
        sign_hybrid(
            replace(
                draft1,
                request_id="pq-seq-2",
                nonce=2,
                inputs=(
                    TxInputSpec(
                        "ee" * 32,
                        0,
                        5_000_000,
                        ScriptType.P2WPKH_UNEXPOSED,
                        c_pub_hex,
                        _fresh_addr("pqin2"),
                    ),
                ),
            )
        ),
        pq_signature_hex="00" * 64,
    )
    dec_bad = sim2.evaluate_tx(bad_pq, _intent("pq-seq-2", spend_sats=4_995_000))
    assert not dec_bad.execution_authorized and dec_bad.layer4_containment_active

    sim3 = PersistentWalletSimulator.open(
        tmp_path / "pqc_wallet",
        policy=policy,
        classical_verifier=Secp256k1EcdsaVerifier(),
        pq_verifier=StandardsPQVerifier(),
    )
    assert sim3.containment.active


@pytest.mark.parametrize("fail_on_replace_call", [1, 2, 3, 4])
def test_simulated_recovery_write_interruption_at_commit_stage_blocks_fresh_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_on_replace_call: int
):
    verifier = HmacTestFixtureVerifier()
    sim1 = _sim_init(tmp_path)

    # Trigger containment via downgrade
    down_tx = _make_tx(
        verifier,
        request_id="d-rec",
        nonce=1,
        input_tag="in1",
        change_tag="chg1",
        policy_version=1,
    )
    assert sim1.evaluate_tx(down_tx, _intent("d-rec")).layer4_containment_active

    # Simulate write interruption at a specific commit stage during recovery
    tok = sim1.issue_release_token("sec-ops", nonce=5)
    real_replace = os.replace
    calls = {"count": 0}

    def fail_at_stage(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        calls["count"] += 1
        if calls["count"] == fail_on_replace_call:
            raise OSError(
                f"simulated write interruption at recovery commit stage #{fail_on_replace_call}"
            )
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_at_stage)
    rec_interrupted = sim1.recover_containment(RecoveryRequest(token=tok))
    monkeypatch.undo()
    assert not rec_interrupted.recovered and rec_interrupted.containment_active
    assert rec_interrupted.reason == "RECOVERY_PERSISTENCE_FAILED"

    _assert_fresh_blocked_recover_once_and_no_reuse(
        tmp_path,
        verifier,
        blocked_nonce=2,
        rem_nonce=11,
        post_rec_nonce=3,
        second_trigger_nonce=4,
        prior_token=tok,
    )


def test_missing_companion_files_temp_artifacts_and_wrong_wallet_id_block_execution(
    tmp_path: Path,
):
    verifier = HmacTestFixtureVerifier()
    _sim_init(tmp_path)
    state_dir = tmp_path / "wallet_state"

    # Missing anchor fails closed on fresh instance
    (state_dir / ANCHOR_FILENAME).unlink()
    sim_bad = _sim_open(tmp_path)
    assert sim_bad.containment.active and sim_bad.status().integrity_compromised
    assert not sim_bad.evaluate_tx(
        _make_tx(
            verifier, request_id="no-anc", nonce=1, input_tag="in1", change_tag="chg1"
        ),
        _intent("no-anc"),
    ).execution_authorized
    rem_tok1 = sim_bad.issue_release_token(
        "sec-ops", nonce=10, integrity_remediation=True
    )
    assert sim_bad.recover_containment(
        RecoveryRequest(token=rem_tok1, acknowledge_integrity_fault=True)
    ).recovered

    # Missing WAL specifically
    (state_dir / WAL_FILENAME).unlink()
    sim_no_wal = _sim_open(tmp_path)
    assert sim_no_wal.containment.active and sim_no_wal.status().integrity_compromised

    # Recover via migration transition path (requires acknowledge_integrity_fault=True)
    tok_no_ack = sim_no_wal.issue_release_token(
        "sec-ops", nonce=11, integrity_remediation=True
    )
    mig_ev_no_ack = MigrationTransitionEvidence(
        target_state=MigrationState.EXPOSURE_ASSESSMENT,
        classical_sig_valid=True,
        pq_sig_valid=True,
        intent_verified=True,
        environment_clean=True,
        destination_script=ScriptType.BIP360_P2MR_SIMULATED,
        pq_keys_registered=True,
        exposed_utxos_remaining=0,
        operational_state_5d=(0.05, 0.05, 0.0, 0.1, 0.05),
        containment_release_token=tok_no_ack,
        explicit_authorization=True,
        acknowledge_integrity_fault=False,
    )
    assert not sim_no_wal.transition_migration(mig_ev_no_ack).executed
    assert sim_no_wal.containment.active

    mig_ev_ack = replace(mig_ev_no_ack, acknowledge_integrity_fault=True)
    assert sim_no_wal.transition_migration(mig_ev_ack).executed
    assert not sim_no_wal.containment.active

    # Leftover .tmp file triggers fail-closed containment on fresh instance
    (state_dir / ".wallet_state.json.tmp.99999").write_bytes(b"partial")
    sim_tmp = _sim_open(tmp_path)
    assert sim_tmp.containment.active and sim_tmp.status().integrity_compromised
    assert not sim_tmp.evaluate_tx(
        _make_tx(
            verifier, request_id="tmp-blk", nonce=2, input_tag="in2", change_tag="chg2"
        ),
        _intent("tmp-blk"),
    ).execution_authorized

    # Wrong integrity key / wallet_id fails closed
    sim_wrong_id = PersistentWalletSimulator.open(
        state_dir, classical_verifier=verifier, wallet_id="other-wallet"
    )
    assert (
        sim_wrong_id.containment.active and sim_wrong_id.status().integrity_compromised
    )
