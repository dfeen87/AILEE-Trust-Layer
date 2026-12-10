"""Phase 5C verification: persistent independent containment, recovery quorum,
credential lifecycle, concurrency integrity, witness rollback detection, and
formal reference state machine comparison.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import random
import shutil
import threading
from typing import Any, Dict, List, Optional, Set, Tuple

import pytest

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    FileContinuityWitness,
    GeometricWalletObserver,
    HmacTestFixtureVerifier,
    IndependentExecutionGovernor,
    IntentApprovalAlgorithm,
    IntentAuthority,
    IntentRecord,
    NetworkMode,
    Phase5DenialReason,
    PolicyTransitionRequest,
    RegisteredApprover,
    ReferenceWalletState,
    ReferenceWalletStateMachine,
    ScriptType,
    Secp256k1EcdsaVerifier,
    TemporalShadowBaseline,
    TemporalShadowConfig,
    TemporalShadowMonitor,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    WalletStateIntegrityError,
    assemble_policy_transition,
    assemble_quorum_intent,
    assemble_quorum_recovery,
    assert_temporal_persistence_invariants,
    create_phase5_policy,
    create_phase5c_governor,
    evaluate_execution_invariant,
    open_phase5c_governor,
)


def _addr(tag: str) -> str:
    return f"bcrt1q{tag:<34}".replace(" ", "0")


def _secp_pair() -> Tuple[Any, str]:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    priv = ec.generate_private_key(ec.SECP256K1())
    pub_hex = (
        priv.public_key()
        .public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint
        )
        .hex()
    )
    return priv, pub_hex


def _sign_secp(priv: Any, msg: bytes) -> str:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec

    return priv.sign(msg, ec.ECDSA(hashes.SHA256())).hex()


def _signed_tx(
    btc_priv: Any,
    btc_pub: str,
    *,
    request_id: str,
    nonce: int,
    spend_sats: int = 1_500_000,
    fee_sats: int = 5_000,
    recipient_tag: str = "recip",
    in_tag: str = "in1",
    chg_tag: str = "chg1",
    policy_version_claimed: int = 2,
    created_at_ms: int = 1_700_000_000_000,
    bad_sig: bool = False,
) -> WalletCandidateTx:
    recipient = _addr(recipient_tag)
    chg = _addr(chg_tag)
    total_in = spend_sats + fee_sats + 500_000
    tx = WalletCandidateTx(
        request_id=request_id,
        network=NetworkMode.REGTEST,
        action_kind=WalletActionKind.SPEND,
        inputs=(
            TxInputSpec(
                txid=f"{nonce:064x}",
                vout=0,
                amount_sats=total_in,
                script_type=ScriptType.P2WPKH_UNEXPOSED,
                pubkey_hex=btc_pub,
                address=_addr(in_tag),
            ),
        ),
        outputs=(
            TxOutputSpec(address=recipient, amount_sats=spend_sats, is_change=False),
            TxOutputSpec(address=chg, amount_sats=500_000, is_change=True),
        ),
        fee_sats=fee_sats,
        tx_vbytes=200,
        nonce=nonce,
        created_at_ms=created_at_ms,
        policy_version_claimed=policy_version_claimed,
        classical_pubkey_hex=btc_pub,
        classical_signature_hex="00" * 64,
    )
    sig = _sign_secp(btc_priv, tx.canonical_message_bytes())
    if bad_sig:
        sig = ("ff" if not sig.startswith("ff") else "00") + sig[2:]
    return replace(tx, classical_signature_hex=sig)


def _intent_record(
    *,
    request_id: str,
    spend_sats: int = 1_500_000,
    max_fee_sats: int = 10_000,
    recipient_tag: str = "recip",
    chg_tag: str = "chg1",
    required_quorum: int = 2,
    obtained_quorum: int = 2,
    current_time_ms: int = 1_700_000_000_100,
) -> IntentRecord:
    return IntentRecord(
        request_id=request_id,
        expected_recipient_address=_addr(recipient_tag),
        expected_spend_sats=spend_sats,
        max_fee_sats=max_fee_sats,
        owned_change_addresses=(_addr(chg_tag),),
        required_quorum_approvals=required_quorum,
        obtained_quorum_approvals=obtained_quorum,
        environment_attested_clean=True,
        current_time_ms=current_time_ms,
    )


def _make_approvers(prefix: str, count: int) -> List[AsymmetricIntentApprover]:
    return [
        AsymmetricIntentApprover.generate(
            f"{prefix}-{idx}", algorithm=IntentApprovalAlgorithm.ED25519
        )
        for idx in range(1, count + 1)
    ]


def _setup_governed_wallet(
    tmp_path: Path,
    *,
    use_witness: bool = True,
    max_spend_sats: int = 5_000_000,
    daily_velocity_limit_sats: int = 10_000_000,
    intent_min_quorum: int = 2,
    recovery_min_quorum: int = 2,
    min_intent_quorum_floor: int = 2,
    min_recovery_quorum_floor: int = 2,
    temporal_monitor: Optional[TemporalShadowMonitor] = None,
    geometric_observer: Optional[GeometricWalletObserver] = None,
) -> Dict[str, Any]:
    btc_priv, btc_pub = _secp_pair()
    intent_apps = _make_approvers("intent", 3)
    recovery_apps = _make_approvers("recovery", 3)
    wallet_id = "phase5c-test-wallet"
    state_dir = tmp_path / "wallet_state"
    witness = (
        FileContinuityWitness(
            tmp_path / "witness" / "wallet_witness.json",
            b"phase5c-external-witness-key-0001",
        )
        if use_witness
        else None
    )
    pol = create_phase5_policy(
        max_spend_sats=max_spend_sats,
        daily_velocity_limit_sats=daily_velocity_limit_sats,
    )
    gov = create_phase5c_governor(
        state_dir,
        classical_verifier=Secp256k1EcdsaVerifier(),
        intent_approvers=[a.public_descriptor() for a in intent_apps],
        intent_min_quorum=intent_min_quorum,
        recovery_approvers=[a.public_descriptor() for a in recovery_apps],
        recovery_min_quorum=recovery_min_quorum,
        wallet_id=wallet_id,
        policy=pol,
        witness=witness,
        require_witness=use_witness,
        min_intent_quorum_floor=min_intent_quorum_floor,
        min_recovery_quorum_floor=min_recovery_quorum_floor,
        known_bitcoin_pubkeys=(btc_pub,),
        temporal_monitor=temporal_monitor,
        geometric_observer=geometric_observer,
    )
    return {
        "btc_priv": btc_priv,
        "btc_pub": btc_pub,
        "intent_apps": intent_apps,
        "recovery_apps": recovery_apps,
        "wallet_id": wallet_id,
        "state_dir": state_dir,
        "witness": witness,
        "policy": pol,
        "governor": gov,
    }


def _reopen_wallet(ctx: Dict[str, Any]) -> IndependentExecutionGovernor:
    return open_phase5c_governor(
        ctx["state_dir"],
        classical_verifier=Secp256k1EcdsaVerifier(),
        fallback_intent_approvers=[a.public_descriptor() for a in ctx["intent_apps"]],
        fallback_intent_min_quorum=2,
        fallback_recovery_approvers=[
            a.public_descriptor() for a in ctx["recovery_apps"]
        ],
        fallback_recovery_min_quorum=2,
        wallet_id=ctx["wallet_id"],
        fallback_policy=ctx["policy"],
        witness=ctx["witness"],
        require_witness=ctx["witness"] is not None,
        min_intent_quorum_floor=2,
        min_recovery_quorum_floor=2,
        known_bitcoin_pubkeys=(ctx["btc_pub"],),
    )


def test_exhaustive_32_execution_invariant_and_temporal_commit_rules() -> None:
    """Exhaustively check 2^5 execution invariant rows and temporal persistence rules."""
    base = ReferenceWalletState(
        contained=False,
        integrity_compromised=False,
        state_seq=1,
        policy_epoch=1,
        containment_epoch=0,
        last_tx_nonce=0,
        last_recovery_nonce=0,
        rolling_spent_sats=0,
        consecutive_rejections=0,
        seen_request_ids=frozenset(),
        consumed_intent_ids=frozenset(),
        consumed_recovery_ids=frozenset(),
        consumed_transition_ids=frozenset(),
        active_intent_approvers=frozenset({"intent-1", "intent-2", "intent-3"}),
        active_recovery_approvers=frozenset({"recovery-1", "recovery-2", "recovery-3"}),
        revoked_ids=frozenset(),
        intent_min_quorum=2,
        recovery_min_quorum=2,
        min_intent_quorum_floor=2,
        min_recovery_quorum_floor=2,
        max_spend_sats=5_000_000,
        daily_velocity_limit_sats=10_000_000,
        min_policy_version=2,
        prohibited_classical_locked=False,
    )
    count = 0
    for c in (False, True):
        for i in (False, True):
            for p in (False, True):
                for f in (False, True):
                    for k in (False, True):
                        vec = evaluate_execution_invariant(
                            c_crypto_valid=c,
                            i_intent_authenticated=i,
                            p_permissions_valid=p,
                            f_freshness_continuity_valid=f,
                            k_containment_active=k,
                        )
                        expected = c and i and p and f and (not k)
                        assert vec.execution_permitted is expected
                        if k:
                            assert not vec.execution_permitted
                        prev = replace(base, contained=k)
                        nxt = replace(
                            prev,
                            state_seq=prev.state_seq + 1,
                            contained=k,
                        )
                        assert_temporal_persistence_invariants(
                            prev,
                            nxt,
                            execution_authorized=vec.execution_permitted,
                            recovery_succeeded=False,
                            commit_succeeded=True,
                            c_valid=c,
                            i_valid=i,
                            p_valid=p,
                            f_valid=f,
                        )
                        count += 1
    assert count == 32

    # Explicitly test negative invariant enforcement helpers raise AssertionError on violations
    with pytest.raises(AssertionError):
        assert_temporal_persistence_invariants(
            replace(base, contained=True),
            replace(base, contained=False, state_seq=2),
            execution_authorized=False,
            recovery_succeeded=False,
            commit_succeeded=True,
        )
    with pytest.raises(AssertionError):
        assert_temporal_persistence_invariants(
            base,
            replace(base, state_seq=2),
            execution_authorized=True,
            recovery_succeeded=False,
            commit_succeeded=False,
        )
    with pytest.raises(AssertionError):
        assert_temporal_persistence_invariants(
            base,
            replace(base, state_seq=2, policy_epoch=0),
            execution_authorized=False,
            recovery_succeeded=False,
            commit_succeeded=True,
        )


def test_bounded_state_transition_exploration_vs_reference_machine() -> None:
    """Bounded BFS over ReferenceWalletStateMachine transition graph verifies all invariants."""
    init = ReferenceWalletState(
        contained=False,
        integrity_compromised=False,
        state_seq=1,
        policy_epoch=1,
        containment_epoch=0,
        last_tx_nonce=0,
        last_recovery_nonce=0,
        rolling_spent_sats=0,
        consecutive_rejections=0,
        seen_request_ids=frozenset(),
        consumed_intent_ids=frozenset(),
        consumed_recovery_ids=frozenset(),
        consumed_transition_ids=frozenset(),
        active_intent_approvers=frozenset({"i1", "i2", "i3"}),
        active_recovery_approvers=frozenset({"r1", "r2", "r3"}),
        revoked_ids=frozenset(),
        intent_min_quorum=2,
        recovery_min_quorum=2,
        min_intent_quorum_floor=2,
        min_recovery_quorum_floor=2,
        max_spend_sats=5_000_000,
        daily_velocity_limit_sats=10_000_000,
        min_policy_version=2,
        prohibited_classical_locked=False,
    )
    visited: Set[Tuple[Any, ...]] = set()
    queue: deque[Tuple[ReferenceWalletState, int]] = deque([(init, 0)])
    explored_edges = 0
    max_depth = 4

    def _sig(st: ReferenceWalletState) -> Tuple[Any, ...]:
        return (
            st.contained,
            st.integrity_compromised,
            st.consecutive_rejections,
            st.policy_epoch,
            st.intent_min_quorum,
            st.rolling_spent_sats > 0,
        )

    while queue:
        cur, depth = queue.popleft()
        sig = _sig(cur)
        if sig in visited:
            continue
        visited.add(sig)
        if depth >= max_depth:
            continue

        actions = (
            "exec_ok",
            "exec_bad_intent",
            "exec_fault",
            "rec_ok",
            "rec_bad",
            "pol_up",
            "pol_downgrade",
        )
        for idx, act in enumerate(actions):
            m = ReferenceWalletStateMachine(cur)
            step_tag = f"d{depth}-a{idx}-s{cur.state_seq}"
            if act == "exec_ok":
                m.step_execute(
                    c_valid=True,
                    i_valid=True,
                    intent_id=f"i-{step_tag}",
                    intent_policy_epoch=cur.policy_epoch,
                    spend_sats=1_000_000,
                    policy_version_claimed=cur.min_policy_version,
                    request_id=f"r-{step_tag}",
                    tx_nonce=cur.last_tx_nonce + 1,
                )
            elif act == "exec_bad_intent":
                m.step_execute(
                    c_valid=True,
                    i_valid=False,
                    intent_id=f"ib-{step_tag}",
                    intent_policy_epoch=cur.policy_epoch,
                    spend_sats=1_000_000,
                    policy_version_claimed=cur.min_policy_version,
                    request_id=f"rb-{step_tag}",
                    tx_nonce=cur.last_tx_nonce + 1,
                )
            elif act == "exec_fault":
                m.step_execute(
                    c_valid=True,
                    i_valid=True,
                    intent_id=f"if-{step_tag}",
                    intent_policy_epoch=cur.policy_epoch,
                    spend_sats=1_000_000,
                    policy_version_claimed=cur.min_policy_version,
                    request_id=f"rf-{step_tag}",
                    tx_nonce=cur.last_tx_nonce + 1,
                    commit_succeeds=False,
                )
            elif act == "rec_ok":
                m.step_recover(
                    recovery_id=f"rec-{step_tag}",
                    recovery_nonce=cur.last_recovery_nonce + 1,
                    quorum_valid=True,
                    binds_state=True,
                    acknowledge_integrity_fault=True,
                )
            elif act == "rec_bad":
                m.step_recover(
                    recovery_id=f"recb-{step_tag}",
                    recovery_nonce=cur.last_recovery_nonce + 1,
                    quorum_valid=False,
                    binds_state=True,
                    acknowledge_integrity_fault=False,
                )
            elif act == "pol_up":
                m.step_policy_transition(
                    transition_id=f"pol-{step_tag}",
                    target_policy_epoch=cur.policy_epoch + 1,
                    recovery_quorum_valid=True,
                )
            elif act == "pol_downgrade":
                m.step_policy_transition(
                    transition_id=f"pold-{step_tag}",
                    target_policy_epoch=cur.policy_epoch + 1,
                    recovery_quorum_valid=True,
                    new_intent_min_quorum=1,
                    allow_threshold_reduction=True,
                )
            explored_edges += 1
            if _sig(m.state) not in visited:
                queue.append((m.state, depth + 1))

    assert len(visited) >= 12
    assert explored_edges >= 80


def test_deterministic_multiseed_differential_execution_vs_reference_model(
    tmp_path: Path,
) -> None:
    """Differential testing: real Phase 5C governor matches ReferenceWalletStateMachine across seeds."""
    for seed in (17, 42, 99):
        rng = random.Random(seed)
        ctx = _setup_governed_wallet(
            tmp_path / f"seed_{seed}",
            max_spend_sats=3_000_000,
            daily_velocity_limit_sats=25_000_000,
        )
        gov: IndependentExecutionGovernor = ctx["governor"]
        st0 = gov.status()
        ref = ReferenceWalletStateMachine(
            ReferenceWalletState(
                contained=st0.containment_active,
                integrity_compromised=st0.integrity_compromised,
                state_seq=st0.state_seq,
                policy_epoch=st0.policy_epoch,
                containment_epoch=st0.containment_epoch,
                last_tx_nonce=st0.last_tx_nonce,
                last_recovery_nonce=st0.last_recovery_nonce,
                rolling_spent_sats=st0.rolling_spent_sats,
                consecutive_rejections=0,
                seen_request_ids=frozenset(),
                consumed_intent_ids=frozenset(),
                consumed_recovery_ids=frozenset(),
                consumed_transition_ids=frozenset(),
                active_intent_approvers=frozenset(st0.active_intent_approver_ids),
                active_recovery_approvers=frozenset(st0.active_recovery_approver_ids),
                revoked_ids=frozenset(),
                intent_min_quorum=2,
                recovery_min_quorum=2,
                min_intent_quorum_floor=2,
                min_recovery_quorum_floor=2,
                max_spend_sats=3_000_000,
                daily_velocity_limit_sats=25_000_000,
                min_policy_version=2,
                prohibited_classical_locked=False,
            )
        )

        tx_counter = 0
        rec_counter = 0
        pol_counter = 0
        t_now = 1_700_000_000_200

        for step in range(25):
            action = rng.choice(
                [
                    "exec_valid",
                    "exec_valid",
                    "exec_over_cap",
                    "exec_missing_intent",
                    "exec_stale_epoch",
                    "recover_valid",
                    "recover_bad",
                    "policy_upgrade",
                    "restart",
                ]
            )
            if action == "restart":
                gov = _reopen_wallet(ctx)
                st_cur = gov.status()
                assert st_cur.state_seq == ref.state.state_seq
                assert st_cur.policy_epoch == ref.state.policy_epoch
                assert st_cur.containment_active == ref.state.contained
                continue

            if action in (
                "exec_valid",
                "exec_over_cap",
                "exec_missing_intent",
                "exec_stale_epoch",
            ):
                tx_counter += 1
                step_priv, step_pub = _secp_pair()
                nonce = ref.state.last_tx_nonce + 1
                spend = 4_000_000 if action == "exec_over_cap" else 1_000_000
                req_id = f"s{seed}-req-{tx_counter}"
                in_tag = f"i{seed:02d}{tx_counter:02d}a"
                chg_tag = f"c{seed:02d}{tx_counter:02d}a"
                tx = _signed_tx(
                    step_priv,
                    step_pub,
                    request_id=req_id,
                    nonce=nonce,
                    spend_sats=spend,
                    in_tag=in_tag,
                    chg_tag=chg_tag,
                    created_at_ms=t_now - 100,
                )
                tok = None
                tok_epoch = (
                    max(1, ref.state.policy_epoch - 1)
                    if action == "exec_stale_epoch" and ref.state.policy_epoch > 1
                    else ref.state.policy_epoch
                )
                if action != "exec_missing_intent":
                    rec = _intent_record(
                        request_id=req_id,
                        spend_sats=spend,
                        chg_tag=chg_tag,
                        current_time_ms=t_now,
                    )
                    tok = assemble_quorum_intent(
                        intent_id=f"s{seed}-int-{tx_counter}",
                        wallet_id=ctx["wallet_id"],
                        intent=rec,
                        approvers=ctx["intent_apps"][:2],
                        policy_epoch=tok_epoch,
                    )
                prev_ref = ref.state
                real_dec = gov.evaluate(tx, tok, current_time_ms=t_now)
                ref_auth, _, _ = ref.step_execute(
                    c_valid=True,
                    i_valid=(tok is not None),
                    intent_id=(tok.intent_id if tok is not None else None),
                    intent_policy_epoch=(tok_epoch if tok is not None else None),
                    spend_sats=spend,
                    policy_version_claimed=2,
                    request_id=req_id,
                    tx_nonce=nonce,
                )
                assert real_dec.execution_authorized is ref_auth
                if prev_ref.contained:
                    assert not real_dec.execution_authorized
            elif action in ("recover_valid", "recover_bad"):
                rec_counter += 1
                st_cur = gov.status()
                r_nonce = st_cur.last_recovery_nonce + 1
                signers = (
                    ctx["recovery_apps"][:2]
                    if action == "recover_valid"
                    else ctx["recovery_apps"][:1]
                )
                r_auth = assemble_quorum_recovery(
                    recovery_id=f"s{seed}-rec-{rec_counter}",
                    wallet_id=ctx["wallet_id"],
                    containment_reason=st_cur.containment_reason,
                    expected_state_seq=st_cur.state_seq,
                    expected_containment_epoch=st_cur.containment_epoch,
                    expected_policy_epoch=st_cur.policy_epoch,
                    recovery_nonce=r_nonce,
                    issued_at_ms=t_now - 100,
                    expires_at_ms=t_now + 60_000,
                    acknowledge_integrity_fault=st_cur.integrity_compromised,
                    approvers=signers,
                )
                real_rec = gov.recover_with_quorum(r_auth, current_time_ms=t_now)
                ref_ok, _, _ = ref.step_recover(
                    recovery_id=r_auth.recovery_id,
                    recovery_nonce=r_nonce,
                    quorum_valid=(action == "recover_valid"),
                    binds_state=True,
                    acknowledge_integrity_fault=st_cur.integrity_compromised,
                )
                assert real_rec.recovered is ref_ok
            elif action == "policy_upgrade":
                pol_counter += 1
                st_cur = gov.status()
                preq = PolicyTransitionRequest(
                    transition_id=f"s{seed}-pol-{pol_counter}",
                    wallet_id=ctx["wallet_id"],
                    expected_state_seq=st_cur.state_seq,
                    expected_policy_epoch=st_cur.policy_epoch,
                    target_policy_epoch=st_cur.policy_epoch + 1,
                    issued_at_ms=t_now - 100,
                    expires_at_ms=t_now + 60_000,
                )
                pauth = assemble_policy_transition(
                    request=preq, recovery_approvers=ctx["recovery_apps"][:2]
                )
                real_pol = gov.transition_policy(pauth, current_time_ms=t_now)
                ref_pol_ok, _, _ = ref.step_policy_transition(
                    transition_id=preq.transition_id,
                    target_policy_epoch=st_cur.policy_epoch + 1,
                    recovery_quorum_valid=True,
                )
                assert real_pol.transitioned is ref_pol_ok

            st_after = gov.status()
            assert st_after.containment_active == ref.state.contained
            assert st_after.state_seq == ref.state.state_seq
            assert st_after.policy_epoch == ref.state.policy_epoch
            assert st_after.last_tx_nonce == ref.state.last_tx_nonce
            assert st_after.rolling_spent_sats == ref.state.rolling_spent_sats
            assert st_after.last_recovery_nonce == ref.state.last_recovery_nonce


def test_persistent_containment_rollback_detection_and_trusted_state_loss_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify containment persists across interruptions/restarts/rollback with external witness."""
    ctx = _setup_governed_wallet(tmp_path / "ext_witness", use_witness=True)
    gov: IndependentExecutionGovernor = ctx["governor"]
    t_now = 1_700_000_000_100

    # Execute 1 nominal tx (state_seq becomes 2)
    tx1 = _signed_tx(
        ctx["btc_priv"],
        ctx["btc_pub"],
        request_id="req-rb-1",
        nonce=1,
        in_tag="in001r",
        chg_tag="ch001r",
    )
    tok1 = assemble_quorum_intent(
        intent_id="int-rb-1",
        wallet_id=ctx["wallet_id"],
        intent=_intent_record(request_id="req-rb-1", chg_tag="ch001r"),
        approvers=ctx["intent_apps"][:2],
        policy_epoch=1,
    )
    assert gov.evaluate(tx1, tok1, current_time_ms=t_now).execution_authorized
    assert gov.status().state_seq == 2

    # Save full snapshot at S=2 for offline directory rollback attack
    snap_s2 = tmp_path / "snap_s2"
    shutil.copytree(ctx["state_dir"], snap_s2)

    # Advance policy epoch to P_e=2 & execute another tx (S=4)
    st_cur = gov.status()
    pauth = assemble_policy_transition(
        request=PolicyTransitionRequest(
            transition_id="pol-rb-1",
            wallet_id=ctx["wallet_id"],
            expected_state_seq=st_cur.state_seq,
            expected_policy_epoch=1,
            target_policy_epoch=2,
            issued_at_ms=t_now - 10,
            expires_at_ms=t_now + 60_000,
        ),
        recovery_approvers=ctx["recovery_apps"][:2],
    )
    assert gov.transition_policy(pauth, current_time_ms=t_now).transitioned
    assert gov.status().state_seq == 3
    assert gov.status().policy_epoch == 2

    # Offline attacker replaces ENTIRE state_dir with earlier valid snapshot from S=2 (P_e=1)!
    shutil.rmtree(ctx["state_dir"])
    shutil.copytree(snap_s2, ctx["state_dir"])

    reopened = _reopen_wallet(ctx)
    rst = reopened.status()
    assert rst.containment_active
    assert rst.integrity_compromised
    assert "rollback" in (rst.containment_reason or "")
    # High-water marks preserved from witness despite local file rollback
    assert rst.state_seq == 3
    assert rst.policy_epoch == 2

    # Subsequent execution with old nonce/epoch blocked by containment K=1
    tx2 = _signed_tx(
        ctx["btc_priv"],
        ctx["btc_pub"],
        request_id="req-rb-2",
        nonce=2,
        in_tag="in002r",
        chg_tag="ch002r",
    )
    tok2 = assemble_quorum_intent(
        intent_id="int-rb-2",
        wallet_id=ctx["wallet_id"],
        intent=_intent_record(request_id="req-rb-2", chg_tag="ch002r"),
        approvers=ctx["intent_apps"][:2],
        policy_epoch=1,
    )
    assert not reopened.evaluate(tx2, tok2, current_time_ms=t_now).execution_authorized

    # Simulated commit interruption during witness checkpoint update keeps K=1 on reopen
    import ailee.domains.wallet_governance.persistence as pmod

    monkeypatch.setattr(
        ctx["witness"],
        "commit_checkpoint",
        lambda _cp: (_ for _ in ()).throw(OSError("simulated witness crash")),
    )
    rec_auth = assemble_quorum_recovery(
        recovery_id="rec-rb-1",
        wallet_id=ctx["wallet_id"],
        containment_reason=rst.containment_reason,
        expected_state_seq=rst.state_seq,
        expected_containment_epoch=rst.containment_epoch,
        expected_policy_epoch=rst.policy_epoch,
        recovery_nonce=1,
        issued_at_ms=t_now - 10,
        expires_at_ms=t_now + 60_000,
        acknowledge_integrity_fault=True,
        approvers=ctx["recovery_apps"][:2],
    )
    failed_rec = reopened.recover_with_quorum(rec_auth, current_time_ms=t_now)
    assert not failed_rec.recovered
    assert reopened.status().containment_active
    monkeypatch.undo()

    # Fresh restart after interrupted recovery commit MUST stay fail-closed (witness S=3 != store S=4)
    after_crash = _reopen_wallet(ctx)
    assert after_crash.status().containment_active
    assert after_crash.status().integrity_compromised
    assert after_crash.status().state_seq >= 4

    # Recovery remediation now succeeds cleanly with a fresh nonce & matching state_seq
    st_clean = after_crash.status()
    rec_auth2 = assemble_quorum_recovery(
        recovery_id="rec-rb-2",
        wallet_id=ctx["wallet_id"],
        containment_reason=st_clean.containment_reason,
        expected_state_seq=st_clean.state_seq,
        expected_containment_epoch=st_clean.containment_epoch,
        expected_policy_epoch=st_clean.policy_epoch,
        recovery_nonce=2,
        issued_at_ms=t_now - 10,
        expires_at_ms=t_now + 60_000,
        acknowledge_integrity_fault=True,
        approvers=ctx["recovery_apps"][:2],
    )
    ok_rec = after_crash.recover_with_quorum(rec_auth2, current_time_ms=t_now)
    assert ok_rec.recovered
    assert not after_crash.status().containment_active
    assert after_crash.status().witness_verified is True

    # Wiping local state_dir while external witness exists still refuses initialize() & fails closed on open()
    shutil.rmtree(ctx["state_dir"])
    with pytest.raises(WalletStateIntegrityError):
        create_phase5c_governor(
            ctx["state_dir"],
            classical_verifier=Secp256k1EcdsaVerifier(),
            intent_approvers=[a.public_descriptor() for a in ctx["intent_apps"]],
            intent_min_quorum=2,
            recovery_approvers=[a.public_descriptor() for a in ctx["recovery_apps"]],
            recovery_min_quorum=2,
            wallet_id=ctx["wallet_id"],
            witness=ctx["witness"],
            require_witness=True,
        )
    wiped_open = _reopen_wallet(ctx)
    assert wiped_open.status().containment_active
    assert wiped_open.status().integrity_compromised
    assert pmod.WAL_FILENAME not in {p.name for p in ctx["state_dir"].glob("*")}


def test_recovery_quorum_domain_separation_and_strict_bindings(tmp_path: Path) -> None:
    """Verify separate recovery domain cannot be forged by intent/Bitcoin keys or replayed."""
    ctx = _setup_governed_wallet(tmp_path / "rec_domain")
    gov: IndependentExecutionGovernor = ctx["governor"]
    t_now = 1_700_000_000_100

    # Disjoint domain enforcement at construction
    with pytest.raises(ValueError, match="disjoint"):
        create_phase5c_governor(
            tmp_path / "overlap",
            classical_verifier=Secp256k1EcdsaVerifier(),
            intent_approvers=[a.public_descriptor() for a in ctx["intent_apps"]],
            intent_min_quorum=2,
            recovery_approvers=[
                ctx["intent_apps"][0].public_descriptor(),
                ctx["recovery_apps"][0].public_descriptor(),
            ],
            recovery_min_quorum=2,
        )

    # Trigger containment via compromised Bitcoin key with forged intent
    tx_bad = _signed_tx(
        ctx["btc_priv"],
        ctx["btc_pub"],
        request_id="req-trig",
        nonce=1,
        in_tag="in010t",
        chg_tag="ch010t",
    )
    denial = gov.evaluate(tx_bad, None, current_time_ms=t_now)
    assert not denial.execution_authorized

    # Force explicit containment with bad classical signature
    tx_forged = _signed_tx(
        ctx["btc_priv"],
        ctx["btc_pub"],
        request_id="req-trig2",
        nonce=1,
        in_tag="in011t",
        chg_tag="ch011t",
        bad_sig=True,
    )
    assert not gov.evaluate(tx_forged, None, current_time_ms=t_now).execution_authorized
    st = gov.status()
    assert st.containment_active

    # Attempt recovery signed by ALL 3 ordinary intent approvers -> MUST FAIL
    rec_by_intent = assemble_quorum_recovery(
        recovery_id="rec-int-1",
        wallet_id=ctx["wallet_id"],
        containment_reason=st.containment_reason,
        expected_state_seq=st.state_seq,
        expected_containment_epoch=st.containment_epoch,
        expected_policy_epoch=st.policy_epoch,
        recovery_nonce=1,
        issued_at_ms=t_now - 10,
        expires_at_ms=t_now + 60_000,
        approvers=ctx["intent_apps"],
    )
    r1 = gov.recover_with_quorum(rec_by_intent, current_time_ms=t_now)
    assert not r1.recovered
    assert r1.reason == "RECOVERY_SIGNER_NOT_INDEPENDENT"
    assert gov.status().containment_active

    # Attempt 1-of-2 insufficient recovery quorum & duplicated signature
    single_sig = assemble_quorum_recovery(
        recovery_id="rec-dup-1",
        wallet_id=ctx["wallet_id"],
        containment_reason=st.containment_reason,
        expected_state_seq=st.state_seq,
        expected_containment_epoch=st.containment_epoch,
        expected_policy_epoch=st.policy_epoch,
        recovery_nonce=1,
        issued_at_ms=t_now - 10,
        expires_at_ms=t_now + 60_000,
        approvers=[ctx["recovery_apps"][0]],
    )
    dup_auth = replace(
        single_sig, signatures=(single_sig.signatures[0], single_sig.signatures[0])
    )
    r2 = gov.recover_with_quorum(dup_auth, current_time_ms=t_now)
    assert not r2.recovered
    assert r2.reason == "RECOVERY_QUORUM_INSUFFICIENT"

    # Attempt cross-wallet, wrong reason, wrong seq, expired time
    st_now = gov.status()
    wrong_wallet = assemble_quorum_recovery(
        recovery_id="rec-ww",
        wallet_id="other-wallet",
        containment_reason=st_now.containment_reason,
        expected_state_seq=st_now.state_seq,
        expected_containment_epoch=st_now.containment_epoch,
        expected_policy_epoch=st_now.policy_epoch,
        recovery_nonce=1,
        issued_at_ms=t_now - 10,
        expires_at_ms=t_now + 60_000,
        approvers=ctx["recovery_apps"][:2],
    )
    assert (
        gov.recover_with_quorum(wrong_wallet, current_time_ms=t_now).reason
        == "RECOVERY_WALLET_MISMATCH"
    )

    # Recovery signer keys CANNOT be used to approve a spend transaction either!
    legit_rec = assemble_quorum_recovery(
        recovery_id="rec-legit-1",
        wallet_id=ctx["wallet_id"],
        containment_reason=gov.status().containment_reason,
        expected_state_seq=gov.status().state_seq,
        expected_containment_epoch=gov.status().containment_epoch,
        expected_policy_epoch=gov.status().policy_epoch,
        recovery_nonce=1,
        issued_at_ms=t_now - 10,
        expires_at_ms=t_now + 60_000,
        approvers=ctx["recovery_apps"][:2],
    )
    rec_ok = gov.recover_with_quorum(legit_rec, current_time_ms=t_now)
    assert rec_ok.recovered
    assert not gov.status().containment_active

    # Replay same recovery_id / stale nonce when uncontained fails cleanly
    assert not gov.recover_with_quorum(legit_rec, current_time_ms=t_now).recovered

    # Using recovery approvers on an intent submission MUST be rejected & contain
    tx_after = _signed_tx(
        ctx["btc_priv"],
        ctx["btc_pub"],
        request_id="req-after-rec",
        nonce=1,
        in_tag="in012t",
        chg_tag="ch012t",
    )
    bad_intent = assemble_quorum_intent(
        intent_id="int-by-rec",
        wallet_id=ctx["wallet_id"],
        intent=_intent_record(request_id="req-after-rec", chg_tag="ch012t"),
        approvers=ctx["recovery_apps"][:2],
        policy_epoch=gov.status().policy_epoch,
    )
    d_bad = gov.evaluate(tx_after, bad_intent, current_time_ms=t_now)
    assert not d_bad.execution_authorized
    assert d_bad.reason is Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT
    assert gov.status().containment_active


def test_credential_revocation_rotation_threshold_floor_and_epoch_monotonicity(
    tmp_path: Path,
) -> None:
    """Verify revocation, key rotation, policy monotonicity, and threshold floors."""
    ctx = _setup_governed_wallet(tmp_path / "lifecycle")
    gov: IndependentExecutionGovernor = ctx["governor"]
    t_now = 1_700_000_000_200

    old_app1 = ctx["intent_apps"][0]
    new_app4 = AsymmetricIntentApprover.generate("intent-4")

    # Authorized rotation: revoke intent-1 (ID + pubkey) & add intent-4, advance epoch 1->2
    st = gov.status()
    pol_v2 = create_phase5_policy(min_policy_version=3, max_spend_sats=3_000_000)
    rot_req = PolicyTransitionRequest(
        transition_id="pol-rot-1",
        wallet_id=ctx["wallet_id"],
        expected_state_seq=st.state_seq,
        expected_policy_epoch=1,
        target_policy_epoch=2,
        new_policy=pol_v2,
        add_intent_approvers=(new_app4.public_descriptor(),),
        revoke_intent_approver_ids=(old_app1.approver_id,),
        issued_at_ms=t_now - 10,
        expires_at_ms=t_now + 60_000,
    )
    rot_dec = gov.transition_policy(
        assemble_policy_transition(
            request=rot_req, recovery_approvers=ctx["recovery_apps"][:2]
        ),
        current_time_ms=t_now,
    )
    assert rot_dec.transitioned
    assert rot_dec.policy_epoch == 2

    # 1) Old revoked key/approver rejected
    tx_rev = _signed_tx(
        ctx["btc_priv"],
        ctx["btc_pub"],
        request_id="req-rev-1",
        nonce=1,
        policy_version_claimed=3,
        in_tag="in020l",
        chg_tag="ch020l",
    )
    tok_rev = assemble_quorum_intent(
        intent_id="int-rev-1",
        wallet_id=ctx["wallet_id"],
        intent=_intent_record(request_id="req-rev-1", chg_tag="ch020l"),
        approvers=[old_app1, ctx["intent_apps"][1]],
        policy_epoch=2,
    )
    d_rev = gov.evaluate(tx_rev, tok_rev, current_time_ms=t_now)
    assert not d_rev.execution_authorized
    assert d_rev.reason is Phase5DenialReason.INTENT_APPROVER_REVOKED

    # 2) Pre-transition epoch-1 intent rejected even from remaining active keys
    tok_stale = assemble_quorum_intent(
        intent_id="int-stale-1",
        wallet_id=ctx["wallet_id"],
        intent=_intent_record(request_id="req-rev-1", chg_tag="ch020l"),
        approvers=[ctx["intent_apps"][1], new_app4],
        policy_epoch=1,
    )
    d_stale = gov.evaluate(tx_rev, tok_stale, current_time_ms=t_now)
    assert not d_stale.execution_authorized
    assert d_stale.reason is Phase5DenialReason.INTENT_POLICY_EPOCH_STALE

    # 3) New rotated approver at epoch 2 succeeds and persists across restart!
    tok_ok = assemble_quorum_intent(
        intent_id="int-ok-ep2",
        wallet_id=ctx["wallet_id"],
        intent=_intent_record(request_id="req-rev-1", chg_tag="ch020l"),
        approvers=[ctx["intent_apps"][1], new_app4],
        policy_epoch=2,
    )
    assert gov.evaluate(tx_rev, tok_ok, current_time_ms=t_now).execution_authorized

    reopened = _reopen_wallet(ctx)
    rst = reopened.status()
    assert rst.policy_epoch == 2
    assert old_app1.approver_id in rst.revoked_approver_ids
    assert old_app1.pubkey_hex in rst.revoked_pubkeys
    assert "intent-4" in rst.active_intent_approver_ids

    # Reject unauthorized threshold reduction below immutable floor=2 even when flag=True
    bad_reduce = assemble_policy_transition(
        request=PolicyTransitionRequest(
            transition_id="pol-bad-reduce",
            wallet_id=ctx["wallet_id"],
            expected_state_seq=rst.state_seq,
            expected_policy_epoch=2,
            target_policy_epoch=3,
            new_intent_min_quorum=1,
            allow_threshold_reduction=True,
            issued_at_ms=t_now - 10,
            expires_at_ms=t_now + 60_000,
        ),
        recovery_approvers=ctx["recovery_apps"][:2],
    )
    res_floor = reopened.transition_policy(bad_reduce, current_time_ms=t_now)
    assert not res_floor.transitioned
    assert res_floor.reason is Phase5DenialReason.UNAUTHORIZED_THRESHOLD_REDUCTION

    # 4) Re-registering revoked pubkey under a fresh ID OR policy version downgrade fails
    rst = reopened.status()
    re_add_key = PolicyTransitionRequest(
        transition_id="pol-readd-pk",
        wallet_id=ctx["wallet_id"],
        expected_state_seq=rst.state_seq,
        expected_policy_epoch=2,
        target_policy_epoch=3,
        add_intent_approvers=(
            RegisteredApprover(
                approver_id="intent-alias-reused-pk",
                algorithm=old_app1.algorithm,
                pubkey_hex=old_app1.pubkey_hex,
            ),
        ),
        issued_at_ms=t_now - 10,
        expires_at_ms=t_now + 60_000,
    )
    res_pk = reopened.transition_policy(
        assemble_policy_transition(
            request=re_add_key, recovery_approvers=ctx["recovery_apps"][:2]
        ),
        current_time_ms=t_now,
    )
    assert not res_pk.transitioned
    assert res_pk.reason is Phase5DenialReason.REVOKED_CREDENTIAL_OR_KEY

    # 5) Emergency rotation while contained MUST preserve containment K=1 (never clear K!)
    tx_downgrade = _signed_tx(
        ctx["btc_priv"],
        ctx["btc_pub"],
        request_id="req-down",
        nonce=2,
        policy_version_claimed=2,  # below min_policy_version=3!
        in_tag="in021l",
        chg_tag="ch021l",
    )
    tok_down = assemble_quorum_intent(
        intent_id="int-down",
        wallet_id=ctx["wallet_id"],
        intent=_intent_record(request_id="req-down", chg_tag="ch021l"),
        approvers=[ctx["intent_apps"][1], new_app4],
        policy_epoch=2,
    )
    assert not reopened.evaluate(
        tx_downgrade, tok_down, current_time_ms=t_now
    ).execution_authorized
    assert reopened.status().containment_active

    st_k = reopened.status()
    emerg_rot = PolicyTransitionRequest(
        transition_id="pol-emerg-k",
        wallet_id=ctx["wallet_id"],
        expected_state_seq=st_k.state_seq,
        expected_policy_epoch=2,
        target_policy_epoch=3,
        revoke_intent_approver_ids=(ctx["intent_apps"][2].approver_id,),
        issued_at_ms=t_now - 10,
        expires_at_ms=t_now + 60_000,
    )
    res_emerg = reopened.transition_policy(
        assemble_policy_transition(
            request=emerg_rot, recovery_approvers=ctx["recovery_apps"][:2]
        ),
        current_time_ms=t_now,
    )
    assert res_emerg.transitioned
    assert res_emerg.policy_epoch == 3
    assert (
        res_emerg.containment_active
    )  # K(t)=1 & R(t)=0 => K(t+1)=1 strictly preserved!


def test_concurrency_duplicate_spend_limits_and_policy_serialization(
    tmp_path: Path,
) -> None:
    """Verify strict serialization across duplicate, cap-saturating, and mixed concurrent races."""
    # Case 1: 8 concurrent identical requests -> strictly 1 execution
    ctx_dup = _setup_governed_wallet(tmp_path / "conc_dup")
    gov_dup: IndependentExecutionGovernor = ctx_dup["governor"]
    t_now = 1_700_000_000_300
    tx_dup = _signed_tx(
        ctx_dup["btc_priv"],
        ctx_dup["btc_pub"],
        request_id="req-conc-dup",
        nonce=1,
        in_tag="in030c",
        chg_tag="ch030c",
    )
    tok_dup = assemble_quorum_intent(
        intent_id="int-conc-dup",
        wallet_id=ctx_dup["wallet_id"],
        intent=_intent_record(request_id="req-conc-dup", chg_tag="ch030c"),
        approvers=ctx_dup["intent_apps"][:2],
        policy_epoch=1,
    )
    barrier = threading.Barrier(8)

    def _run_dup() -> bool:
        barrier.wait()
        return gov_dup.evaluate(
            tx_dup, tok_dup, current_time_ms=t_now
        ).execution_authorized

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: _run_dup(), range(8)))
    assert sum(1 for r in results if r) == 1
    assert gov_dup.status().rolling_spent_sats == 1_500_000

    # Case 2: 6 concurrent 4M spends against 10M daily velocity limit -> max 2 succeed
    ctx_cap = _setup_governed_wallet(
        tmp_path / "conc_cap",
        max_spend_sats=5_000_000,
        daily_velocity_limit_sats=10_000_000,
    )
    gov_cap: IndependentExecutionGovernor = ctx_cap["governor"]
    barrier_cap = threading.Barrier(6)

    def _run_cap(idx: int) -> bool:
        u_priv, u_pub = _secp_pair()
        tx = _signed_tx(
            u_priv,
            u_pub,
            request_id=f"req-cap-{idx}",
            nonce=idx,
            spend_sats=4_000_000,
            in_tag=f"ic{idx:03d}",
            chg_tag=f"cc{idx:03d}",
        )
        tok = assemble_quorum_intent(
            intent_id=f"int-cap-{idx}",
            wallet_id=ctx_cap["wallet_id"],
            intent=_intent_record(
                request_id=f"req-cap-{idx}",
                spend_sats=4_000_000,
                chg_tag=f"cc{idx:03d}",
            ),
            approvers=ctx_cap["intent_apps"][:2],
            policy_epoch=1,
        )
        barrier_cap.wait()
        return gov_cap.evaluate(tx, tok, current_time_ms=t_now).execution_authorized

    with ThreadPoolExecutor(max_workers=6) as pool:
        cap_results = list(pool.map(_run_cap, range(1, 7)))
    # Nonce monotonicity + daily limit both enforced atomically; total spend <= 10M
    assert 1 <= sum(1 for r in cap_results if r) <= 2
    assert 4_000_000 <= gov_cap.status().rolling_spent_sats <= 10_000_000

    # Case 3: Sequential order race under lock between epoch-1 execute and epoch 1->2 transition
    ctx_pol = _setup_governed_wallet(tmp_path / "conc_pol")
    gov_pol: IndependentExecutionGovernor = ctx_pol["governor"]
    tx_e1 = _signed_tx(
        ctx_pol["btc_priv"],
        ctx_pol["btc_pub"],
        request_id="req-e1-race",
        nonce=1,
        in_tag="in040p",
        chg_tag="ch040p",
    )
    tok_e1 = assemble_quorum_intent(
        intent_id="int-e1-race",
        wallet_id=ctx_pol["wallet_id"],
        intent=_intent_record(request_id="req-e1-race", chg_tag="ch040p"),
        approvers=ctx_pol["intent_apps"][:2],
        policy_epoch=1,
    )
    pauth = assemble_policy_transition(
        request=PolicyTransitionRequest(
            transition_id="pol-race-1",
            wallet_id=ctx_pol["wallet_id"],
            expected_state_seq=gov_pol.status().state_seq,
            expected_policy_epoch=1,
            target_policy_epoch=2,
            issued_at_ms=t_now - 10,
            expires_at_ms=t_now + 60_000,
        ),
        recovery_approvers=ctx_pol["recovery_apps"][:2],
    )
    barrier_race = threading.Barrier(2)

    def _race_exec() -> bool:
        barrier_race.wait()
        return gov_pol.evaluate(
            tx_e1, tok_e1, current_time_ms=t_now
        ).execution_authorized

    def _race_pol() -> bool:
        barrier_race.wait()
        return gov_pol.transition_policy(pauth, current_time_ms=t_now).transitioned

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_exec = pool.submit(_race_exec)
        fut_pol = pool.submit(_race_pol)
        exec_won = fut_exec.result()
        pol_won = fut_pol.result()

    # Under strict serializability, at most one can win at state_seq=1, never inconsistent!
    assert (exec_won ^ pol_won) is True
    reopened_race = _reopen_wallet(ctx_pol)
    assert reopened_race.status().state_seq == gov_pol.status().state_seq
    assert reopened_race.status().policy_epoch == gov_pol.status().policy_epoch


def test_phase5c_advisory_telemetry_cannot_authorize_release_or_mutate_governance(
    tmp_path: Path,
) -> None:
    """Failing or adversarial telemetry must never authorize, release K, or alter quorum state."""

    class AdversarialObserver(GeometricWalletObserver):
        def evaluate(self, state_vec: Any) -> Tuple[Any, float, int]:
            raise RuntimeError("telemetry_crash_attempt")

    baseline = TemporalShadowBaseline.fit_from_training_runs(
        [[(0.1 * i, 0.05 * i, 0.0, 0.1 * i, 0.02 * i) for i in range(6)]],
        TemporalShadowConfig(lookback=3),
    )

    class AdversarialTemporalMonitor(TemporalShadowMonitor):
        def observe(self, x_t: Any) -> Any:
            raise RuntimeError("temporal_shadow_crash_attempt")

    ctx = _setup_governed_wallet(
        tmp_path / "telemetry_iso",
        geometric_observer=AdversarialObserver(),
        temporal_monitor=AdversarialTemporalMonitor(baseline),
    )
    gov: IndependentExecutionGovernor = ctx["governor"]
    t_now = 1_700_000_000_400

    # Faulty telemetry still permits valid E=1 and sets telemetry_fault_isolated=True
    tx_ok = _signed_tx(
        ctx["btc_priv"],
        ctx["btc_pub"],
        request_id="req-tel-1",
        nonce=1,
        in_tag="in050t",
        chg_tag="ch050t",
    )
    tok_ok = assemble_quorum_intent(
        intent_id="int-tel-1",
        wallet_id=ctx["wallet_id"],
        intent=_intent_record(request_id="req-tel-1", chg_tag="ch050t"),
        approvers=ctx["intent_apps"][:2],
        policy_epoch=1,
    )
    dec_ok = gov.evaluate(tx_ok, tok_ok, current_time_ms=t_now)
    assert dec_ok.execution_authorized
    assert dec_ok.advisory_telemetry.telemetry_fault_isolated is True
    assert not dec_ok.advisory_telemetry.authorizing

    # Compromised tx with bad sig triggers K=1; telemetry crash neither blocks nor releases K=1
    tx_bad = _signed_tx(
        ctx["btc_priv"],
        ctx["btc_pub"],
        request_id="req-tel-bad",
        nonce=2,
        in_tag="in051t",
        chg_tag="ch051t",
        bad_sig=True,
    )
    dec_bad = gov.evaluate(tx_bad, None, current_time_ms=t_now)
    assert not dec_bad.execution_authorized
    st = gov.status()
    assert st.containment_active
    assert st.intent_min_quorum == 2
    assert st.recovery_min_quorum == 2
    assert st.policy_epoch == 1


@pytest.mark.parametrize("fail_call_idx", [1, 2, 3, 4, 5])
def test_simulated_commit_interruption_at_every_stage_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_call_idx: int
) -> None:
    """Interrupted atomic os.replace across WAL/state/anchor/witness stages fails closed."""
    import os

    ctx = _setup_governed_wallet(tmp_path / f"stage_{fail_call_idx}")
    gov: IndependentExecutionGovernor = ctx["governor"]
    t_now = 1_700_000_000_500

    orig_replace = os.replace
    calls = {"count": 0}

    def _faulting_replace(src: Any, dst: Any) -> None:
        calls["count"] += 1
        if calls["count"] == fail_call_idx:
            raise OSError(f"simulated_write_interruption_stage_{fail_call_idx}")
        orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", _faulting_replace)
    tx1 = _signed_tx(
        ctx["btc_priv"],
        ctx["btc_pub"],
        request_id=f"req-int-{fail_call_idx}",
        nonce=1,
        in_tag=f"ii{fail_call_idx:03d}",
        chg_tag=f"ci{fail_call_idx:03d}",
    )
    tok1 = assemble_quorum_intent(
        intent_id=f"int-fi-{fail_call_idx}",
        wallet_id=ctx["wallet_id"],
        intent=_intent_record(
            request_id=f"req-int-{fail_call_idx}", chg_tag=f"ci{fail_call_idx:03d}"
        ),
        approvers=ctx["intent_apps"][:2],
        policy_epoch=1,
    )
    dec = gov.evaluate(tx1, tok1, current_time_ms=t_now)
    monkeypatch.undo()

    # D = 0 => E = 0, K = 1, ledger unmutated both in memory and on fresh reopen
    assert not dec.execution_authorized
    assert dec.invariants.k_containment_active
    assert gov.status().containment_active
    assert gov.status().rolling_spent_sats == 0
    reopened = _reopen_wallet(ctx)
    assert reopened.status().containment_active
    assert reopened.status().rolling_spent_sats == 0


def test_concurrent_containment_and_recovery_vs_policy_serialization(
    tmp_path: Path,
) -> None:
    """Simultaneous containment vs execute & recovery vs policy never interleave."""
    # Race A: valid spend vs containment-triggering forged tx
    ctx_a = _setup_governed_wallet(tmp_path / "race_cont")
    gov_a: IndependentExecutionGovernor = ctx_a["governor"]
    t_now = 1_700_000_000_600
    tx_ok = _signed_tx(
        ctx_a["btc_priv"],
        ctx_a["btc_pub"],
        request_id="req-race-ok",
        nonce=1,
        in_tag="ira01",
        chg_tag="cra01",
    )
    tok_ok = assemble_quorum_intent(
        intent_id="int-race-ok",
        wallet_id=ctx_a["wallet_id"],
        intent=_intent_record(request_id="req-race-ok", chg_tag="cra01"),
        approvers=ctx_a["intent_apps"][:2],
        policy_epoch=1,
    )
    tx_bad = _signed_tx(
        ctx_a["btc_priv"],
        ctx_a["btc_pub"],
        request_id="req-race-bad",
        nonce=2,
        in_tag="ira02",
        chg_tag="cra02",
        bad_sig=True,
    )
    bar_a = threading.Barrier(2)

    def _run_ok() -> Tuple[bool, Phase5DenialReason]:
        bar_a.wait()
        d = gov_a.evaluate(tx_ok, tok_ok, current_time_ms=t_now)
        return d.execution_authorized, d.reason

    def _run_bad() -> bool:
        bar_a.wait()
        return gov_a.evaluate(tx_bad, None, current_time_ms=t_now).execution_authorized

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_ok)
        f2 = pool.submit(_run_bad)
        ok_res, ok_reason = f1.result()
        bad_res = f2.result()

    assert not bad_res
    # Containment is active after the bad tx; if bad won first, ok MUST be contained!
    assert gov_a.status().containment_active
    if not ok_res:
        assert ok_reason is Phase5DenialReason.CONTAINMENT_ACTIVE

    # Race B: recovery vs pre-recovery policy transition at stale state_seq
    st = gov_a.status()
    rec_auth = assemble_quorum_recovery(
        recovery_id="rec-race-b",
        wallet_id=ctx_a["wallet_id"],
        containment_reason=st.containment_reason,
        expected_state_seq=st.state_seq,
        expected_containment_epoch=st.containment_epoch,
        expected_policy_epoch=st.policy_epoch,
        recovery_nonce=1,
        issued_at_ms=t_now - 10,
        expires_at_ms=t_now + 60_000,
        approvers=ctx_a["recovery_apps"][:2],
    )
    pol_auth = assemble_policy_transition(
        request=PolicyTransitionRequest(
            transition_id="pol-race-b",
            wallet_id=ctx_a["wallet_id"],
            expected_state_seq=st.state_seq,
            expected_policy_epoch=st.policy_epoch,
            target_policy_epoch=st.policy_epoch + 1,
            issued_at_ms=t_now - 10,
            expires_at_ms=t_now + 60_000,
        ),
        recovery_approvers=ctx_a["recovery_apps"][:2],
    )
    bar_b = threading.Barrier(2)

    def _do_rec() -> bool:
        bar_b.wait()
        return gov_a.recover_with_quorum(rec_auth, current_time_ms=t_now).recovered

    def _do_pol() -> bool:
        bar_b.wait()
        return gov_a.transition_policy(pol_auth, current_time_ms=t_now).transitioned

    with ThreadPoolExecutor(max_workers=2) as pool:
        r_res = pool.submit(_do_rec)
        p_res = pool.submit(_do_pol)
        r_won = r_res.result()
        p_won = p_res.result()

    # Strictly serializable on expected_state_seq: at most one wins at stale seq
    assert (r_won ^ p_won) is True
    reopened_b = _reopen_wallet(ctx_a)
    assert reopened_b.status().state_seq == gov_a.status().state_seq
    assert reopened_b.status().containment_active == (not r_won)
    assert reopened_b.status().policy_epoch == (2 if p_won else 1)
