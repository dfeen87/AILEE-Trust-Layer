"""Offline control-conformance checks for the Phase 5C public governor API.

All transaction candidates, signing keys, addresses and state directories are
test fixtures. No blockchain node, funds, network or attack runner is used.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    FileContinuityWitness,
    HmacTestFixtureVerifier,
    IntentRecord,
    NetworkMode,
    Phase5DenialReason,
    PolicyTransitionRequest,
    RecoveryRequest,
    ScriptType,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    WalletDenialReason,
    WalletStateIntegrityError,
    assemble_policy_transition,
    assemble_quorum_intent,
    assemble_quorum_recovery,
    create_phase5_policy,
    create_phase5c_governor,
    open_phase5c_governor,
)

pytest.importorskip("cryptography")

NOW = 1_700_000_000_200
WALLET = "phase5c-control-fixture"
SIGNER = HmacTestFixtureVerifier(b"fixture-only-signing-key-phase5c")
AUTHORITY = b"fixture-only-containment-key-phase5c"
INTEGRITY = b"fixture-only-state-integrity-key-phase5c"
WITNESS_KEY = b"fixture-only-witness-key-phase5c"


def _address(tag):
    return f"bcrt1q{tag:<34}".replace(" ", "0")


def _candidate(nonce=1):
    pubkey = "02" + f"{nonce:064x}"
    request = f"request-{nonce}"
    recipient, change = _address("recipient"), _address(f"change{nonce}")
    draft = WalletCandidateTx(
        request_id=request,
        network=NetworkMode.REGTEST,
        action_kind=WalletActionKind.SPEND,
        inputs=(
            TxInputSpec(
                txid=f"{nonce:064x}",
                vout=0,
                amount_sats=500_000,
                script_type=ScriptType.P2WPKH_UNEXPOSED,
                pubkey_hex=pubkey,
                address=_address(f"input{nonce}"),
            ),
        ),
        outputs=(
            TxOutputSpec(recipient, 100_000, is_change=False),
            TxOutputSpec(change, 398_000, is_change=True),
        ),
        fee_sats=2_000,
        tx_vbytes=200,
        nonce=nonce,
        created_at_ms=NOW - 100,
        policy_version_claimed=2,
        classical_pubkey_hex=pubkey,
        classical_signature_hex="00",
    )
    tx = replace(
        draft,
        classical_signature_hex=SIGNER.sign(draft.canonical_message_bytes(), pubkey),
    )
    intent = IntentRecord(
        request_id=request,
        expected_recipient_address=recipient,
        expected_spend_sats=100_000,
        max_fee_sats=2_000,
        owned_change_addresses=(change,),
        required_quorum_approvals=2,
        obtained_quorum_approvals=2,
        environment_attested_clean=True,
        current_time_ms=NOW,
    )
    return tx, intent


class _Fixture:
    def __init__(self, path: Path, witness=None):
        self.path = path / "wallet"
        self.witness = witness or FileContinuityWitness(
            path / "external" / "checkpoint.json", WITNESS_KEY
        )
        self.intent = [
            AsymmetricIntentApprover.generate(f"intent-{i}") for i in range(3)
        ]
        self.recovery = [
            AsymmetricIntentApprover.generate(f"recovery-{i}") for i in range(3)
        ]

    def config(self):
        return dict(
            classical_verifier=SIGNER,
            wallet_id=WALLET,
            authority_secret=AUTHORITY,
            integrity_key=INTEGRITY,
            witness=self.witness,
            min_intent_quorum_floor=2,
            min_recovery_quorum_floor=2,
        )

    def create(self, **overrides):
        config = self.config()
        config.update(overrides)
        return create_phase5c_governor(
            self.path,
            intent_approvers=[a.public_descriptor() for a in self.intent],
            intent_min_quorum=2,
            recovery_approvers=[a.public_descriptor() for a in self.recovery],
            recovery_min_quorum=2,
            **config,
        )

    def open(self):
        return open_phase5c_governor(
            self.path,
            fallback_intent_approvers=[a.public_descriptor() for a in self.intent],
            fallback_intent_min_quorum=2,
            fallback_recovery_approvers=[a.public_descriptor() for a in self.recovery],
            fallback_recovery_min_quorum=2,
            **self.config(),
        )

    def authorize(self, nonce=1, epoch=1, approvers=None):
        tx, intent = _candidate(nonce)
        auth = assemble_quorum_intent(
            intent_id=f"intent-candidate-{nonce}",
            wallet_id=WALLET,
            intent=intent,
            approvers=self.intent[:2] if approvers is None else approvers,
            policy_epoch=epoch,
        )
        return tx, auth

    def recovery_authorization(self, status, count=2):
        return assemble_quorum_recovery(
            recovery_id=f"recovery-{status.state_seq}",
            wallet_id=WALLET,
            containment_reason=status.containment_reason,
            expected_state_seq=status.state_seq,
            expected_containment_epoch=status.containment_epoch,
            expected_policy_epoch=status.policy_epoch,
            recovery_nonce=status.last_recovery_nonce + 1,
            issued_at_ms=NOW - 1,
            expires_at_ms=NOW + 1,
            approvers=self.recovery[:count],
        )


def test_nominal_authorization_commits_witness_and_reopens(tmp_path):
    fixture = _Fixture(tmp_path)
    gov = fixture.create()
    before = gov.status()
    assert before.witness_verified is True
    tx, auth = fixture.authorize()
    result = gov.evaluate(tx, auth, current_time_ms=NOW)
    assert result.execution_authorized
    assert result.advisory_telemetry.authorizing is False
    after = gov.status()
    assert after.state_seq == before.state_seq + 1
    assert after.last_tx_nonce == 1
    assert after.rolling_spent_sats == 100_000
    assert after.state_digest != before.state_digest
    assert fixture.open().status() == after


def test_missing_authorization_is_a_denial_without_spend(tmp_path):
    fixture = _Fixture(tmp_path)
    gov = fixture.create()
    tx, _ = _candidate()
    result = gov.evaluate(tx, None, current_time_ms=NOW)
    assert not result.execution_authorized
    assert result.reason is Phase5DenialReason.MISSING_AUTHENTICATED_INTENT
    after = fixture.open().status()
    assert after.rolling_spent_sats == 0
    assert after.last_tx_nonce == 0


def test_operator_containment_and_independent_recovery(tmp_path):
    fixture = _Fixture(tmp_path)
    gov = fixture.create()
    assert gov.simulator.record_governed_denial(
        WalletDenialReason.ENVIRONMENT_COMPROMISED,
        trigger_containment=True,
        containment_reason="operator_hold",
    )
    gov = fixture.open()
    before = gov.status()
    assert before.containment_active
    tx, auth = fixture.authorize()
    assert not gov.evaluate(tx, auth, current_time_ms=NOW).execution_authorized
    assert not gov.simulator.recover_containment(RecoveryRequest(token=None)).recovered
    denied = gov.recover_with_quorum(
        fixture.recovery_authorization(gov.status(), count=1), current_time_ms=NOW
    )
    assert not denied.recovered
    assert gov.status().containment_active
    result = gov.recover_with_quorum(
        fixture.recovery_authorization(gov.status()), current_time_ms=NOW
    )
    assert result.recovered
    after = fixture.open().status()
    assert not after.containment_active
    assert after.last_recovery_nonce == before.last_recovery_nonce + 1
    assert after.rolling_spent_sats == 0


def test_authorized_rotation_preserves_epoch_and_quorum(tmp_path):
    fixture = _Fixture(tmp_path)
    gov = fixture.create()
    old = fixture.intent[0]
    new = AsymmetricIntentApprover.generate("intent-rotated")
    request = PolicyTransitionRequest(
        transition_id="rotate-1",
        wallet_id=WALLET,
        expected_state_seq=gov.status().state_seq,
        expected_policy_epoch=1,
        target_policy_epoch=2,
        new_policy=create_phase5_policy(max_spend_sats=1_000_000),
        add_intent_approvers=(new.public_descriptor(),),
        revoke_intent_approver_ids=(old.approver_id,),
        issued_at_ms=NOW - 1,
        expires_at_ms=NOW + 1,
    )
    decision = gov.transition_policy(
        assemble_policy_transition(
            request=request, recovery_approvers=fixture.recovery[:2]
        ),
        current_time_ms=NOW,
    )
    assert decision.transitioned
    reopened = fixture.open()
    status = reopened.status()
    assert status.policy_epoch == 2
    assert status.intent_min_quorum == 2
    assert old.approver_id in status.revoked_approver_ids
    assert new.approver_id in status.active_intent_approver_ids
    tx, auth = fixture.authorize(epoch=2, approvers=(new, fixture.intent[1]))
    assert reopened.evaluate(tx, auth, current_time_ms=NOW).execution_authorized


def test_independent_witness_configuration_is_required(tmp_path):
    fixture = _Fixture(tmp_path)
    with pytest.raises(ValueError, match="independent continuity witness"):
        fixture.create(witness=None)
    inside = FileContinuityWitness(fixture.path / "checkpoint.json", WITNESS_KEY)
    with pytest.raises(ValueError, match="outside the state directory"):
        fixture.create(witness=inside)
    shared_key = FileContinuityWitness(tmp_path / "shared.json", INTEGRITY)
    with pytest.raises(ValueError, match="distinct integrity key"):
        fixture.create(witness=shared_key)
    assert not fixture.path.exists()


def test_phase5c_requires_public_governor_entry_point(tmp_path):
    fixture = _Fixture(tmp_path)
    gov = fixture.create()
    tx, intent = _candidate()
    with pytest.raises(WalletStateIntegrityError, match="governed evaluation"):
        gov.simulator.evaluate_tx(tx, intent)
    assert gov.status().rolling_spent_sats == 0


class _UnavailableWitness(FileContinuityWitness):
    unavailable = False

    def commit_checkpoint(self, checkpoint):
        if self.unavailable:
            raise OSError("synthetic witness service unavailable")
        super().commit_checkpoint(checkpoint)


def test_witness_commit_failure_keeps_execution_unauthorized(tmp_path):
    witness = _UnavailableWitness(
        tmp_path / "external" / "checkpoint.json", WITNESS_KEY
    )
    fixture = _Fixture(tmp_path, witness)
    gov = fixture.create()
    before = gov.status()
    witness.unavailable = True
    tx, auth = fixture.authorize()
    assert not gov.evaluate(tx, auth, current_time_ms=NOW).execution_authorized
    assert gov.status().containment_active
    assert gov.status().last_tx_nonce == before.last_tx_nonce
    witness.unavailable = False
    reopened = fixture.open()
    assert reopened.status().containment_active
    assert reopened.status().integrity_compromised
    assert not reopened.recover_with_quorum(
        fixture.recovery_authorization(reopened.status()), current_time_ms=NOW
    ).recovered


def test_stale_handle_requires_reopen_after_normal_commit(tmp_path):
    fixture = _Fixture(tmp_path)
    first = fixture.create()
    second = fixture.open()
    tx, auth = fixture.authorize()
    assert first.evaluate(tx, auth, current_time_ms=NOW).execution_authorized
    committed = first.status()
    next_tx, next_auth = fixture.authorize(nonce=2)
    assert not second.evaluate(
        next_tx, next_auth, current_time_ms=NOW
    ).execution_authorized
    assert fixture.open().status() == committed
