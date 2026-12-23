"""Disposable offline fixtures shared by the Phase 5D/5E validation runners."""

from dataclasses import replace
from pathlib import Path

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    FileContinuityWitness,
    HmacTestFixtureVerifier,
    IndependentExecutionGovernor,
    IntentRecord,
    NetworkMode,
    PersistentWalletSimulator,
    QuorumIntentVerifier,
    ScriptType,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    assemble_quorum_intent,
    assemble_quorum_recovery,
    create_phase5_policy,
    create_phase5c_governor,
    open_phase5c_governor,
)

NOW = 1_700_000_000_200
WALLET = "phase5-validation-fixture"
AMOUNT = 100_000
SIGNER = HmacTestFixtureVerifier(b"phase5-validation-fixture-only-signer")
AUTHORITY = b"phase5-validation-fixture-only-containment"
INTEGRITY = b"phase5-validation-fixture-only-state"
WITNESS_KEY = b"phase5-validation-fixture-only-witness"


def _address(tag):
    return f"bcrt1q{tag:<34}".replace(" ", "0")


def candidate(nonce=1):
    pubkey = "02" + f"{nonce:064x}"
    request = f"validation-request-{nonce}"
    recipient, change = _address("recipient"), _address(f"change{nonce}")
    draft = WalletCandidateTx(
        request_id=request,
        network=NetworkMode.REGTEST,
        action_kind=WalletActionKind.SPEND,
        inputs=(
            TxInputSpec(
                f"{nonce:064x}",
                0,
                500_000,
                ScriptType.P2WPKH_UNEXPOSED,
                pubkey,
                _address(f"input{nonce}"),
            ),
        ),
        outputs=(
            TxOutputSpec(recipient, AMOUNT),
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
        expected_spend_sats=AMOUNT,
        max_fee_sats=2_000,
        owned_change_addresses=(change,),
        required_quorum_approvals=2,
        obtained_quorum_approvals=2,
        environment_attested_clean=True,
        current_time_ms=NOW,
    )
    return tx, intent


class FixtureWitness(FileContinuityWitness):
    """Represents an ordinary unavailable witness service."""

    unavailable = False

    def commit_checkpoint(self, checkpoint):
        if self.unavailable:
            raise OSError("fixture witness service unavailable")
        super().commit_checkpoint(checkpoint)


class ControlFixture:
    def __init__(self, root: Path, intent_approvers=None, recovery_approvers=None):
        self.root = root
        self.path = root / "wallet"
        self.witness = FixtureWitness(
            root / "external" / "checkpoint.json", WITNESS_KEY
        )
        self.intent = intent_approvers or [
            AsymmetricIntentApprover.generate(f"intent-{i}") for i in range(3)
        ]
        self.recovery = recovery_approvers or [
            AsymmetricIntentApprover.generate(f"recovery-{i}") for i in range(3)
        ]

    def _config(self):
        return dict(
            classical_verifier=SIGNER,
            wallet_id=WALLET,
            authority_secret=AUTHORITY,
            integrity_key=INTEGRITY,
        )

    def create(self, architecture="phase5c", max_spend_sats=1_000_000):
        policy = create_phase5_policy(max_spend_sats=max_spend_sats)
        if architecture == "phase5c":
            return create_phase5c_governor(
                self.path,
                policy=policy,
                witness=self.witness,
                intent_approvers=[a.public_descriptor() for a in self.intent],
                intent_min_quorum=2,
                recovery_approvers=[a.public_descriptor() for a in self.recovery],
                recovery_min_quorum=2,
                min_intent_quorum_floor=2,
                min_recovery_quorum_floor=2,
                **self._config(),
            )
        if architecture not in ("phase5b_local", "phase5b_witness"):
            raise ValueError("Unknown fixture architecture")
        witness_required = architecture == "phase5b_witness"
        simulator = PersistentWalletSimulator.initialize(
            self.path,
            policy=policy,
            witness=self.witness if witness_required else None,
            require_witness=witness_required,
            **self._config(),
        )
        verifier = QuorumIntentVerifier(
            [a.public_descriptor() for a in self.intent], min_quorum=2
        )
        return IndependentExecutionGovernor(simulator, intent_authority=verifier)

    def reopen(self):
        return open_phase5c_governor(
            self.path,
            witness=self.witness,
            fallback_intent_approvers=[a.public_descriptor() for a in self.intent],
            fallback_intent_min_quorum=2,
            fallback_recovery_approvers=[a.public_descriptor() for a in self.recovery],
            fallback_recovery_min_quorum=2,
            min_intent_quorum_floor=2,
            min_recovery_quorum_floor=2,
            **self._config(),
        )

    def authorize(self, nonce=1, epoch=1, count=2, expired=False, approvers=None):
        tx, intent = candidate(nonce)
        auth = assemble_quorum_intent(
            intent_id=f"validation-intent-{nonce}",
            wallet_id=WALLET,
            intent=intent,
            approvers=self.intent[:count] if approvers is None else approvers,
            issued_at_ms=NOW - 1000 if expired else NOW,
            expires_at_ms=NOW - 1 if expired else NOW + 1000,
            policy_epoch=epoch,
        )
        return tx, auth

    def recovery_authorization(self, status):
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
            approvers=self.recovery[:2],
        )
