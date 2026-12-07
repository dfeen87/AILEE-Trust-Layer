# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 3 tests: NIST FIPS 203/204/205 hybrid auth, migration SM, & containment."""

import hashlib
import itertools
from dataclasses import replace

import pytest

from ailee.domains.wallet_governance import (
    ContainmentReleaseToken,
    ExecutionGateInputs,
    HmacTestFixtureVerifier,
    HybridBindingContext,
    HybridDualAuthorizer,
    IndependentContainmentGuard,
    IntentRecord,
    MLKEMAlgorithm,
    MLKEMSupportingChannel,
    MigrationState,
    MigrationTransitionEvidence,
    NetworkMode,
    PQKeyPair,
    PQSignatureAlgorithm,
    QuantumMigrationStateMachine,
    ScriptType,
    Secp256k1EcdsaVerifier,
    StandardsPQVerifier,
    TxInputSpec,
    TxOutputSpec,
    UnsupportedPQCBackendError,
    WalletActionKind,
    WalletCandidateTx,
    WalletGovernancePipeline,
    WalletLedgerState,
    WalletPolicyConfig,
    evaluate_post_quantum_execution_gate,
)
from ailee.domains.wallet_governance.pqc_hybrid import _find_pqc_openssl


def _has_mldsa() -> bool:
    try:
        from cryptography.hazmat.primitives.asymmetric import mldsa  # noqa: F401

        return True
    except ImportError:
        return False


def test_exhaustive_256_truth_table_post_quantum_execution_gate():
    """Verify all 2^8 Boolean combinations of Section 21 invariants."""
    for bits in itertools.product((False, True), repeat=8):
        v_c, v_pq, req_pq, intent, perm, integrity, geo, containment = bits
        inputs = ExecutionGateInputs(
            v_classical=v_c,
            v_pq=v_pq,
            required_pq=req_pq,
            intent_verified=intent,
            permissions_valid=perm,
            tx_integrity_valid=integrity,
            geometric_admissible=geo,
            containment_active=containment,
        )
        allowed, reason = evaluate_post_quantum_execution_gate(inputs)
        expected = (
            (not containment)
            and v_c
            and ((not req_pq) or v_pq)
            and intent
            and perm
            and integrity
            and geo
        )
        assert allowed is expected
        if not geo or containment or not v_c or (req_pq and not v_pq) or not intent:
            assert not allowed, f"Invariant violated for {inputs}: {reason}"


def test_migration_state_machine_lifecycle_and_anti_rollback():
    cont = IndependentContainmentGuard()
    sm = QuantumMigrationStateMachine(cont, zonotope_scale=0.90)
    nominal_5d = (0.05, 0.05, 0.0, 0.1, 0.05)

    def ev(
        target: MigrationState,
        *,
        c_ok: bool = True,
        pq_ok: bool = True,
        intent: bool = True,
        clean: bool = True,
        script: ScriptType = ScriptType.BIP360_P2MR_SIMULATED,
        pq_reg: bool = True,
        exposed: int = 0,
        vec: tuple = nominal_5d,
        token=None,
    ) -> MigrationTransitionEvidence:
        return MigrationTransitionEvidence(
            target_state=target,
            classical_sig_valid=c_ok,
            pq_sig_valid=pq_ok,
            intent_verified=intent,
            environment_clean=clean,
            destination_script=script,
            pq_keys_registered=pq_reg,
            exposed_utxos_remaining=exposed,
            operational_state_5d=vec,
            containment_release_token=token,
        )

    assert sm.state is MigrationState.CLASSICAL_OPERATION
    assert sm.transition(ev(MigrationState.EXPOSURE_ASSESSMENT)).executed
    # Reject migration to exposed script
    bad_prep = sm.transition(
        ev(MigrationState.MIGRATION_PREPARATION, script=ScriptType.P2TR_KEY_PATH)
    )
    assert not bad_prep.executed and sm.state is MigrationState.EXPOSURE_ASSESSMENT

    assert sm.transition(ev(MigrationState.MIGRATION_PREPARATION)).executed
    # Geometric veto blocks transition without latching containment
    geo_veto = sm.transition(
        ev(MigrationState.HYBRID_AUTHORIZATION, vec=(0.95, -0.95, 0.95, -0.95, 0.95))
    )
    assert not geo_veto.executed and geo_veto.reason == "MIGRATION_GEOMETRIC_VETO"
    assert not cont.active

    # Valid forward path to QUANTUM_RESISTANT_CONFIGURATION
    assert sm.transition(ev(MigrationState.HYBRID_AUTHORIZATION)).executed
    # Cannot verify migration if exposed UTXOs remain
    assert not sm.transition(
        ev(MigrationState.MIGRATION_VERIFICATION, exposed=2)
    ).executed
    assert sm.transition(ev(MigrationState.MIGRATION_VERIFICATION, exposed=0)).executed
    assert sm.transition(ev(MigrationState.QUANTUM_RESISTANT_CONFIGURATION)).executed
    assert sm.prohibited_classical_locked

    # Rollback attack to CLASSICAL_OPERATION is blocked & triggers CONTAINMENT
    rollback = sm.transition(ev(MigrationState.CLASSICAL_OPERATION))
    assert not rollback.executed and rollback.reason == "UNSAFE_ROLLBACK_ATTEMPT"
    assert sm.state is MigrationState.CONTAINMENT and cont.active

    # Untrusted forged token cannot clear containment
    assert not sm.transition(
        ev(
            MigrationState.EXPOSURE_ASSESSMENT,
            token=ContainmentReleaseToken("attacker", 1, "ff" * 32),
        )
    ).executed
    assert sm.state is MigrationState.CONTAINMENT

    # Independent authority token recovers safely into EXPOSURE_ASSESSMENT (not CLASSICAL!)
    token = cont.issue_release_token("pq-migration-ops", 42)
    recovered = sm.transition(ev(MigrationState.EXPOSURE_ASSESSMENT, token=token))
    assert recovered.executed and sm.state is MigrationState.EXPOSURE_ASSESSMENT
    assert sm.prohibited_classical_locked
    # Still cannot return to prohibited CLASSICAL_OPERATION
    assert not sm.transition(ev(MigrationState.CLASSICAL_OPERATION)).executed


@pytest.mark.skipif(not _has_mldsa(), reason="cryptography ML-DSA/ML-KEM unavailable")
def test_mldsa_hybrid_authorization_defenses_and_mlkem_channel():
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    c_priv = ec.generate_private_key(ec.SECP256K1())
    c_pub = c_priv.public_key().public_bytes(
        Encoding.X962, PublicFormat.CompressedPoint
    )
    pq_key = PQKeyPair(PQSignatureAlgorithm.ML_DSA_65)
    pq_key_other = PQKeyPair(PQSignatureAlgorithm.ML_DSA_65)

    tx_commit = hashlib.sha256(b"regtest-psbt-commitment").digest()
    ctx = HybridBindingContext(
        network=NetworkMode.REGTEST,
        tx_commitment_bytes=tx_commit,
        classical_alg="ECDSA-SECP256K1-SHA256",
        pq_alg=PQSignatureAlgorithm.ML_DSA_65,
        classical_pubkey_bytes=c_pub,
        pq_pubkey_bytes=pq_key.public_key_bytes,
        policy_epoch=10,
        intent_digest_hex="ab" * 32,
    )
    msg = ctx.canonical_message()
    c_sig_hex = c_priv.sign(msg, ec.ECDSA(hashes.SHA256())).hex()
    pq_sig_hex = pq_key.sign(msg).hex()

    authorizer = HybridDualAuthorizer(
        Secp256k1EcdsaVerifier().verify, StandardsPQVerifier()
    )
    ok = authorizer.verify_hybrid(
        ctx, c_sig_hex, pq_sig_hex, claimed_pq_alg=PQSignatureAlgorithm.ML_DSA_65
    )
    assert ok.authorized and ok.classical_valid and ok.pq_valid
    assert (
        ok.wallet_local_enforcement_only and not ok.prevents_onchain_exposed_key_spend
    )

    # 1. Partial signature / corrupted classical or PQ signature
    assert not authorizer.verify_hybrid(
        ctx, "00", pq_sig_hex, claimed_pq_alg=PQSignatureAlgorithm.ML_DSA_65
    ).authorized
    assert not authorizer.verify_hybrid(
        ctx, c_sig_hex, "00", claimed_pq_alg=PQSignatureAlgorithm.ML_DSA_65
    ).authorized

    # 2. Algorithm downgrade attack
    downgrade = authorizer.verify_hybrid(
        ctx, c_sig_hex, pq_sig_hex, claimed_pq_alg=PQSignatureAlgorithm.ML_DSA_44
    )
    assert (
        not downgrade.authorized
        and downgrade.reason == "ALGORITHM_DOWNGRADE_OR_MISMATCH"
    )

    # 3. Signature substitution (PQ signature from another key)
    other_pq_sig_hex = pq_key_other.sign(msg).hex()
    assert not authorizer.verify_hybrid(
        ctx, c_sig_hex, other_pq_sig_hex, claimed_pq_alg=PQSignatureAlgorithm.ML_DSA_65
    ).authorized

    # 4. Cross-protocol / epoch replay
    replayed_ctx = replace(ctx, policy_epoch=11)
    assert not authorizer.verify_hybrid(
        replayed_ctx,
        c_sig_hex,
        pq_sig_hex,
        claimed_pq_alg=PQSignatureAlgorithm.ML_DSA_65,
    ).authorized

    # 5. End-to-end WalletGovernancePipeline with require_pq_hybrid=True
    draft = WalletCandidateTx(
        request_id="req-pq-1",
        network=NetworkMode.REGTEST,
        action_kind=WalletActionKind.MIGRATE_TO_PQ,
        inputs=(
            TxInputSpec(
                "cc" * 32,
                0,
                5_000_000,
                ScriptType.P2WPKH_UNEXPOSED,
                c_pub.hex(),
                "bcrt1qfreshpqin00000000000000000000000",
            ),
        ),
        outputs=(
            TxOutputSpec(
                "bcrt1qpqsafe0000000000000000000000000",
                4_995_000,
                is_change=False,
                script_type=ScriptType.BIP360_P2MR_SIMULATED,
            ),
        ),
        fee_sats=5_000,
        tx_vbytes=250,
        nonce=1,
        created_at_ms=1_780_200_000_000,
        policy_version_claimed=3,
        classical_pubkey_hex=c_pub.hex(),
        classical_signature_hex="00",
        pq_algorithm=PQSignatureAlgorithm.ML_DSA_65.value,
        pq_pubkey_hex=pq_key.public_key_bytes.hex(),
        pq_signature_hex="00",
    )
    tx_msg = draft.canonical_message_bytes()
    signed_tx = replace(
        draft,
        classical_signature_hex=c_priv.sign(tx_msg, ec.ECDSA(hashes.SHA256())).hex(),
        pq_signature_hex=pq_key.sign(tx_msg).hex(),
    )
    pipe = WalletGovernancePipeline(
        WalletPolicyConfig(
            require_pq_hybrid=True,
            enrolled_pq_pubkeys=(pq_key.public_key_bytes.hex(),),
        ),
        WalletLedgerState(),
        IndependentContainmentGuard(),
        Secp256k1EcdsaVerifier(),
        pq_verifier=StandardsPQVerifier(),
    )
    intent = IntentRecord(
        request_id="req-pq-1",
        expected_recipient_address="bcrt1qpqsafe0000000000000000000000000",
        expected_spend_sats=4_995_000,
        max_fee_sats=10_000,
        owned_change_addresses=(),
        current_time_ms=1_780_200_001_000,
    )
    assert pipe.evaluate(signed_tx, intent).execution_authorized
    # Missing PQ sig fails under require_pq_hybrid=True
    assert not pipe.evaluate(
        replace(signed_tx, pq_signature_hex=None), intent
    ).execution_authorized

    # 6. ML-KEM supporting transport channel
    cosigner = MLKEMSupportingChannel(MLKEMAlgorithm.ML_KEM_768)
    host = MLKEMSupportingChannel(MLKEMAlgorithm.ML_KEM_768)
    kem_ct, nonce, aead_ct = host.seal_for_recipient(
        cosigner.encapsulation_key_bytes, tx_msg, b"psbt-session-1"
    )
    opened = cosigner.open_sealed(kem_ct, nonce, aead_ct, b"psbt-session-1")
    assert opened == tx_msg


@pytest.mark.skipif(
    _find_pqc_openssl() is None, reason="OpenSSL >= 3.5 SLH-DSA unavailable"
)
def test_slh_dsa_fips205_sign_and_verify():
    slh_key = PQKeyPair(PQSignatureAlgorithm.SLH_DSA_SHA2_128S)
    msg = b"ailee-fips-205-slh-dsa-check"
    sig = slh_key.sign(msg)
    verifier = StandardsPQVerifier()
    assert verifier.verify(
        PQSignatureAlgorithm.SLH_DSA_SHA2_128S.value,
        msg,
        slh_key.public_key_bytes.hex(),
        sig.hex(),
    )
    assert not verifier.verify(
        PQSignatureAlgorithm.SLH_DSA_SHA2_128S.value,
        msg + b"x",
        slh_key.public_key_bytes.hex(),
        sig.hex(),
    )
