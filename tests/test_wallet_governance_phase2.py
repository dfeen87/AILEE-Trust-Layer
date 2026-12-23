# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Security invariant, entropy, and adversarial tests for Phase 2 wallet governance."""

import hashlib
import os
import random
from dataclasses import replace

import pytest

from ailee.domains.wallet_governance import (
    BoundedCandidateCoordinator,
    ContainmentReleaseToken,
    FeatureProvenance,
    GeometricWalletObserver,
    HmacTestFixtureVerifier,
    IndependentContainmentGuard,
    IntentRecord,
    NetworkMode,
    ScriptType,
    Secp256k1EcdsaVerifier,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    WalletDenialReason,
    WalletExecutionOutcome,
    WalletGovernancePipeline,
    WalletLedgerState,
    WalletPolicyConfig,
    analyze_secret_byte_filtering,
    generate_secp256k1_scalar_csprng,
)
from ailee.domains.wallet_governance.entropy import SECP256K1_ORDER


def _make_signed_tx(
    verifier: HmacTestFixtureVerifier,
    *,
    request_id: str = "req-001",
    nonce: int = 1,
    network: NetworkMode = NetworkMode.REGTEST,
    input_addr: str = "bcrt1qfreshinput00000000000000000000000",
    recipient_addr: str = "bcrt1qrecipient000000000000000000000000",
    change_addr: str = "bcrt1qchange000000000000000000000000000",
    input_sats: int = 5_000_000,
    spend_sats: int = 2_000_000,
    fee_sats: int = 2_000,
    tx_vbytes: int = 200,
    script_type: ScriptType = ScriptType.P2WPKH_UNEXPOSED,
    already_exposed: bool = False,
    policy_version: int = 2,
    created_at_ms: int = 1_780_000_000_000,
    pubkey_hex: str = "02" + "11" * 32,
) -> WalletCandidateTx:
    change_sats = input_sats - spend_sats - fee_sats
    outputs = [TxOutputSpec(recipient_addr, spend_sats, is_change=False)]
    if change_sats > 0:
        outputs.append(TxOutputSpec(change_addr, change_sats, is_change=True))
    draft = WalletCandidateTx(
        request_id=request_id,
        network=network,
        action_kind=WalletActionKind.SPEND,
        inputs=(
            TxInputSpec(
                txid="aa" * 32,
                vout=0,
                amount_sats=input_sats,
                script_type=script_type,
                pubkey_hex=pubkey_hex,
                address=input_addr,
                already_exposed_on_chain=already_exposed,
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
    request_id: str = "req-001",
    spend_sats: int = 2_000_000,
    max_fee_sats: int = 20_000,
    current_time_ms: int = 1_780_000_001_000,
    clean_env: bool = True,
    obtained_quorum: int = 1,
    required_quorum: int = 1,
) -> IntentRecord:
    return IntentRecord(
        request_id=request_id,
        expected_recipient_address="bcrt1qrecipient000000000000000000000000",
        expected_spend_sats=spend_sats,
        max_fee_sats=max_fee_sats,
        owned_change_addresses=(
            "bcrt1qchange000000000000000000000000000",
            "bcrt1qchangealt00000000000000000000000",
        ),
        required_quorum_approvals=required_quorum,
        obtained_quorum_approvals=obtained_quorum,
        environment_attested_clean=clean_env,
        current_time_ms=current_time_ms,
    )


def _pipeline(
    *, zonotope_scale: float = 0.85, sqrt2_radius_norm: float = 0.70
) -> tuple:
    verifier = HmacTestFixtureVerifier()
    policy = WalletPolicyConfig()
    ledger = WalletLedgerState()
    containment = IndependentContainmentGuard()
    observer = GeometricWalletObserver(
        zonotope_scale=zonotope_scale, sqrt2_radius_norm=sqrt2_radius_norm
    )
    pipe = WalletGovernancePipeline(policy, ledger, containment, verifier, observer)
    return pipe, verifier, ledger, containment


def test_nominal_regtest_transaction_authorized_and_ledger_updated():
    pipe, verifier, ledger, _ = _pipeline()
    tx = _make_signed_tx(verifier)
    dec = pipe.evaluate(tx, _intent())
    assert dec.execution_authorized
    assert dec.outcome is WalletExecutionOutcome.AUTHORIZED_SIMULATION
    assert dec.layer1_crypto_valid and dec.layer2_operational_valid
    assert dec.layer3_geometric_admissible and not dec.layer4_containment_active
    assert "req-001" in ledger.seen_request_ids
    assert ledger.last_nonce == 1
    assert dec.state_vector is not None
    assert all(
        p is not FeatureProvenance.UNTRUSTED_CANDIDATE
        for p in dec.state_vector.provenance
    )


def test_mainnet_addresses_and_invalid_crypto_unconditionally_rejected():
    for bad_addr in (
        "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4",
        "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa",
        "3J98t1WpEZ73CNmQviecrnyiWrnqRhWNLy",
    ):
        pipe, verifier, _, _ = _pipeline()
        tx = _make_signed_tx(verifier, recipient_addr=bad_addr)
        dec = pipe.evaluate(tx, _intent())
        assert not dec.execution_authorized
        assert dec.reason is WalletDenialReason.MAINNET_FORBIDDEN
        assert dec.layer4_containment_active

    # Bad signature triggers rejection & containment
    pipe, verifier, _, _ = _pipeline()
    bad_sig_tx = replace(_make_signed_tx(verifier), classical_signature_hex="deadbeef")
    dec2 = pipe.evaluate(bad_sig_tx, _intent())
    assert not dec2.execution_authorized
    assert dec2.reason is WalletDenialReason.INVALID_CLASSICAL_SIGNATURE
    assert dec2.layer4_containment_active


def test_real_secp256k1_ecdsa_verification_when_available():
    crypto_ec = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ec")
    hashes = pytest.importorskip("cryptography.hazmat.primitives.hashes")
    ser = pytest.importorskip("cryptography.hazmat.primitives.serialization")

    priv = crypto_ec.generate_private_key(crypto_ec.SECP256K1())
    pub_hex = (
        priv.public_key()
        .public_bytes(ser.Encoding.X962, ser.PublicFormat.CompressedPoint)
        .hex()
    )

    draft = _make_signed_tx(HmacTestFixtureVerifier(), pubkey_hex=pub_hex)
    sig_hex = priv.sign(
        draft.canonical_message_bytes(), crypto_ec.ECDSA(hashes.SHA256())
    ).hex()
    real_tx = replace(draft, classical_signature_hex=sig_hex)

    pipe = WalletGovernancePipeline(
        WalletPolicyConfig(),
        WalletLedgerState(),
        IndependentContainmentGuard(),
        Secp256k1EcdsaVerifier(),
    )
    dec = pipe.evaluate(real_tx, _intent())
    assert dec.execution_authorized
    tampered = replace(real_tx, fee_sats=real_tx.fee_sats + 1)
    assert not pipe.evaluate(tampered, _intent()).execution_authorized


def test_quantum_exposure_reuse_downgrade_replay_and_intent_blocks():
    # Exposed P2TR key-path / P2PK / reused address must be blocked
    for script_type, exposed, expected_reason in (
        (ScriptType.P2PK, False, WalletDenialReason.QUANTUM_EXPOSED_SCRIPT_FORBIDDEN),
        (
            ScriptType.P2TR_KEY_PATH,
            False,
            WalletDenialReason.QUANTUM_EXPOSED_SCRIPT_FORBIDDEN,
        ),
        (
            ScriptType.P2WPKH_UNEXPOSED,
            True,
            WalletDenialReason.UNSAFE_ADDRESS_REUSE,
        ),
    ):
        pipe, verifier, _, _ = _pipeline()
        tx = _make_signed_tx(verifier, script_type=script_type, already_exposed=exposed)
        dec = pipe.evaluate(tx, _intent())
        assert not dec.execution_authorized
        assert dec.reason is expected_reason

    # Address reuse across sequential transactions
    pipe, verifier, _, _ = _pipeline()
    tx1 = _make_signed_tx(verifier, request_id="req-1", nonce=1)
    assert pipe.evaluate(tx1, _intent(request_id="req-1")).execution_authorized
    tx2_reused = _make_signed_tx(verifier, request_id="req-2", nonce=2)
    dec2 = pipe.evaluate(tx2_reused, _intent(request_id="req-2"))
    assert (
        not dec2.execution_authorized
        and dec2.reason is WalletDenialReason.UNSAFE_ADDRESS_REUSE
    )

    # Downgrade attack triggers Layer 4 containment
    pipe3, verifier3, _, cont3 = _pipeline()
    downgrade_tx = _make_signed_tx(verifier3, policy_version=1)
    dec3 = pipe3.evaluate(downgrade_tx, _intent())
    assert (
        not dec3.execution_authorized
        and dec3.reason is WalletDenialReason.DOWNGRADE_ATTEMPT
    )
    assert cont3.active

    # Subsequent valid tx MUST still be blocked while containment is active
    clean_tx = _make_signed_tx(verifier3, request_id="req-clean", nonce=2)
    blocked = pipe3.evaluate(clean_tx, _intent(request_id="req-clean"))
    assert (
        not blocked.execution_authorized
        and blocked.outcome is WalletExecutionOutcome.CONTAINED
    )

    # Forged release token cannot clear containment
    assert not cont3.clear_with_authority(
        ContainmentReleaseToken("attacker", 1, "00" * 32)
    )
    assert cont3.active
    # Authorized independent release token clears containment
    token = cont3.issue_release_token("sec-ops", 99)
    assert cont3.clear_with_authority(token)
    assert pipe3.evaluate(
        clean_tx, _intent(request_id="req-clean")
    ).execution_authorized


def test_untrusted_metadata_cannot_spoof_state_and_deny_overrides_geometric():
    pipe, verifier, _, _ = _pipeline(zonotope_scale=2.0, sqrt2_radius_norm=2.0)
    # Recipient tampering with spoofed untrusted metadata claiming verified/safe
    tx_bad = replace(
        _make_signed_tx(
            verifier,
            recipient_addr="bcrt1qattacker0000000000000000000000000",
        ),
        untrusted_metadata=(
            ("claimed_quantum_safe", "true"),
            ("claimed_intent_verified", "true"),
        ),
    )
    dec = pipe.evaluate(tx_bad, _intent())
    assert not dec.execution_authorized
    assert dec.outcome is WalletExecutionOutcome.REJECTED_POLICY
    assert dec.reason is WalletDenialReason.INTENT_MISMATCH


def test_bounded_regeneration_never_bypasses_auth_and_only_retries_geometric():
    # Case 1: Tight geometric window rejects high-fee candidate 0, accepts moderate-fee candidate 1
    pipe, verifier, _, _ = _pipeline(zonotope_scale=0.18, sqrt2_radius_norm=0.25)
    coord = BoundedCandidateCoordinator(pipe)

    def gen_ok(attempt: int) -> WalletCandidateTx:
        fee = 29_000 if attempt == 0 else 2_000
        return _make_signed_tx(
            verifier, request_id="req-regen", nonce=1, fee_sats=fee, tx_vbytes=200
        )

    dec, attempts = coord.process_with_bounded_regen(
        gen_ok, _intent(request_id="req-regen", max_fee_sats=30_000)
    )
    assert dec.execution_authorized and attempts == 2

    # Case 2: Policy failure (unapproved recipient) stops immediately on attempt 1 (NO retry!)
    pipe2, verifier2, _, _ = _pipeline()
    coord2 = BoundedCandidateCoordinator(pipe2)

    def gen_auth_fail(attempt: int) -> WalletCandidateTx:
        addr = (
            "bcrt1qattacker0000000000000000000000000"
            if attempt == 0
            else "bcrt1qrecipient000000000000000000000000"
        )
        return _make_signed_tx(
            verifier2, request_id="req-auth", nonce=1, recipient_addr=addr
        )

    dec2, attempts2 = coord2.process_with_bounded_regen(
        gen_auth_fail, _intent(request_id="req-auth")
    )
    assert not dec2.execution_authorized and attempts2 == 1


def test_cryptographic_entropy_preservation_invariant():
    # 1. Generate unbiased secp256k1 scalars strictly in [1, n-1]
    scalars = [generate_secp256k1_scalar_csprng() for _ in range(32)]
    assert all(1 <= s < SECP256K1_ORDER for s in scalars)
    assert len(set(scalars)) == 32

    # 2. Compare zero-filtering compliant pipeline vs erroneous geometric key/nonce filtering
    rng = random.Random(2026)
    raw = [tuple(rng.randint(0, 255) for _ in range(5)) for _ in range(4096)]

    # Hypothetical flawed geometric key filter: accept only first byte < 128 (~50% bias!)
    def flawed_filter(v):
        return v[0] < 128

    compliant = analyze_secret_byte_filtering(
        raw, flawed_filter, secret_material_filtered=False
    )
    flawed = analyze_secret_byte_filtering(
        raw, flawed_filter, secret_material_filtered=True
    )

    assert compliant.acceptance_probability == 1.0
    assert compliant.conditional_entropy_loss_bits == 0.0
    assert compliant.accepted_min_entropy_bits == compliant.input_min_entropy_bits

    # Flawed secret filtering loses ~1 bit of entropy and doubles density in surviving bins
    assert flawed.acceptance_probability < 0.55
    assert flawed.conditional_entropy_loss_bits > 0.85
    assert flawed.max_bucket_bias_ratio > 1.8
