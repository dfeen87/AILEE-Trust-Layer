# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 5B tests: Trust Separation & Isolated Multi-Party Intent Governance."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Tuple

import pytest

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    GeometricWalletObserver,
    HmacTestFixtureVerifier,
    IndependentExecutionGovernor,
    IntentApprovalAlgorithm,
    IntentAuthority,
    IntentRecord,
    NetworkMode,
    PersistentWalletSimulator,
    Phase5DenialReason,
    QuorumIntentVerifier,
    RegisteredApprover,
    Secp256k1EcdsaVerifier,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    assemble_quorum_intent,
    create_phase5_policy,
    simulate_external_consensus_broadcast,
)

SIGNING_TEST_KEY = b"phase5b-signing-fixture-key-32b!"
SYMMETRIC_INTENT_KEY = b"phase5b-symmetric-intent-key-32b"
CONTAINMENT_KEY = b"phase5b-isolated-contain-key-32b"
WALLET_ID = "phase5b-trust-sep-wallet"


def _addr(tag: str) -> str:
    return f"bcrt1q{tag:<34}".replace(" ", "0")


def _sample_hmac_tx(
    verifier: HmacTestFixtureVerifier,
    *,
    request_id: str = "req-5b-1",
    nonce: int = 1,
    spend_sats: int = 1_500_000,
    fee_sats: int = 2_000,
    recipient_tag: str = "recip5b",
    change_tag: str = "chg5b",
    input_tag: str = "in5b",
    network: NetworkMode = NetworkMode.REGTEST,
    action_kind: WalletActionKind = WalletActionKind.SPEND,
    pubkey_hex: str | None = None,
) -> WalletCandidateTx:
    eff_pub = pubkey_hex or ("02" + input_tag.encode("ascii").hex().ljust(64, "b")[:64])
    input_sats = 5_000_000
    chg_sats = input_sats - spend_sats - fee_sats
    outputs = [TxOutputSpec(_addr(recipient_tag), spend_sats, is_change=False)]
    if chg_sats > 0:
        outputs.append(TxOutputSpec(_addr(change_tag), chg_sats, is_change=True))
    draft = WalletCandidateTx(
        request_id=request_id,
        network=network,
        action_kind=action_kind,
        inputs=(
            TxInputSpec(
                txid="ee" * 32,
                vout=0,
                amount_sats=input_sats,
                script_type="P2WPKH_UNEXPOSED",  # type: ignore[arg-type]
                pubkey_hex=eff_pub,
                address=_addr(input_tag),
                already_exposed_on_chain=False,
            ),
        ),
        outputs=tuple(outputs),
        fee_sats=fee_sats,
        tx_vbytes=200,
        nonce=nonce,
        created_at_ms=1_782_000_000_000,
        policy_version_claimed=2,
        classical_pubkey_hex=eff_pub,
        classical_signature_hex="00",
    )
    # Normalize enum script_type properly via ScriptType
    from ailee.domains.wallet_governance import ScriptType

    draft = replace(
        draft,
        inputs=(replace(draft.inputs[0], script_type=ScriptType.P2WPKH_UNEXPOSED),),
    )
    sig = verifier.sign(draft.canonical_message_bytes(), eff_pub)
    return replace(draft, classical_signature_hex=sig)


def _intent_rec(
    *,
    request_id: str = "req-5b-1",
    recipient_tag: str = "recip5b",
    change_tag: str = "chg5b",
    spend_sats: int = 1_500_000,
    max_fee_sats: int = 20_000,
    required_quorum: int = 1,
    obtained_quorum: int = 1,
) -> IntentRecord:
    return IntentRecord(
        request_id=request_id,
        expected_recipient_address=_addr(recipient_tag),
        expected_spend_sats=spend_sats,
        max_fee_sats=max_fee_sats,
        owned_change_addresses=(_addr(change_tag), _addr("chg5balt")),
        required_quorum_approvals=required_quorum,
        obtained_quorum_approvals=obtained_quorum,
        environment_attested_clean=True,
        current_time_ms=1_782_000_001_000,
    )


class _CrashingObserver(GeometricWalletObserver):
    def evaluate(self, state_vec) -> Tuple[bool, float, int]:  # type: ignore[override]
        raise RuntimeError("compromised observer crash")


class _CorruptedReturnObserver(GeometricWalletObserver):
    def evaluate(self, state_vec) -> Tuple[bool, float, int]:  # type: ignore[override]
        return ("NOT_A_BOOL", 0.0, 0)  # type: ignore[return-value]


class _AlwaysAllowObserver(GeometricWalletObserver):
    def evaluate(self, state_vec) -> Tuple[bool, float, int]:  # type: ignore[override]
        return (True, 0.0, 999_999)


class _CrashingTemporalMonitor:
    def observe(self, x):  # type: ignore[no-untyped-def]
        raise ValueError("compromised temporal monitor")


def test_advisory_telemetry_isolation_against_crashes_and_spoofing(tmp_path: Path):
    """Compromised/crashing telemetry cannot crash, veto, or grant execution."""
    verifier = HmacTestFixtureVerifier(SIGNING_TEST_KEY)
    auth = IntentAuthority(authority_secret=SYMMETRIC_INTENT_KEY)
    tx = _sample_hmac_tx(verifier)
    tok = auth.issue_intent(
        intent_id="i-crash-1", wallet_id=WALLET_ID, intent=_intent_rec()
    )

    for obs, tmon in (
        (_CrashingObserver(), _CrashingTemporalMonitor()),
        (_CorruptedReturnObserver(), None),
    ):
        sim = PersistentWalletSimulator.initialize(
            tmp_path / obs.__class__.__name__,
            wallet_id=WALLET_ID,
            classical_verifier=verifier,
            policy=create_phase5_policy(),
            geometric_observer=obs,
            authority_secret=CONTAINMENT_KEY,
        )
        gov = IndependentExecutionGovernor(
            sim, intent_authority=auth, temporal_monitor=tmon  # type: ignore[arg-type]
        )
        dec = gov.evaluate(tx, tok)
        assert dec.execution_authorized is True
        assert dec.advisory_telemetry.authorizing is False
        assert dec.advisory_telemetry.telemetry_fault_isolated is True
        assert dec.advisory_telemetry.geometric_admissible is None
        assert sim.ledger.last_nonce == 1

    # Always-allow compromised observer still cannot authorize missing intent
    sim_spoof = PersistentWalletSimulator.initialize(
        tmp_path / "spoof",
        wallet_id=WALLET_ID,
        classical_verifier=verifier,
        policy=create_phase5_policy(),
        geometric_observer=_AlwaysAllowObserver(),
        authority_secret=CONTAINMENT_KEY,
    )
    gov_spoof = IndependentExecutionGovernor(sim_spoof, intent_authority=auth)
    denied = gov_spoof.evaluate(tx, auth_intent=None)
    assert denied.execution_authorized is False
    assert denied.reason is Phase5DenialReason.MISSING_AUTHENTICATED_INTENT


def test_quorum_registry_validation_and_duplicate_key_guards():
    a1 = RegisteredApprover("app-1", IntentApprovalAlgorithm.ED25519, "11" * 32)
    a2 = RegisteredApprover("app-2", IntentApprovalAlgorithm.ED25519, "22" * 32)
    with pytest.raises(ValueError, match="Duplicate approver_id"):
        QuorumIntentVerifier(
            [
                a1,
                RegisteredApprover("app-1", IntentApprovalAlgorithm.ED25519, "33" * 32),
            ]
        )
    with pytest.raises(ValueError, match="Duplicate approver pubkey"):
        QuorumIntentVerifier(
            [
                a1,
                RegisteredApprover("app-2", IntentApprovalAlgorithm.ED25519, "11" * 32),
            ]
        )
    with pytest.raises(ValueError, match="min_quorum cannot exceed"):
        QuorumIntentVerifier([a1, a2], min_quorum=3)
    with pytest.raises(ValueError, match="32 raw bytes"):
        RegisteredApprover("bad", IntentApprovalAlgorithm.ED25519, "11" * 16)


def test_phase5b_2of3_ed25519_quorum_blocks_host_leak_and_single_compromised_approver(
    tmp_path: Path,
):
    """Compare symmetric host-secret leak vs asymmetric 2-of-3 Ed25519 trust separation."""
    pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    crypto_ec = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ec")
    hashes = pytest.importorskip("cryptography.hazmat.primitives.hashes")
    ser = pytest.importorskip("cryptography.hazmat.primitives.serialization")

    # Real compromised Bitcoin spending key
    btc_priv = crypto_ec.generate_private_key(crypto_ec.SECP256K1())
    btc_pub = (
        btc_priv.public_key()
        .public_bytes(ser.Encoding.X962, ser.PublicFormat.CompressedPoint)
        .hex()
    )

    def sign_btc(draft: WalletCandidateTx) -> WalletCandidateTx:
        sig = btc_priv.sign(
            draft.canonical_message_bytes(), crypto_ec.ECDSA(hashes.SHA256())
        ).hex()
        return replace(draft, classical_signature_hex=sig)

    hmac_helper = HmacTestFixtureVerifier(SIGNING_TEST_KEY)

    # 1. Symmetric baseline: if wallet host memory dumps IntentAuthority secret, attacker forges I!
    sim_sym = PersistentWalletSimulator.initialize(
        tmp_path / "sym",
        wallet_id=WALLET_ID,
        classical_verifier=Secp256k1EcdsaVerifier(),
        policy=create_phase5_policy(),
        authority_secret=CONTAINMENT_KEY,
    )
    sym_auth = IntentAuthority(authority_secret=SYMMETRIC_INTENT_KEY)
    gov_sym = IndependentExecutionGovernor(sim_sym, intent_authority=sym_auth)

    leaked_secret = gov_sym.intent_authority._secret  # Simulated host memory leak!
    forged_issuer = IntentAuthority(authority_secret=leaked_secret)
    evil_sym_tx = sign_btc(
        _sample_hmac_tx(
            hmac_helper,
            request_id="req-sym-leak",
            recipient_tag="attacker5b",
            pubkey_hex=btc_pub,
        )
    )
    evil_sym_tok = forged_issuer.issue_intent(
        intent_id="i-sym-leak",
        wallet_id=WALLET_ID,
        intent=_intent_rec(request_id="req-sym-leak", recipient_tag="attacker5b"),
    )
    # Symmetric host-secret leakage breaks I(x, t)
    assert gov_sym.evaluate(evil_sym_tx, evil_sym_tok).execution_authorized is True

    # 2. Asymmetric Phase 5B 2-of-3 Ed25519 quorum: host/governor holds ONLY public keys!
    app1 = AsymmetricIntentApprover.generate(
        "app-1", algorithm=IntentApprovalAlgorithm.ED25519
    )
    app2 = AsymmetricIntentApprover.generate(
        "app-2", algorithm=IntentApprovalAlgorithm.ED25519
    )
    app3 = AsymmetricIntentApprover.generate(
        "app-3", algorithm=IntentApprovalAlgorithm.ED25519
    )
    verifier_q = QuorumIntentVerifier(
        [app1.public_descriptor(), app2.public_descriptor(), app3.public_descriptor()],
        min_quorum=2,
    )
    assert not hasattr(verifier_q, "_secret")
    assert not hasattr(verifier_q, "_priv")

    sim_asym = PersistentWalletSimulator.initialize(
        tmp_path / "asym",
        wallet_id=WALLET_ID,
        classical_verifier=Secp256k1EcdsaVerifier(),
        policy=create_phase5_policy(),
        authority_secret=CONTAINMENT_KEY,
    )
    gov_asym = IndependentExecutionGovernor(sim_asym, intent_authority=verifier_q)

    # 2a. Compromised 1-of-3 approver (claiming obtained_quorum=3!) cannot satisfy 2-of-3
    evil_q_tx = sign_btc(
        _sample_hmac_tx(
            hmac_helper,
            request_id="req-q1",
            nonce=1,
            recipient_tag="attacker5b",
            pubkey_hex=btc_pub,
        )
    )
    single_sig_tok = assemble_quorum_intent(
        intent_id="i-q1",
        wallet_id=WALLET_ID,
        intent=_intent_rec(
            request_id="req-q1",
            recipient_tag="attacker5b",
            required_quorum=2,
            obtained_quorum=3,
        ),
        approvers=[app1],
    )
    dec_1 = gov_asym.evaluate(evil_q_tx, single_sig_tok)
    assert not dec_1.execution_authorized
    assert dec_1.reason is Phase5DenialReason.INTENT_QUORUM_INSUFFICIENT

    # 2b. Duplicate signature from same compromised approver app-1 counted ONCE
    dup_sig_tok = replace(
        single_sig_tok,
        signatures=(single_sig_tok.signatures[0], single_sig_tok.signatures[0]),
    )
    dec_dup = gov_asym.evaluate(evil_q_tx, dup_sig_tok)
    assert not dec_dup.execution_authorized
    assert dec_dup.reason is Phase5DenialReason.INTENT_QUORUM_INSUFFICIENT

    # 2c. Legitimate 2-of-3 quorum executes cleanly and blocks cross-restart replay
    legit_tx = sign_btc(
        _sample_hmac_tx(hmac_helper, request_id="req-q-ok", nonce=1, pubkey_hex=btc_pub)
    )
    legit_tok = assemble_quorum_intent(
        intent_id="i-q-ok",
        wallet_id=WALLET_ID,
        intent=_intent_rec(request_id="req-q-ok", required_quorum=2, obtained_quorum=2),
        approvers=[app1, app3],
    )
    dec_ok = gov_asym.evaluate(legit_tx, legit_tok)
    assert dec_ok.execution_authorized is True
    assert dec_ok.invariants.execution_permitted is True
    assert sim_asym.ledger.last_nonce == 1

    sim_asym_re = PersistentWalletSimulator.open(
        tmp_path / "asym",
        wallet_id=WALLET_ID,
        classical_verifier=Secp256k1EcdsaVerifier(),
        policy=create_phase5_policy(),
        authority_secret=CONTAINMENT_KEY,
    )
    gov_asym_re = IndependentExecutionGovernor(sim_asym_re, intent_authority=verifier_q)
    btc_priv2 = crypto_ec.generate_private_key(crypto_ec.SECP256K1())
    btc_pub2 = (
        btc_priv2.public_key()
        .public_bytes(ser.Encoding.X962, ser.PublicFormat.CompressedPoint)
        .hex()
    )

    def sign_btc2(draft: WalletCandidateTx) -> WalletCandidateTx:
        sig = btc_priv2.sign(
            draft.canonical_message_bytes(), crypto_ec.ECDSA(hashes.SHA256())
        ).hex()
        return replace(draft, classical_signature_hex=sig)

    rep = gov_asym_re.evaluate(
        sign_btc2(
            _sample_hmac_tx(
                hmac_helper,
                request_id="req-q-ok",
                nonce=2,
                input_tag="in5b2",
                change_tag="chg5balt",
                pubkey_hex=btc_pub2,
            )
        ),
        legit_tok,
    )
    assert rep.execution_authorized is False
    assert rep.reason is Phase5DenialReason.TX_REPLAY_OR_STALE

    # 2d. Rogue/forged signature using unknown Ed25519 key triggers durable containment
    rogue_app = AsymmetricIntentApprover.generate(
        "app-2", algorithm=IntentApprovalAlgorithm.ED25519
    )
    forged_tok = assemble_quorum_intent(
        intent_id="i-q-forged",
        wallet_id=WALLET_ID,
        intent=_intent_rec(
            request_id="req-q-forged",
            recipient_tag="attacker5b",
            change_tag="chg5balt",
            required_quorum=2,
        ),
        approvers=[app1, rogue_app],
    )
    dec_rogue = gov_asym_re.evaluate(
        sign_btc2(
            _sample_hmac_tx(
                hmac_helper,
                request_id="req-q-forged",
                nonce=2,
                input_tag="in5b2",
                recipient_tag="attacker5b",
                change_tag="chg5balt",
                pubkey_hex=btc_pub2,
            )
        ),
        forged_tok,
    )
    assert not dec_rogue.execution_authorized
    assert dec_rogue.reason is Phase5DenialReason.INVALID_INTENT_AUTH
    assert dec_rogue.invariants.k_containment_active is True


def test_bitcoin_key_reuse_as_intent_approver_is_rejected_and_contained(tmp_path: Path):
    """Using the same secp256k1 keypair for Bitcoin signing AND intent approval latches K."""
    crypto_ec = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ec")
    hashes = pytest.importorskip("cryptography.hazmat.primitives.hashes")
    ser = pytest.importorskip("cryptography.hazmat.primitives.serialization")

    shared_priv = crypto_ec.generate_private_key(crypto_ec.SECP256K1())
    shared_pub = (
        shared_priv.public_key()
        .public_bytes(ser.Encoding.X962, ser.PublicFormat.CompressedPoint)
        .hex()
    )
    reused_approver = AsymmetricIntentApprover(
        approver_id="reused-btc-app",
        algorithm=IntentApprovalAlgorithm.SECP256K1_ECDSA,
        private_key_obj=shared_priv,
        pubkey_hex=shared_pub,
    )
    verifier_q = QuorumIntentVerifier(
        [reused_approver.public_descriptor()], min_quorum=1
    )
    sim = PersistentWalletSimulator.initialize(
        tmp_path / "reuse_key",
        wallet_id=WALLET_ID,
        classical_verifier=Secp256k1EcdsaVerifier(),
        policy=create_phase5_policy(),
        authority_secret=CONTAINMENT_KEY,
    )
    gov = IndependentExecutionGovernor(sim, intent_authority=verifier_q)

    draft = _sample_hmac_tx(
        HmacTestFixtureVerifier(SIGNING_TEST_KEY),
        request_id="req-col",
        nonce=1,
        pubkey_hex=shared_pub,
    )
    sig_hex = shared_priv.sign(
        draft.canonical_message_bytes(), crypto_ec.ECDSA(hashes.SHA256())
    ).hex()
    tx = replace(draft, classical_signature_hex=sig_hex)
    tok = assemble_quorum_intent(
        intent_id="i-col",
        wallet_id=WALLET_ID,
        intent=_intent_rec(request_id="req-col"),
        approvers=[reused_approver],
    )
    dec = gov.evaluate(tx, tok)
    assert not dec.execution_authorized
    assert dec.reason is Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT
    assert dec.invariants.k_containment_active is True
    assert sim.containment.active


def test_honest_failure_boundaries_threshold_collusion_and_external_broadcast(
    tmp_path: Path,
):
    """Explicitly confirm threshold collusion (constrained by P) & external consensus bypass."""
    pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    crypto_ec = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ec")
    hashes = pytest.importorskip("cryptography.hazmat.primitives.hashes")
    ser = pytest.importorskip("cryptography.hazmat.primitives.serialization")

    btc_priv = crypto_ec.generate_private_key(crypto_ec.SECP256K1())
    btc_pub = (
        btc_priv.public_key()
        .public_bytes(ser.Encoding.X962, ser.PublicFormat.CompressedPoint)
        .hex()
    )
    app1 = AsymmetricIntentApprover.generate("app-1")
    app2 = AsymmetricIntentApprover.generate("app-2")
    app3 = AsymmetricIntentApprover.generate("app-3")
    verifier_q = QuorumIntentVerifier(
        [app1.public_descriptor(), app2.public_descriptor(), app3.public_descriptor()],
        min_quorum=2,
    )
    sim = PersistentWalletSimulator.initialize(
        tmp_path / "collude",
        wallet_id=WALLET_ID,
        classical_verifier=Secp256k1EcdsaVerifier(),
        policy=create_phase5_policy(max_spend_sats=1_000_000),
        authority_secret=CONTAINMENT_KEY,
    )
    gov = IndependentExecutionGovernor(sim, intent_authority=verifier_q)

    # Boundary 1: Even if 2-of-3 approvers collude, policy P still caps max_spend_sats locally!
    over_cap_draft = _sample_hmac_tx(
        HmacTestFixtureVerifier(SIGNING_TEST_KEY),
        request_id="req-col-cap",
        nonce=1,
        spend_sats=2_500_000,
        recipient_tag="attacker5b",
        pubkey_hex=btc_pub,
    )
    over_cap_tx = replace(
        over_cap_draft,
        classical_signature_hex=btc_priv.sign(
            over_cap_draft.canonical_message_bytes(), crypto_ec.ECDSA(hashes.SHA256())
        ).hex(),
    )
    colluded_tok = assemble_quorum_intent(
        intent_id="i-col-cap",
        wallet_id=WALLET_ID,
        intent=_intent_rec(
            request_id="req-col-cap",
            spend_sats=2_500_000,
            recipient_tag="attacker5b",
            required_quorum=2,
        ),
        approvers=[app1, app2],
    )
    dec_cap = gov.evaluate(over_cap_tx, colluded_tok)
    assert dec_cap.execution_authorized is False
    assert dec_cap.reason is Phase5DenialReason.PERMISSION_LIMIT_EXCEEDED
    assert dec_cap.invariants.i_intent_authenticated is True
    assert dec_cap.invariants.p_permissions_valid is False

    # Boundary 2: Same over-cap/exfil transaction broadcast outside wallet succeeds on consensus!
    ext = simulate_external_consensus_broadcast(over_cap_tx, Secp256k1EcdsaVerifier())
    assert ext.consensus_crypto_valid is True
    assert ext.wallet_governance_bypassed is True
    assert ext.broadcast_accepted_in_simulation is True
