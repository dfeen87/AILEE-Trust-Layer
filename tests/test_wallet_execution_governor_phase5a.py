# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 5A tests: Independent Wallet Execution Governance.

Proves that valid signing credentials (HmacTestFixtureVerifier, real
secp256k1 ECDSA, and hybrid ML-DSA-65 where available) cannot independently
authorize simulated local execution without satisfying:

    E(x, t) = C(x, t) & I(x, t) & P(x, t) & F(x, t) & (~K(x, t))

Also demonstrates the explicit boundary limitation: the exact same compromised
signed transaction blocked by IndependentExecutionGovernor still verifies as
consensus-valid in simulated direct external broadcast outside the wallet.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import replace
from pathlib import Path
from typing import Optional

import pytest

from ailee.domains.wallet_governance import (
    ClippedTemporalShadowBaseline,
    ClippedTemporalShadowConfig,
    ClippedTemporalShadowMonitor,
    GeometricWalletObserver,
    HmacTestFixtureVerifier,
    IndependentExecutionGovernor,
    IntentAuthority,
    IntentRecord,
    MigrationState,
    MigrationTransitionEvidence,
    NetworkMode,
    PQKeyPair,
    PQSignatureAlgorithm,
    PersistentWalletSimulator,
    Phase5DenialReason,
    RecoveryRequest,
    ScriptType,
    Secp256k1EcdsaVerifier,
    StandardsPQVerifier,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    WalletDenialReason,
    WalletPolicyConfig,
    create_phase5_policy,
    evaluate_execution_invariant,
    simulate_external_consensus_broadcast,
)

SIGNING_TEST_KEY = b"phase5a-signing-fixture-key-32b!"
INTENT_AUTH_KEY = b"phase5a-isolated-intent-auth-32b"
CONTAINMENT_KEY = b"phase5a-isolated-containment-32b"
WALLET_ID = "phase5a-regtest-wallet"


def _addr(tag: str) -> str:
    return f"bcrt1q{tag:<34}".replace(" ", "0")


def _make_signed_tx(
    verifier: HmacTestFixtureVerifier,
    *,
    request_id: str = "req-001",
    nonce: int = 1,
    input_tag: str = "in01",
    recipient_tag: str = "recip01",
    change_tag: str = "chg01",
    input_sats: int = 5_000_000,
    spend_sats: int = 2_000_000,
    fee_sats: int = 2_000,
    tx_vbytes: int = 200,
    script_type: ScriptType = ScriptType.P2WPKH_UNEXPOSED,
    already_exposed: bool = False,
    policy_version: int = 2,
    network: NetworkMode = NetworkMode.REGTEST,
    action_kind: WalletActionKind = WalletActionKind.SPEND,
    created_at_ms: int = 1_781_000_000_000,
    pubkey_hex: Optional[str] = None,
) -> WalletCandidateTx:
    eff_pub = pubkey_hex or ("02" + input_tag.encode("ascii").hex().ljust(64, "a")[:64])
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
                txid="dd" * 32,
                vout=0,
                amount_sats=input_sats,
                script_type=script_type,
                pubkey_hex=eff_pub,
                address=_addr(input_tag),
                already_exposed_on_chain=already_exposed,
            ),
        ),
        outputs=tuple(outputs),
        fee_sats=fee_sats,
        tx_vbytes=tx_vbytes,
        nonce=nonce,
        created_at_ms=created_at_ms,
        policy_version_claimed=policy_version,
        classical_pubkey_hex=eff_pub,
        classical_signature_hex="00",
    )
    sig = verifier.sign(draft.canonical_message_bytes(), eff_pub)
    return replace(draft, classical_signature_hex=sig)


def _intent_record(
    *,
    request_id: str = "req-001",
    recipient_tag: str = "recip01",
    change_tag: str = "chg01",
    spend_sats: int = 2_000_000,
    max_fee_sats: int = 20_000,
    required_quorum: int = 1,
    obtained_quorum: int = 1,
    clean_env: bool = True,
    current_time_ms: int = 1_781_000_001_000,
) -> IntentRecord:
    return IntentRecord(
        request_id=request_id,
        expected_recipient_address=_addr(recipient_tag),
        expected_spend_sats=spend_sats,
        max_fee_sats=max_fee_sats,
        owned_change_addresses=(_addr(change_tag), _addr("chgalt")),
        required_quorum_approvals=required_quorum,
        obtained_quorum_approvals=obtained_quorum,
        environment_attested_clean=clean_env,
        current_time_ms=current_time_ms,
    )


def _setup_governor(
    tmp_path: Path,
    *,
    verifier=None,
    pq_verifier=None,
    policy: Optional[WalletPolicyConfig] = None,
    observer: Optional[GeometricWalletObserver] = None,
    temporal_monitor: Optional[ClippedTemporalShadowMonitor] = None,
):
    eff_verifier = verifier or HmacTestFixtureVerifier(SIGNING_TEST_KEY)
    eff_policy = policy or create_phase5_policy()
    sim = PersistentWalletSimulator.initialize(
        tmp_path,
        wallet_id=WALLET_ID,
        classical_verifier=eff_verifier,
        pq_verifier=pq_verifier,
        policy=eff_policy,
        geometric_observer=observer or GeometricWalletObserver(),
        authority_secret=CONTAINMENT_KEY,
    )
    auth = IntentAuthority(authority_secret=INTENT_AUTH_KEY)
    gov = IndependentExecutionGovernor(
        sim, intent_authority=auth, temporal_monitor=temporal_monitor
    )
    return gov, sim, auth, eff_verifier


def test_exhaustive_32_truth_table_phase5_execution_invariant():
    """Verify all 2^5 Boolean combinations of E = C & I & P & F & (~K)."""
    for bits in itertools.product((False, True), repeat=5):
        c_ok, i_ok, p_ok, f_ok, k_active = bits
        inv = evaluate_execution_invariant(
            c_crypto_valid=c_ok,
            i_intent_authenticated=i_ok,
            p_permissions_valid=p_ok,
            f_freshness_continuity_valid=f_ok,
            k_containment_active=k_active,
        )
        expected = c_ok and i_ok and p_ok and f_ok and (not k_active)
        assert inv.execution_permitted is expected
        if k_active or not (c_ok and i_ok and p_ok and f_ok):
            assert inv.execution_permitted is False

    with pytest.raises(TypeError):
        evaluate_execution_invariant(
            c_crypto_valid=1,  # type: ignore[arg-type]
            i_intent_authenticated=True,
            p_permissions_valid=True,
            f_freshness_continuity_valid=True,
            k_containment_active=False,
        )


def test_disjoint_trust_domain_and_advisory_policy_guards(tmp_path: Path):
    verifier = HmacTestFixtureVerifier(SIGNING_TEST_KEY)

    # Geometric veto MUST be disabled for Phase 5 execution governor
    sim_bad_geo = PersistentWalletSimulator.initialize(
        tmp_path / "bad_geo",
        wallet_id=WALLET_ID,
        classical_verifier=verifier,
        policy=WalletPolicyConfig(allow_geometric_veto=True),
        authority_secret=CONTAINMENT_KEY,
    )
    auth = IntentAuthority(authority_secret=INTENT_AUTH_KEY)
    with pytest.raises(ValueError, match="allow_geometric_veto=False"):
        IndependentExecutionGovernor(sim_bad_geo, intent_authority=auth)

    # IntentAuthority cannot reuse containment secret
    sim_ok = PersistentWalletSimulator.initialize(
        tmp_path / "ok",
        wallet_id=WALLET_ID,
        classical_verifier=verifier,
        policy=create_phase5_policy(),
        authority_secret=CONTAINMENT_KEY,
    )
    with pytest.raises(ValueError, match="disjoint from containment"):
        IndependentExecutionGovernor(
            sim_ok,
            intent_authority=IntentAuthority(authority_secret=CONTAINMENT_KEY),
        )

    # IntentAuthority cannot reuse HMAC test signing key
    with pytest.raises(ValueError, match="disjoint from signing"):
        IndependentExecutionGovernor(
            sim_ok,
            intent_authority=IntentAuthority(authority_secret=SIGNING_TEST_KEY),
        )

    # IntentAuthority rejects mainnet recipient in intent creation
    with pytest.raises(ValueError, match="strict IntentRecord"):
        auth.issue_intent(
            intent_id="i-mainnet",
            wallet_id=WALLET_ID,
            intent=IntentRecord(
                request_id="req-m",
                expected_recipient_address="bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4",
                expected_spend_sats=100_000,
                max_fee_sats=2_000,
                owned_change_addresses=(_addr("chg01"),),
                current_time_ms=1_000,
            ),
        )


def test_compromised_real_secp256k1_key_cannot_authorize_execution(tmp_path: Path):
    """Real secp256k1 ECDSA private key compromise still fails E without valid I."""
    crypto_ec = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ec")
    hashes = pytest.importorskip("cryptography.hazmat.primitives.hashes")
    ser = pytest.importorskip("cryptography.hazmat.primitives.serialization")

    compromised_priv = crypto_ec.generate_private_key(crypto_ec.SECP256K1())
    pub_hex = (
        compromised_priv.public_key()
        .public_bytes(ser.Encoding.X962, ser.PublicFormat.CompressedPoint)
        .hex()
    )

    def sign_secp(draft: WalletCandidateTx) -> WalletCandidateTx:
        sig_hex = compromised_priv.sign(
            draft.canonical_message_bytes(), crypto_ec.ECDSA(hashes.SHA256())
        ).hex()
        return replace(draft, classical_signature_hex=sig_hex)

    # 1. Missing intent (auth_intent=None) -> C=True, I=False, E=False
    gov, sim, auth, _ = _setup_governor(
        tmp_path / "secp_missing", verifier=Secp256k1EcdsaVerifier()
    )
    hmac_helper = HmacTestFixtureVerifier(SIGNING_TEST_KEY)
    evil_tx = sign_secp(
        _make_signed_tx(
            hmac_helper,
            request_id="req-stolen-1",
            nonce=1,
            recipient_tag="attacker99",
            pubkey_hex=pub_hex,
        )
    )
    dec_missing = gov.evaluate(evil_tx, auth_intent=None)
    assert not dec_missing.execution_authorized
    assert dec_missing.reason is Phase5DenialReason.MISSING_AUTHENTICATED_INTENT
    assert dec_missing.invariants.c_crypto_valid is True
    assert dec_missing.invariants.i_intent_authenticated is False
    assert dec_missing.invariants.execution_permitted is False
    assert sim.ledger.last_nonce == 0
    assert sim.ledger.rolling_spent_sats == 0

    # 2. Forged AuthenticatedIntent (e.g., local process spoofing MAC or signing with stolen key)
    gov2, sim2, auth2, _ = _setup_governor(
        tmp_path / "secp_forged", verifier=Secp256k1EcdsaVerifier()
    )
    evil_record = _intent_record(request_id="req-stolen-2", recipient_tag="attacker99")
    forged_auth_obj = auth2.issue_intent(
        intent_id="i-forged", wallet_id=WALLET_ID, intent=evil_record
    )
    forged_auth = replace(forged_auth_obj, mac_hex="ab" * 32)
    evil_tx2 = sign_secp(
        _make_signed_tx(
            hmac_helper,
            request_id="req-stolen-2",
            nonce=1,
            recipient_tag="attacker99",
            pubkey_hex=pub_hex,
        )
    )
    dec_forged = gov2.evaluate(evil_tx2, forged_auth)
    assert not dec_forged.execution_authorized
    assert dec_forged.reason is Phase5DenialReason.INVALID_INTENT_AUTH
    assert dec_forged.invariants.c_crypto_valid is True
    assert dec_forged.invariants.i_intent_authenticated is False
    assert dec_forged.invariants.k_containment_active is True
    assert sim2.containment.active

    # Persisted containment survives restart on a fresh simulator + governor
    sim2_reopened = PersistentWalletSimulator.open(
        tmp_path / "secp_forged",
        wallet_id=WALLET_ID,
        classical_verifier=Secp256k1EcdsaVerifier(),
        policy=create_phase5_policy(),
        authority_secret=CONTAINMENT_KEY,
    )
    gov2_reopened = IndependentExecutionGovernor(sim2_reopened, intent_authority=auth2)
    legit_rec = _intent_record(request_id="req-legit-after")
    legit_auth = auth2.issue_intent(
        intent_id="i-legit-after", wallet_id=WALLET_ID, intent=legit_rec
    )
    legit_tx = sign_secp(
        _make_signed_tx(
            hmac_helper,
            request_id="req-legit-after",
            nonce=1,
            input_tag="in02",
            change_tag="chg02",
            pubkey_hex=pub_hex,
        )
    )
    blocked_after = gov2_reopened.evaluate(legit_tx, legit_auth)
    assert not blocked_after.execution_authorized
    assert blocked_after.reason is Phase5DenialReason.CONTAINMENT_ACTIVE
    assert blocked_after.invariants.k_containment_active is True

    # 3. Genuine AuthenticatedIntent paired with tampered recipient / amount / fee / change / wallet / quorum
    gov3, sim3, auth3, _ = _setup_governor(
        tmp_path / "secp_tamper", verifier=Secp256k1EcdsaVerifier()
    )
    good_rec = _intent_record(request_id="req-g3")
    good_auth = auth3.issue_intent(
        intent_id="i-g3", wallet_id=WALLET_ID, intent=good_rec
    )
    tampered_recipient_tx = sign_secp(
        _make_signed_tx(
            hmac_helper,
            request_id="req-g3",
            nonce=1,
            recipient_tag="attacker99",
            pubkey_hex=pub_hex,
        )
    )
    dec_t1 = gov3.evaluate(tampered_recipient_tx, good_auth)
    assert not dec_t1.execution_authorized
    assert dec_t1.reason is Phase5DenialReason.INTENT_TX_MISMATCH
    assert dec_t1.invariants.c_crypto_valid is True
    assert dec_t1.invariants.i_intent_authenticated is False

    wrong_wallet_auth = auth3.issue_intent(
        intent_id="i-wrong-w", wallet_id="other-wallet", intent=good_rec
    )
    good_tx = sign_secp(
        _make_signed_tx(hmac_helper, request_id="req-g3", nonce=1, pubkey_hex=pub_hex)
    )
    dec_t2 = gov3.evaluate(good_tx, wrong_wallet_auth)
    assert not dec_t2.execution_authorized
    assert dec_t2.reason is Phase5DenialReason.INTENT_WALLET_OR_CONTEXT_MISMATCH

    low_quorum_auth = auth3.issue_intent(
        intent_id="i-low-q",
        wallet_id=WALLET_ID,
        intent=_intent_record(
            request_id="req-g3", required_quorum=2, obtained_quorum=1
        ),
    )
    dec_t3 = gov3.evaluate(good_tx, low_quorum_auth)
    assert not dec_t3.execution_authorized
    assert dec_t3.reason is Phase5DenialReason.INTENT_QUORUM_INSUFFICIENT
    # 3 rejections in gov3 also latched durable containment
    assert sim3.containment.active


def test_compromised_hybrid_secp256k1_plus_mldsa65_cannot_authorize(tmp_path: Path):
    """Even compromising BOTH secp256k1 and ML-DSA-65 keys still fails E without I."""
    crypto_ec = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ec")
    pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mldsa")
    hashes = pytest.importorskip("cryptography.hazmat.primitives.hashes")
    ser = pytest.importorskip("cryptography.hazmat.primitives.serialization")

    c_priv = crypto_ec.generate_private_key(crypto_ec.SECP256K1())
    c_pub = (
        c_priv.public_key()
        .public_bytes(ser.Encoding.X962, ser.PublicFormat.CompressedPoint)
        .hex()
    )
    pq_pair = PQKeyPair(PQSignatureAlgorithm.ML_DSA_65)

    gov, sim, auth, _ = _setup_governor(
        tmp_path,
        verifier=Secp256k1EcdsaVerifier(),
        pq_verifier=StandardsPQVerifier(),
        policy=create_phase5_policy(
            require_pq_hybrid=True,
            enrolled_pq_pubkeys=(pq_pair.public_key_bytes.hex(),),
            enrolled_classical_pubkeys=(c_pub,),
            require_hybrid_binding=False,
        ),
    )

    draft = _make_signed_tx(
        HmacTestFixtureVerifier(SIGNING_TEST_KEY),
        request_id="req-hybrid-stolen",
        nonce=1,
        recipient_tag="attacker99",
        pubkey_hex=c_pub,
    )
    msg = draft.canonical_message_bytes()
    c_sig = c_priv.sign(msg, crypto_ec.ECDSA(hashes.SHA256())).hex()
    pq_sig = pq_pair.sign(msg).hex()
    hybrid_evil_tx = replace(
        draft,
        classical_signature_hex=c_sig,
        pq_algorithm=pq_pair.algorithm.value,
        pq_pubkey_hex=pq_pair.public_key_bytes.hex(),
        pq_signature_hex=pq_sig,
    )

    # Attacker passes BOTH classical + ML-DSA-65 verification (C=True), yet I=False blocks execution
    dec = gov.evaluate(hybrid_evil_tx, auth_intent=None)
    assert not dec.execution_authorized
    assert dec.reason is Phase5DenialReason.MISSING_AUTHENTICATED_INTENT
    assert dec.invariants.c_crypto_valid is True
    assert dec.invariants.i_intent_authenticated is False
    assert sim.ledger.last_nonce == 0


def test_permissions_freshness_replay_across_restarts_and_recovery(tmp_path: Path):
    """Valid C + I still fail on P/F violations, lock on 3 denials, and survive restart."""
    gov, sim, auth, verifier = _setup_governor(tmp_path / "perm_fresh")

    # 1. Legitimate tx1 succeeds and commits state_seq=2
    t0 = 1_781_000_000_000
    tx1 = _make_signed_tx(
        verifier,
        request_id="req-1",
        nonce=1,
        input_tag="in1",
        change_tag="chg1",
        created_at_ms=t0,
    )
    auth1 = auth.issue_intent(
        intent_id="intent-1",
        wallet_id=WALLET_ID,
        intent=_intent_record(
            request_id="req-1", change_tag="chg1", current_time_ms=t0 + 1_000
        ),
        issued_at_ms=t0,
        expires_at_ms=t0 + 30_000,
    )
    ok1 = gov.evaluate(tx1, auth1, current_time_ms=t0 + 1_000)
    assert ok1.execution_authorized
    assert ok1.invariants.execution_permitted is True
    assert sim.ledger.last_nonce == 1

    # 2. In-session intent replay with fresh nonce blocked (F=False -> INTENT_REPLAYED)
    tx1_reused_nonce = _make_signed_tx(
        verifier,
        request_id="req-1",
        nonce=2,
        input_tag="in2",
        change_tag="chgalt",
        created_at_ms=t0 + 1_500,
    )
    rep_in_mem = gov.evaluate(tx1_reused_nonce, auth1, current_time_ms=t0 + 2_000)
    assert not rep_in_mem.execution_authorized
    assert rep_in_mem.reason is Phase5DenialReason.INTENT_REPLAYED
    assert rep_in_mem.invariants.f_freshness_continuity_valid is False

    # 3. Cross-restart replay using fresh PersistentWalletSimulator.open + fresh governor
    sim_re = PersistentWalletSimulator.open(
        tmp_path / "perm_fresh",
        wallet_id=WALLET_ID,
        classical_verifier=verifier,
        policy=create_phase5_policy(),
        authority_secret=CONTAINMENT_KEY,
    )
    gov_re = IndependentExecutionGovernor(sim_re, intent_authority=auth)
    rep_disk = gov_re.evaluate(tx1_reused_nonce, auth1, current_time_ms=t0 + 2_000)
    assert not rep_disk.execution_authorized
    assert rep_disk.reason is Phase5DenialReason.TX_REPLAY_OR_STALE
    assert rep_disk.invariants.f_freshness_continuity_valid is False

    # 4. Expired intent -> F=False (INTENT_EXPIRED)
    auth_exp = auth.issue_intent(
        intent_id="intent-exp",
        wallet_id=WALLET_ID,
        intent=_intent_record(
            request_id="req-exp", change_tag="chg3", current_time_ms=t0 + 1_000
        ),
        issued_at_ms=t0,
        expires_at_ms=t0 + 5_000,
    )
    tx_exp = _make_signed_tx(
        verifier,
        request_id="req-exp",
        nonce=2,
        input_tag="in3",
        change_tag="chg3",
        created_at_ms=t0 + 10_000,
    )
    dec_exp = gov_re.evaluate(tx_exp, auth_exp, current_time_ms=t0 + 11_000)
    assert not dec_exp.execution_authorized
    assert dec_exp.reason is Phase5DenialReason.INTENT_EXPIRED
    assert dec_exp.invariants.i_intent_authenticated is True
    assert dec_exp.invariants.f_freshness_continuity_valid is False

    # 5. Operational permission limits: spend > max_spend_sats (P=False)
    gov_lim, _, auth_lim, ver_lim = _setup_governor(
        tmp_path / "perm_limits",
        policy=create_phase5_policy(max_spend_sats=1_000_000),
    )
    tx_big = _make_signed_tx(
        ver_lim, request_id="req-big", nonce=1, spend_sats=2_000_000
    )
    auth_big = auth_lim.issue_intent(
        intent_id="i-big",
        wallet_id=WALLET_ID,
        intent=_intent_record(request_id="req-big", spend_sats=2_000_000),
    )
    dec_big = gov_lim.evaluate(tx_big, auth_big)
    assert not dec_big.execution_authorized
    assert dec_big.reason is Phase5DenialReason.PERMISSION_LIMIT_EXCEEDED
    assert dec_big.invariants.c_crypto_valid is True
    assert dec_big.invariants.i_intent_authenticated is True
    assert dec_big.invariants.p_permissions_valid is False

    # 6. Environment compromised -> P=False and immediate durable containment K=True
    auth_env = auth_lim.issue_intent(
        intent_id="i-env",
        wallet_id=WALLET_ID,
        intent=_intent_record(
            request_id="req-env", spend_sats=500_000, clean_env=False
        ),
    )
    dec_env = gov_lim.evaluate(
        _make_signed_tx(
            ver_lim,
            request_id="req-env",
            nonce=2,
            input_tag="in2",
            change_tag="chg01",
            spend_sats=500_000,
        ),
        auth_env,
    )
    assert not dec_env.execution_authorized
    assert dec_env.reason is Phase5DenialReason.ENVIRONMENT_COMPROMISED
    assert dec_env.invariants.k_containment_active is True

    # 7. Prohibited classical locked after PQ migration lock blocks classical-only tx
    gov_mig, sim_mig, auth_mig, ver_mig = _setup_governor(tmp_path / "perm_mig")
    sim_mig.migration.prohibited_classical_locked = True
    tx_cls = _make_signed_tx(ver_mig, request_id="req-cls", nonce=1)
    auth_cls = auth_mig.issue_intent(
        intent_id="i-cls",
        wallet_id=WALLET_ID,
        intent=_intent_record(request_id="req-cls"),
    )
    dec_cls = gov_mig.evaluate(tx_cls, auth_cls)
    assert not dec_cls.execution_authorized
    assert dec_cls.reason is Phase5DenialReason.PROHIBITED_CLASSICAL_LOCKED
    assert dec_cls.invariants.k_containment_active is True

    # Recovery succeeds cleanly once authorized token is presented
    tok = sim_mig.issue_release_token("sec-ops", 10, integrity_remediation=False)
    rec_dec = sim_mig.recover_containment(
        RecoveryRequest(
            token=tok,
            explicit_authorization=True,
            environment_attested_clean=True,
        )
    )
    assert rec_dec.recovered and not sim_mig.containment.active


def test_advisory_telemetry_non_interference(tmp_path: Path):
    """Strict vs permissive geometric/shadow telemetry cannot flip E(x, t)."""
    rng = random.Random(202605)
    train_runs = []
    for _ in range(12):
        s = [0.0] * 5
        seq = []
        for _t in range(24):
            s = [max(-0.9, min(0.9, 0.7 * v + rng.gauss(0.0, 0.04))) for v in s]
            seq.append(tuple(s))
        train_runs.append(seq)
    shadow_cfg = ClippedTemporalShadowConfig(lookback=8, coupled_clipped_threshold=0.01)
    shadow_base = ClippedTemporalShadowBaseline.fit_from_training_runs(
        train_runs, shadow_cfg
    )
    shadow_mon = ClippedTemporalShadowMonitor(shadow_base)

    gov_permissive, sim_a, auth_a, ver_a = _setup_governor(
        tmp_path / "perm_obs",
        observer=GeometricWalletObserver(zonotope_scale=2.0, sqrt2_radius_norm=2.0),
    )
    gov_strict, sim_b, auth_b, ver_b = _setup_governor(
        tmp_path / "strict_obs",
        observer=GeometricWalletObserver(zonotope_scale=0.02, sqrt2_radius_norm=0.02),
        temporal_monitor=shadow_mon,
    )

    tx = _make_signed_tx(ver_a, request_id="req-adv", nonce=1)
    rec = _intent_record(request_id="req-adv")
    ai_a = auth_a.issue_intent(intent_id="i-adv", wallet_id=WALLET_ID, intent=rec)
    ai_b = auth_b.issue_intent(intent_id="i-adv", wallet_id=WALLET_ID, intent=rec)

    dec_a = gov_permissive.evaluate(tx, ai_a)
    dec_b = gov_strict.evaluate(tx, ai_b)

    assert dec_a.advisory_telemetry.authorizing is False
    assert dec_b.advisory_telemetry.authorizing is False
    assert dec_a.advisory_telemetry.geometric_admissible is True
    assert dec_b.advisory_telemetry.geometric_admissible is False
    assert dec_b.advisory_telemetry.temporal_clipped_score is not None

    # Both authorized identically because geometric/statistical telemetry is advisory only
    assert dec_a.execution_authorized is True and dec_b.execution_authorized is True
    assert dec_a.invariants == dec_b.invariants
    assert sim_a.ledger.rolling_spent_sats == sim_b.ledger.rolling_spent_sats


def test_mid_session_disk_tamper_fails_closed(tmp_path: Path):
    gov, sim, auth, verifier = _setup_governor(tmp_path / "tamper")
    sim.store.state_path.write_text('{"corrupted": true}\n', encoding="utf-8")

    tx = _make_signed_tx(verifier, request_id="req-tamper", nonce=1)
    ai = auth.issue_intent(
        intent_id="i-tamper",
        wallet_id=WALLET_ID,
        intent=_intent_record(request_id="req-tamper"),
    )
    dec = gov.evaluate(tx, ai)
    assert not dec.execution_authorized
    assert dec.reason is Phase5DenialReason.STATE_CONTINUITY_FAILED
    assert dec.invariants.k_containment_active is True
    assert sim.containment.integrity_compromised is True


def test_explicit_boundary_governed_wallet_blocked_vs_external_consensus_accepted(
    tmp_path: Path,
):
    """Prove local governance blocks compromised keys locally, not external consensus."""
    crypto_ec = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ec")
    hashes = pytest.importorskip("cryptography.hazmat.primitives.hashes")
    ser = pytest.importorskip("cryptography.hazmat.primitives.serialization")

    compromised_priv = crypto_ec.generate_private_key(crypto_ec.SECP256K1())
    pub_hex = (
        compromised_priv.public_key()
        .public_bytes(ser.Encoding.X962, ser.PublicFormat.CompressedPoint)
        .hex()
    )
    secp_verifier = Secp256k1EcdsaVerifier()

    gov, sim, _, _ = _setup_governor(tmp_path / "boundary", verifier=secp_verifier)
    draft = _make_signed_tx(
        HmacTestFixtureVerifier(SIGNING_TEST_KEY),
        request_id="req-exfil",
        nonce=1,
        recipient_tag="exfil99",
        pubkey_hex=pub_hex,
    )
    sig_hex = compromised_priv.sign(
        draft.canonical_message_bytes(), crypto_ec.ECDSA(hashes.SHA256())
    ).hex()
    compromised_tx = replace(draft, classical_signature_hex=sig_hex)

    # 1. Inside governed wallet execution path -> BLOCKED (C=True, I=False, E=False)
    governed_dec = gov.evaluate(compromised_tx, auth_intent=None)
    assert governed_dec.execution_authorized is False
    assert governed_dec.invariants.c_crypto_valid is True
    assert governed_dec.invariants.i_intent_authenticated is False
    assert governed_dec.invariants.execution_permitted is False
    assert sim.ledger.last_nonce == 0

    # 2. Same tx broadcast directly to external consensus outside wallet -> ACCEPTED (C=True)
    external = simulate_external_consensus_broadcast(compromised_tx, secp_verifier)
    assert external.consensus_crypto_valid is True
    assert external.wallet_governance_bypassed is True
    assert external.broadcast_accepted_in_simulation is True
