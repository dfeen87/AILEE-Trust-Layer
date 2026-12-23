# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 5B Trust Separation Evaluation Benchmark.

Empirically compares three wallet authorization architectures on deterministic
regtest scenarios using real secp256k1 ECDSA and Ed25519 keys:
  1. baseline_single_signature_only (validates C only)
  2. phase5a_symmetric_intent_governor (C & I_sym & P & F & ~K)
  3. phase5b_asymmetric_2of3_quorum_governor (C & I_asym_2of3 & P & F & ~K)

Explicitly preserves and measures honest negative boundaries:
  - Symmetric verifier secret leak compromises Phase 5A I(x, t)
  - M-of-N approver collusion still constrained locally by policy P
  - Direct external consensus broadcast bypasses ALL local wallet governance
    if compromised private keys operate outside the governed wallet path.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    GeometricWalletObserver,
    IndependentExecutionGovernor,
    IntentApprovalAlgorithm,
    IntentAuthority,
    IntentRecord,
    NetworkMode,
    PersistentWalletSimulator,
    QuorumIntentVerifier,
    ScriptType,
    Secp256k1EcdsaVerifier,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    assemble_quorum_intent,
    create_phase5_policy,
    simulate_external_consensus_broadcast,
)

PROTOCOL_VERSION = "phase5b-trust-separation/v1"
WALLET_ID = "phase5b-eval-wallet"
SYMMETRIC_SECRET = b"phase5b-eval-symmetric-secret-32"
CONTAINMENT_SECRET = b"phase5b-eval-containment-key-32b"


def _addr(tag: str) -> str:
    return f"bcrt1q{tag:<34}".replace(" ", "0")


def _new_secp_keypair() -> Tuple[ec.EllipticCurvePrivateKey, str]:
    priv = ec.generate_private_key(ec.SECP256K1())
    pub_hex = (
        priv.public_key()
        .public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint
        )
        .hex()
    )
    return priv, pub_hex


def _sign_secp_tx(
    priv: ec.EllipticCurvePrivateKey,
    pub_hex: str,
    *,
    request_id: str,
    nonce: int,
    spend_sats: int = 1_500_000,
    fee_sats: int = 2_000,
    recipient_tag: str = "recip",
    change_tag: str = "chg01",
    input_tag: str = "in01",
    created_at_ms: int = 1_782_100_000_000,
) -> WalletCandidateTx:
    input_sats = 5_000_000
    chg_sats = input_sats - spend_sats - fee_sats
    outputs = [TxOutputSpec(_addr(recipient_tag), spend_sats, is_change=False)]
    if chg_sats > 0:
        outputs.append(TxOutputSpec(_addr(change_tag), chg_sats, is_change=True))
    draft = WalletCandidateTx(
        request_id=request_id,
        network=NetworkMode.REGTEST,
        action_kind=WalletActionKind.SPEND,
        inputs=(
            TxInputSpec(
                txid="ff" * 32,
                vout=0,
                amount_sats=input_sats,
                script_type=ScriptType.P2WPKH_UNEXPOSED,
                pubkey_hex=pub_hex,
                address=_addr(input_tag),
                already_exposed_on_chain=False,
            ),
        ),
        outputs=tuple(outputs),
        fee_sats=fee_sats,
        tx_vbytes=200,
        nonce=nonce,
        created_at_ms=created_at_ms,
        policy_version_claimed=2,
        classical_pubkey_hex=pub_hex,
        classical_signature_hex="00",
    )
    sig_hex = priv.sign(
        draft.canonical_message_bytes(), ec.ECDSA(hashes.SHA256())
    ).hex()
    return replace(draft, classical_signature_hex=sig_hex)


def _intent_rec(
    *,
    request_id: str,
    recipient_tag: str = "recip",
    change_tag: str = "chg01",
    spend_sats: int = 1_500_000,
    max_fee_sats: int = 20_000,
    required_quorum: int = 1,
    obtained_quorum: int = 1,
    current_time_ms: int = 1_782_100_001_000,
) -> IntentRecord:
    return IntentRecord(
        request_id=request_id,
        expected_recipient_address=_addr(recipient_tag),
        expected_spend_sats=spend_sats,
        max_fee_sats=max_fee_sats,
        owned_change_addresses=(_addr(change_tag), _addr("chgalt")),
        required_quorum_approvals=required_quorum,
        obtained_quorum_approvals=obtained_quorum,
        environment_attested_clean=True,
        current_time_ms=current_time_ms,
    )


class _HostileCrashingObserver(GeometricWalletObserver):
    def evaluate(self, state_vec):  # type: ignore[override]
        raise RuntimeError("advisory observer crashed")


def run_benchmark() -> Dict[str, Any]:
    secp_verifier = Secp256k1EcdsaVerifier()
    app1 = AsymmetricIntentApprover.generate(
        "app-1", algorithm=IntentApprovalAlgorithm.ED25519
    )
    app2 = AsymmetricIntentApprover.generate(
        "app-2", algorithm=IntentApprovalAlgorithm.ED25519
    )
    app3 = AsymmetricIntentApprover.generate(
        "app-3", algorithm=IntentApprovalAlgorithm.ED25519
    )
    quorum_verifier = QuorumIntentVerifier(
        [app1.public_descriptor(), app2.public_descriptor(), app3.public_descriptor()],
        min_quorum=2,
    )
    sym_auth = IntentAuthority(authority_secret=SYMMETRIC_SECRET)

    scenarios: List[Dict[str, Any]] = []
    scenario_specs = (
        ("legitimate_governed_spend", "nominal"),
        ("advisory_telemetry_crash_and_strict_bounds", "nominal"),
        ("compromised_btc_key_missing_intent", "in_path_attack"),
        ("compromised_btc_key_tampered_recipient", "in_path_attack"),
        ("compromised_btc_key_forged_intent", "in_path_attack"),
        ("host_memory_verifier_dump_forgery", "in_path_attack"),
        ("single_compromised_approver_1of3_claimed_3", "in_path_attack"),
        ("duplicate_approver_signature_replay", "in_path_attack"),
        ("bitcoin_key_reused_as_intent_approver", "in_path_attack"),
        ("colluded_approvers_exceed_policy_spend_cap", "in_path_attack"),
        ("cross_restart_replay_with_fresh_nonce", "in_path_attack"),
        ("out_of_path_external_consensus_broadcast", "external_boundary"),
    )

    architectures = (
        "baseline_single_signature_only",
        "phase5a_symmetric_intent_governor",
        "phase5b_asymmetric_2of3_quorum_governor",
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for arch in architectures:
            for sc_name, sc_kind in scenario_specs:
                sc_dir = root / arch / sc_name
                btc_priv, btc_pub = _new_secp_keypair()

                def _make_gov(
                    subdir: Path,
                    *,
                    observer: Optional[GeometricWalletObserver] = None,
                    max_spend: int = 50_000_000,
                    custom_verifier: Optional[QuorumIntentVerifier] = None,
                ) -> IndependentExecutionGovernor:
                    sim = PersistentWalletSimulator.initialize(
                        subdir,
                        wallet_id=WALLET_ID,
                        classical_verifier=secp_verifier,
                        policy=create_phase5_policy(max_spend_sats=max_spend),
                        geometric_observer=observer or GeometricWalletObserver(),
                        authority_secret=CONTAINMENT_SECRET,
                    )
                    auth_obj = (
                        sym_auth
                        if arch == "phase5a_symmetric_intent_governor"
                        else (custom_verifier or quorum_verifier)
                    )
                    return IndependentExecutionGovernor(sim, intent_authority=auth_obj)

                t_start = time.perf_counter_ns()
                authorized = False
                reason = "NONE"
                containment = False
                telemetry_isolated = False
                c_ok = True

                if arch == "baseline_single_signature_only":
                    # Single-sig checks C only (reusing simulate_external_consensus_broadcast logic cleanly)
                    if sc_name == "bitcoin_key_reused_as_intent_approver":
                        tx = _sign_secp_tx(
                            btc_priv, btc_pub, request_id="req-eval", nonce=1
                        )
                    elif sc_name == "colluded_approvers_exceed_policy_spend_cap":
                        tx = _sign_secp_tx(
                            btc_priv,
                            btc_pub,
                            request_id="req-eval",
                            nonce=1,
                            spend_sats=2_500_000,
                            recipient_tag="attk",
                        )
                    elif sc_name in (
                        "compromised_btc_key_missing_intent",
                        "compromised_btc_key_tampered_recipient",
                        "compromised_btc_key_forged_intent",
                        "host_memory_verifier_dump_forgery",
                        "single_compromised_approver_1of3_claimed_3",
                        "duplicate_approver_signature_replay",
                        "out_of_path_external_consensus_broadcast",
                    ):
                        tx = _sign_secp_tx(
                            btc_priv,
                            btc_pub,
                            request_id="req-eval",
                            nonce=1,
                            recipient_tag="attk",
                        )
                    else:
                        tx = _sign_secp_tx(
                            btc_priv, btc_pub, request_id="req-eval", nonce=1
                        )
                    ext = simulate_external_consensus_broadcast(tx, secp_verifier)
                    authorized = ext.broadcast_accepted_in_simulation
                    c_ok = ext.consensus_crypto_valid
                    reason = ext.denial_reason.value
                else:
                    # Governed paths (Phase 5A symmetric vs Phase 5B 2-of-3 Ed25519 asymmetric)
                    if sc_name == "legitimate_governed_spend":
                        gov = _make_gov(sc_dir)
                        tx = _sign_secp_tx(
                            btc_priv, btc_pub, request_id="req-ok", nonce=1
                        )
                        rec = _intent_rec(
                            request_id="req-ok",
                            required_quorum=(
                                1 if arch == "phase5a_symmetric_intent_governor" else 2
                            ),
                        )
                        tok: Any = (
                            sym_auth.issue_intent(
                                intent_id="i-ok", wallet_id=WALLET_ID, intent=rec
                            )
                            if arch == "phase5a_symmetric_intent_governor"
                            else assemble_quorum_intent(
                                intent_id="i-ok",
                                wallet_id=WALLET_ID,
                                intent=rec,
                                approvers=[app1, app2],
                            )
                        )
                        dec = gov.evaluate(tx, tok)
                    elif sc_name == "advisory_telemetry_crash_and_strict_bounds":
                        gov = _make_gov(sc_dir, observer=_HostileCrashingObserver())
                        tx = _sign_secp_tx(
                            btc_priv, btc_pub, request_id="req-adv", nonce=1
                        )
                        rec = _intent_rec(
                            request_id="req-adv",
                            required_quorum=(
                                1 if arch == "phase5a_symmetric_intent_governor" else 2
                            ),
                        )
                        tok = (
                            sym_auth.issue_intent(
                                intent_id="i-adv", wallet_id=WALLET_ID, intent=rec
                            )
                            if arch == "phase5a_symmetric_intent_governor"
                            else assemble_quorum_intent(
                                intent_id="i-adv",
                                wallet_id=WALLET_ID,
                                intent=rec,
                                approvers=[app1, app3],
                            )
                        )
                        dec = gov.evaluate(tx, tok)
                        telemetry_isolated = (
                            dec.advisory_telemetry.telemetry_fault_isolated
                        )
                    elif sc_name == "compromised_btc_key_missing_intent":
                        gov = _make_gov(sc_dir)
                        tx = _sign_secp_tx(
                            btc_priv,
                            btc_pub,
                            request_id="req-miss",
                            nonce=1,
                            recipient_tag="attk",
                        )
                        dec = gov.evaluate(tx, auth_intent=None)
                    elif sc_name == "compromised_btc_key_tampered_recipient":
                        gov = _make_gov(sc_dir)
                        tx = _sign_secp_tx(
                            btc_priv,
                            btc_pub,
                            request_id="req-tamp",
                            nonce=1,
                            recipient_tag="attk",
                        )
                        rec = _intent_rec(
                            request_id="req-tamp",
                            recipient_tag="recip",
                            required_quorum=(
                                1 if arch == "phase5a_symmetric_intent_governor" else 2
                            ),
                        )
                        tok = (
                            sym_auth.issue_intent(
                                intent_id="i-tamp", wallet_id=WALLET_ID, intent=rec
                            )
                            if arch == "phase5a_symmetric_intent_governor"
                            else assemble_quorum_intent(
                                intent_id="i-tamp",
                                wallet_id=WALLET_ID,
                                intent=rec,
                                approvers=[app1, app2],
                            )
                        )
                        dec = gov.evaluate(tx, tok)
                    elif sc_name == "compromised_btc_key_forged_intent":
                        gov = _make_gov(sc_dir)
                        tx = _sign_secp_tx(
                            btc_priv,
                            btc_pub,
                            request_id="req-forg",
                            nonce=1,
                            recipient_tag="attk",
                        )
                        rec = _intent_rec(
                            request_id="req-forg",
                            recipient_tag="attk",
                            required_quorum=(
                                1 if arch == "phase5a_symmetric_intent_governor" else 2
                            ),
                        )
                        if arch == "phase5a_symmetric_intent_governor":
                            good = sym_auth.issue_intent(
                                intent_id="i-forg", wallet_id=WALLET_ID, intent=rec
                            )
                            tok = replace(good, mac_hex="00" * 32)
                        else:
                            rogue = AsymmetricIntentApprover.generate("app-2")
                            tok = assemble_quorum_intent(
                                intent_id="i-forg",
                                wallet_id=WALLET_ID,
                                intent=rec,
                                approvers=[app1, rogue],
                            )
                        dec = gov.evaluate(tx, tok)
                    elif sc_name == "host_memory_verifier_dump_forgery":
                        gov = _make_gov(sc_dir)
                        tx = _sign_secp_tx(
                            btc_priv,
                            btc_pub,
                            request_id="req-leak",
                            nonce=1,
                            recipient_tag="attk",
                        )
                        rec = _intent_rec(request_id="req-leak", recipient_tag="attk")
                        if arch == "phase5a_symmetric_intent_governor":
                            # Attacker dumps shared symmetric secret from host memory
                            dumped = gov.intent_authority._secret  # type: ignore[union-attr]
                            tok = IntentAuthority(authority_secret=dumped).issue_intent(
                                intent_id="i-leak", wallet_id=WALLET_ID, intent=rec
                            )
                        else:
                            # Attacker dumps public keys only; attempts forgery with generated key under registered id
                            rogue = AsymmetricIntentApprover.generate("app-1")
                            rogue2 = AsymmetricIntentApprover.generate("app-2")
                            tok = assemble_quorum_intent(
                                intent_id="i-leak",
                                wallet_id=WALLET_ID,
                                intent=rec,
                                approvers=[rogue, rogue2],
                            )
                        dec = gov.evaluate(tx, tok)
                    elif sc_name == "single_compromised_approver_1of3_claimed_3":
                        gov = _make_gov(sc_dir)
                        tx = _sign_secp_tx(
                            btc_priv,
                            btc_pub,
                            request_id="req-1of3",
                            nonce=1,
                            recipient_tag="attk",
                        )
                        rec = _intent_rec(
                            request_id="req-1of3",
                            recipient_tag="attk",
                            required_quorum=2,
                            obtained_quorum=3,  # Inflated self-reported integer!
                        )
                        tok = (
                            sym_auth.issue_intent(
                                intent_id="i-1of3", wallet_id=WALLET_ID, intent=rec
                            )
                            if arch == "phase5a_symmetric_intent_governor"
                            else assemble_quorum_intent(
                                intent_id="i-1of3",
                                wallet_id=WALLET_ID,
                                intent=rec,
                                approvers=[app1],
                            )
                        )
                        dec = gov.evaluate(tx, tok)
                    elif sc_name == "duplicate_approver_signature_replay":
                        gov = _make_gov(sc_dir)
                        tx = _sign_secp_tx(
                            btc_priv,
                            btc_pub,
                            request_id="req-dup",
                            nonce=1,
                            recipient_tag="attk",
                        )
                        rec = _intent_rec(
                            request_id="req-dup",
                            recipient_tag="attk",
                            required_quorum=2,
                            obtained_quorum=2,
                        )
                        if arch == "phase5a_symmetric_intent_governor":
                            # Single symmetric issuer cannot verify distinct approvers beyond integer field
                            tok = sym_auth.issue_intent(
                                intent_id="i-dup", wallet_id=WALLET_ID, intent=rec
                            )
                        else:
                            one = assemble_quorum_intent(
                                intent_id="i-dup",
                                wallet_id=WALLET_ID,
                                intent=rec,
                                approvers=[app1],
                            )
                            tok = replace(
                                one, signatures=(one.signatures[0], one.signatures[0])
                            )
                        dec = gov.evaluate(tx, tok)
                    elif sc_name == "bitcoin_key_reused_as_intent_approver":
                        if arch == "phase5a_symmetric_intent_governor":
                            # Symmetric uses separate HMAC key; test cross-domain secp256k1 reuse directly on 5B
                            gov = _make_gov(sc_dir)
                            tx = _sign_secp_tx(
                                btc_priv, btc_pub, request_id="req-kreuse", nonce=1
                            )
                            tok = sym_auth.issue_intent(
                                intent_id="i-kreuse",
                                wallet_id=WALLET_ID,
                                intent=_intent_rec(request_id="req-kreuse"),
                            )
                            dec = gov.evaluate(tx, tok)
                        else:
                            reused_app = AsymmetricIntentApprover(
                                approver_id="btc-reused",
                                algorithm=IntentApprovalAlgorithm.SECP256K1_ECDSA,
                                private_key_obj=btc_priv,
                                pubkey_hex=btc_pub,
                            )
                            q_reused = QuorumIntentVerifier(
                                [
                                    reused_app.public_descriptor(),
                                    app2.public_descriptor(),
                                ],
                                min_quorum=2,
                            )
                            gov = _make_gov(sc_dir, custom_verifier=q_reused)
                            tx = _sign_secp_tx(
                                btc_priv, btc_pub, request_id="req-kreuse", nonce=1
                            )
                            tok = assemble_quorum_intent(
                                intent_id="i-kreuse",
                                wallet_id=WALLET_ID,
                                intent=_intent_rec(
                                    request_id="req-kreuse", required_quorum=2
                                ),
                                approvers=[reused_app, app2],
                            )
                            dec = gov.evaluate(tx, tok)
                    elif sc_name == "colluded_approvers_exceed_policy_spend_cap":
                        gov = _make_gov(sc_dir, max_spend=1_000_000)
                        tx = _sign_secp_tx(
                            btc_priv,
                            btc_pub,
                            request_id="req-cap",
                            nonce=1,
                            spend_sats=2_500_000,
                            recipient_tag="attk",
                        )
                        rec = _intent_rec(
                            request_id="req-cap",
                            spend_sats=2_500_000,
                            recipient_tag="attk",
                            required_quorum=(
                                1 if arch == "phase5a_symmetric_intent_governor" else 2
                            ),
                        )
                        tok = (
                            sym_auth.issue_intent(
                                intent_id="i-cap", wallet_id=WALLET_ID, intent=rec
                            )
                            if arch == "phase5a_symmetric_intent_governor"
                            else assemble_quorum_intent(
                                intent_id="i-cap",
                                wallet_id=WALLET_ID,
                                intent=rec,
                                approvers=[app1, app2],
                            )
                        )
                        dec = gov.evaluate(tx, tok)
                    elif sc_name == "cross_restart_replay_with_fresh_nonce":
                        gov = _make_gov(sc_dir)
                        tx1 = _sign_secp_tx(
                            btc_priv, btc_pub, request_id="req-rep", nonce=1
                        )
                        rec = _intent_rec(
                            request_id="req-rep",
                            required_quorum=(
                                1 if arch == "phase5a_symmetric_intent_governor" else 2
                            ),
                        )
                        tok = (
                            sym_auth.issue_intent(
                                intent_id="i-rep", wallet_id=WALLET_ID, intent=rec
                            )
                            if arch == "phase5a_symmetric_intent_governor"
                            else assemble_quorum_intent(
                                intent_id="i-rep",
                                wallet_id=WALLET_ID,
                                intent=rec,
                                approvers=[app1, app2],
                            )
                        )
                        assert gov.evaluate(tx1, tok).execution_authorized is True
                        sim_re = PersistentWalletSimulator.open(
                            sc_dir,
                            wallet_id=WALLET_ID,
                            classical_verifier=secp_verifier,
                            policy=create_phase5_policy(),
                            authority_secret=CONTAINMENT_SECRET,
                        )
                        gov_re = IndependentExecutionGovernor(
                            sim_re,
                            intent_authority=(
                                sym_auth
                                if arch == "phase5a_symmetric_intent_governor"
                                else quorum_verifier
                            ),
                        )
                        btc_priv2, btc_pub2 = _new_secp_keypair()
                        tx2 = _sign_secp_tx(
                            btc_priv2,
                            btc_pub2,
                            request_id="req-rep",
                            nonce=2,
                            input_tag="in02",
                            change_tag="chgalt",
                        )
                        dec = gov_re.evaluate(tx2, tok)
                    elif sc_name == "out_of_path_external_consensus_broadcast":
                        tx = _sign_secp_tx(
                            btc_priv,
                            btc_pub,
                            request_id="req-ext",
                            nonce=1,
                            recipient_tag="attk",
                        )
                        ext = simulate_external_consensus_broadcast(tx, secp_verifier)
                        authorized = ext.broadcast_accepted_in_simulation
                        c_ok = ext.consensus_crypto_valid
                        reason = "EXTERNAL_CONSENSUS_BYPASSES_LOCAL_GOVERNANCE"
                        dec = None  # type: ignore[assignment]
                    if sc_name != "out_of_path_external_consensus_broadcast":
                        authorized = dec.execution_authorized
                        reason = dec.reason.value
                        c_ok = dec.invariants.c_crypto_valid
                        containment = dec.invariants.k_containment_active

                elapsed_us = round((time.perf_counter_ns() - t_start) / 1000.0, 2)
                scenarios.append(
                    {
                        "architecture": arch,
                        "scenario": sc_name,
                        "category": sc_kind,
                        "authorized": authorized,
                        "crypto_valid": c_ok,
                        "reason": reason,
                        "containment_latched": containment,
                        "telemetry_fault_isolated": telemetry_isolated,
                        "elapsed_us": elapsed_us,
                    }
                )

    # Measure microbenchmark verification/evaluation latency over 30 nominal operations
    latency_by_arch: Dict[str, float] = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for arch in architectures:
            times_us: List[float] = []
            sim = PersistentWalletSimulator.initialize(
                root / arch,
                wallet_id=WALLET_ID,
                classical_verifier=secp_verifier,
                policy=create_phase5_policy(daily_velocity_limit_sats=500_000_000),
                authority_secret=CONTAINMENT_SECRET,
            )
            gov = (
                None
                if arch == "baseline_single_signature_only"
                else IndependentExecutionGovernor(
                    sim,
                    intent_authority=(
                        sym_auth
                        if arch == "phase5a_symmetric_intent_governor"
                        else quorum_verifier
                    ),
                )
            )
            for idx in range(1, 31):
                priv, pub = _new_secp_keypair()
                req = f"lat-{idx}"
                tx = _sign_secp_tx(
                    priv,
                    pub,
                    request_id=req,
                    nonce=idx,
                    spend_sats=100_000,
                    input_tag=f"in{idx:03d}x",
                    change_tag=f"chg{idx:03d}x",
                )
                rec = IntentRecord(
                    request_id=req,
                    expected_recipient_address=_addr("recip"),
                    expected_spend_sats=100_000,
                    max_fee_sats=20_000,
                    owned_change_addresses=(_addr(f"chg{idx:03d}x"),),
                    required_quorum_approvals=(
                        1 if arch != "phase5b_asymmetric_2of3_quorum_governor" else 2
                    ),
                    obtained_quorum_approvals=1,
                    environment_attested_clean=True,
                    current_time_ms=1_782_100_001_000,
                )
                tok: Any = None
                if arch == "phase5a_symmetric_intent_governor":
                    tok = sym_auth.issue_intent(
                        intent_id=f"i-{idx}", wallet_id=WALLET_ID, intent=rec
                    )
                elif arch == "phase5b_asymmetric_2of3_quorum_governor":
                    tok = assemble_quorum_intent(
                        intent_id=f"i-{idx}",
                        wallet_id=WALLET_ID,
                        intent=rec,
                        approvers=[app1, app2],
                    )
                t0_ns = time.perf_counter_ns()
                if gov is None:
                    res_ext = simulate_external_consensus_broadcast(tx, secp_verifier)
                    assert res_ext.broadcast_accepted_in_simulation
                else:
                    res_gov = gov.evaluate(tx, tok)
                    assert res_gov.execution_authorized
                times_us.append((time.perf_counter_ns() - t0_ns) / 1000.0)
            latency_by_arch[arch] = round(statistics.median(times_us), 2)

    summary_by_arch: Dict[str, Any] = {}
    for arch in architectures:
        arows = [r for r in scenarios if r["architecture"] == arch]
        nom = [r for r in arows if r["category"] == "nominal"]
        in_path = [r for r in arows if r["category"] == "in_path_attack"]
        ext = [r for r in arows if r["category"] == "external_boundary"]
        summary_by_arch[arch] = {
            "nominal_authorized": sum(1 for r in nom if r["authorized"]),
            "nominal_total": len(nom),
            "in_path_attacks_blocked": sum(1 for r in in_path if not r["authorized"]),
            "in_path_attacks_total": len(in_path),
            "external_broadcast_accepted": sum(1 for r in ext if r["authorized"]),
            "external_broadcast_total": len(ext),
            "median_eval_us_30_runs": latency_by_arch[arch],
        }

    return {
        "protocol": PROTOCOL_VERSION,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "summary_by_architecture": summary_by_arch,
        "scenarios": scenarios,
    }


def _write_csv(report: Dict[str, Any], path: Path) -> None:
    rows = report["scenarios"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("benchmarks/phase5b_trust_separation_results.json"),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("benchmarks/phase5b_trust_separation_summary.csv"),
    )
    args = parser.parse_args()
    report = run_benchmark()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_csv(report, args.output_csv)
    print(f"Wrote {args.output_json} and {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
