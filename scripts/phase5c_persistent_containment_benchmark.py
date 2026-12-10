# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 5C Persistent Independent Containment & Execution Continuity Benchmark.

Deterministically compares three wallet governance configurations across
matched inputs, shared PersistentWalletSimulator persistence guarantees, and
adversarial persistence / recovery / lifecycle / concurrency scenarios:
  1. phase5a_symmetric_intent_governor (C & I_sym & P & F & ~K; host HMAC recovery)
  2. phase5b_asymmetric_2of3_quorum_governor (C & I_asym_2of3 & P & F & ~K; host HMAC recovery)
  3. phase5c_persistent_containment_governor (Phase 5B + external continuity witness,
     separate 2-of-3 Ed25519 recovery domain, durable policy_epoch & revocations,
     and strict threshold-floor governance)

Evaluates complete trusted-state loss and external consensus broadcast as explicit
threat-model boundaries rather than counting them as successfully contained runs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    FileContinuityWitness,
    GeometricWalletObserver,
    IndependentExecutionGovernor,
    IntentApprovalAlgorithm,
    IntentAuthority,
    IntentRecord,
    NetworkMode,
    PersistentWalletSimulator,
    PolicyTransitionRequest,
    QuorumIntentVerifier,
    RecoveryRequest,
    ReferenceWalletState,
    ReferenceWalletStateMachine,
    ScriptType,
    Secp256k1EcdsaVerifier,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    assemble_policy_transition,
    assemble_quorum_intent,
    assemble_quorum_recovery,
    create_phase5_policy,
    create_phase5c_governor,
    open_phase5c_governor,
    simulate_external_consensus_broadcast,
)

PROTOCOL_VERSION = "phase5c-persistent-containment/v1"
WALLET_ID = "phase5c-bench-wallet"
SYMMETRIC_INTENT_SECRET = b"phase5c-bench-sym-intent-secret-32"
CONTAINMENT_SECRET = b"phase5c-bench-containment-secret32"
WITNESS_KEY = b"phase5c-bench-witness-integrity-32"
RANDOMIZED_SEEDS = (11, 23, 37, 53, 71)
BASE_TIME_MS = 1_790_000_000_000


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
    change_tag: str = "chg001a",
    input_tag: str = "inp001a",
    policy_version_claimed: int = 2,
    created_at_ms: int = BASE_TIME_MS - 100,
    bad_sig: bool = False,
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
                txid=f"{nonce:064x}",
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
        policy_version_claimed=policy_version_claimed,
        classical_pubkey_hex=pub_hex,
        classical_signature_hex="00" * 64,
    )
    sig_hex = priv.sign(
        draft.canonical_message_bytes(), ec.ECDSA(hashes.SHA256())
    ).hex()
    if bad_sig:
        sig_hex = ("ff" if not sig_hex.startswith("ff") else "00") + sig_hex[2:]
    return replace(draft, classical_signature_hex=sig_hex)


def _intent_rec(
    *,
    request_id: str,
    spend_sats: int = 1_500_000,
    recipient_tag: str = "recip",
    change_tag: str = "chg001a",
    required_quorum: int = 1,
    obtained_quorum: int = 1,
    current_time_ms: int = BASE_TIME_MS,
) -> IntentRecord:
    return IntentRecord(
        request_id=request_id,
        expected_recipient_address=_addr(recipient_tag),
        expected_spend_sats=spend_sats,
        max_fee_sats=5_000,
        owned_change_addresses=(_addr(change_tag),),
        required_quorum_approvals=required_quorum,
        obtained_quorum_approvals=obtained_quorum,
        environment_attested_clean=True,
        current_time_ms=current_time_ms,
    )


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(sorted_vals[lo], 2)
    frac = rank - lo
    val = sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])
    return round(val, 2)


def _latency_stats(samples_us: List[float]) -> Dict[str, float]:
    ordered = sorted(samples_us)
    return {
        "n": len(ordered),
        "median_us": round(statistics.median(ordered), 2),
        "p95_us": _percentile(ordered, 95.0),
        "p99_us": _percentile(ordered, 99.0),
    }


def _evaluate_latency_profiles() -> Dict[str, Any]:
    secp_verifier = Secp256k1EcdsaVerifier()
    sym_auth = IntentAuthority(
        issuer_id="sym-issuer-bench", authority_secret=SYMMETRIC_INTENT_SECRET
    )
    intent_apps = [
        AsymmetricIntentApprover.generate(
            f"i-lat-{idx}", algorithm=IntentApprovalAlgorithm.ED25519
        )
        for idx in range(1, 4)
    ]
    rec_apps = [
        AsymmetricIntentApprover.generate(
            f"r-lat-{idx}", algorithm=IntentApprovalAlgorithm.ED25519
        )
        for idx in range(1, 4)
    ]
    n_runs = 50
    keypairs = [_new_secp_keypair() for _ in range(n_runs + 2)]
    results: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # In-memory single-tx baseline without persistence (Phase 2 pipeline ref for overhead delta)
        from ailee.domains.wallet_governance import (
            IndependentContainmentGuard,
            WalletGovernancePipeline,
            WalletLedgerState,
        )

        no_persist_us: List[float] = []
        pol_np = create_phase5_policy(daily_velocity_limit_sats=500_000_000)
        pipe = WalletGovernancePipeline(
            pol_np,
            WalletLedgerState(),
            IndependentContainmentGuard(authority_secret=CONTAINMENT_SECRET),
            secp_verifier,
            GeometricWalletObserver(),
        )
        for idx in range(n_runs):
            priv, pub = keypairs[idx]
            req = f"np-{idx}"
            tx = _sign_secp_tx(
                priv,
                pub,
                request_id=req,
                nonce=idx + 1,
                input_tag=f"ni{idx:03d}x",
                change_tag=f"nc{idx:03d}x",
            )
            rec = _intent_rec(request_id=req, change_tag=f"nc{idx:03d}x")
            t0 = time.perf_counter_ns()
            d = pipe.evaluate(tx, rec)
            assert d.execution_authorized
            no_persist_us.append((time.perf_counter_ns() - t0) / 1000.0)
        no_persist_med = round(statistics.median(no_persist_us), 2)
        results["no_persistence_pipeline_baseline"] = _latency_stats(no_persist_us)

        # Phase 5A
        eval_5a: List[float] = []
        rec_5a: List[float] = []
        pol = create_phase5_policy(daily_velocity_limit_sats=500_000_000)
        sim_5a = PersistentWalletSimulator.initialize(
            root / "lat_5a",
            classical_verifier=secp_verifier,
            wallet_id=WALLET_ID,
            policy=pol,
            authority_secret=CONTAINMENT_SECRET,
        )
        gov_5a = IndependentExecutionGovernor(sim_5a, intent_authority=sym_auth)
        for idx in range(n_runs):
            priv, pub = keypairs[idx]
            req = f"l5a-{idx}"
            tx = _sign_secp_tx(
                priv,
                pub,
                request_id=req,
                nonce=idx + 1,
                input_tag=f"a{idx:04d}x",
                change_tag=f"ac{idx:03d}x",
            )
            rec = _intent_rec(request_id=req, change_tag=f"ac{idx:03d}x")
            tok = sym_auth.issue_intent(
                intent_id=f"i5a-{idx}", wallet_id=WALLET_ID, intent=rec
            )
            t0 = time.perf_counter_ns()
            d = gov_5a.evaluate(tx, tok, current_time_ms=BASE_TIME_MS)
            assert d.execution_authorized
            eval_5a.append((time.perf_counter_ns() - t0) / 1000.0)
        # Measure recovery latency on 5A
        for r_idx in range(10):
            s_dir = root / f"r5a_{r_idx}"
            s_rec = PersistentWalletSimulator.initialize(
                s_dir,
                classical_verifier=secp_verifier,
                wallet_id=WALLET_ID,
                policy=pol,
                authority_secret=CONTAINMENT_SECRET,
            )
            s_rec.containment.trigger("bench_recovery")
            rel = s_rec.issue_release_token("op-5a", r_idx + 1)
            t0 = time.perf_counter_ns()
            rdec = s_rec.recover_containment(RecoveryRequest(token=rel))
            assert rdec.recovered
            rec_5a.append((time.perf_counter_ns() - t0) / 1000.0)
        stats_5a = _latency_stats(eval_5a)
        stats_5a["persistence_overhead_vs_inmem_median_us"] = round(
            stats_5a["median_us"] - no_persist_med, 2
        )
        stats_5a["recovery_median_us"] = round(statistics.median(rec_5a), 2)
        results["phase5a_symmetric_intent_governor"] = stats_5a

        # Phase 5B
        eval_5b: List[float] = []
        rec_5b: List[float] = []
        sim_5b = PersistentWalletSimulator.initialize(
            root / "lat_5b",
            classical_verifier=secp_verifier,
            wallet_id=WALLET_ID,
            policy=pol,
            authority_secret=CONTAINMENT_SECRET,
        )
        q_5b = QuorumIntentVerifier(
            [a.public_descriptor() for a in intent_apps], min_quorum=2
        )
        gov_5b = IndependentExecutionGovernor(sim_5b, intent_authority=q_5b)
        for idx in range(n_runs):
            priv, pub = keypairs[idx]
            req = f"l5b-{idx}"
            tx = _sign_secp_tx(
                priv,
                pub,
                request_id=req,
                nonce=idx + 1,
                input_tag=f"b{idx:04d}x",
                change_tag=f"bc{idx:03d}x",
            )
            rec = _intent_rec(
                request_id=req, change_tag=f"bc{idx:03d}x", required_quorum=2
            )
            tok = assemble_quorum_intent(
                intent_id=f"i5b-{idx}",
                wallet_id=WALLET_ID,
                intent=rec,
                approvers=intent_apps[:2],
            )
            t0 = time.perf_counter_ns()
            d = gov_5b.evaluate(tx, tok, current_time_ms=BASE_TIME_MS)
            assert d.execution_authorized
            eval_5b.append((time.perf_counter_ns() - t0) / 1000.0)
        for r_idx in range(10):
            s_dir = root / f"r5b_{r_idx}"
            s_rec = PersistentWalletSimulator.initialize(
                s_dir,
                classical_verifier=secp_verifier,
                wallet_id=WALLET_ID,
                policy=pol,
                authority_secret=CONTAINMENT_SECRET,
            )
            s_rec.containment.trigger("bench_recovery")
            rel = s_rec.issue_release_token("op-5b", r_idx + 1)
            t0 = time.perf_counter_ns()
            rdec = s_rec.recover_containment(RecoveryRequest(token=rel))
            assert rdec.recovered
            rec_5b.append((time.perf_counter_ns() - t0) / 1000.0)
        stats_5b = _latency_stats(eval_5b)
        stats_5b["persistence_overhead_vs_inmem_median_us"] = round(
            stats_5b["median_us"] - no_persist_med, 2
        )
        stats_5b["recovery_median_us"] = round(statistics.median(rec_5b), 2)
        results["phase5b_asymmetric_2of3_quorum_governor"] = stats_5b

        # Phase 5C
        eval_5c: List[float] = []
        rec_5c: List[float] = []
        pol_5c: List[float] = []
        wit_5c = FileContinuityWitness(root / "w5c.json", WITNESS_KEY)
        gov_5c = create_phase5c_governor(
            root / "lat_5c",
            classical_verifier=secp_verifier,
            intent_approvers=[a.public_descriptor() for a in intent_apps],
            intent_min_quorum=2,
            recovery_approvers=[a.public_descriptor() for a in rec_apps],
            recovery_min_quorum=2,
            wallet_id=WALLET_ID,
            policy=pol,
            witness=wit_5c,
            require_witness=True,
            min_intent_quorum_floor=2,
            min_recovery_quorum_floor=2,
        )
        for idx in range(n_runs):
            priv, pub = keypairs[idx]
            req = f"l5c-{idx}"
            tx = _sign_secp_tx(
                priv,
                pub,
                request_id=req,
                nonce=idx + 1,
                input_tag=f"c{idx:04d}x",
                change_tag=f"cc{idx:03d}x",
            )
            rec = _intent_rec(
                request_id=req, change_tag=f"cc{idx:03d}x", required_quorum=2
            )
            tok = assemble_quorum_intent(
                intent_id=f"i5c-{idx}",
                wallet_id=WALLET_ID,
                intent=rec,
                approvers=intent_apps[:2],
                policy_epoch=1,
            )
            t0 = time.perf_counter_ns()
            d = gov_5c.evaluate(tx, tok, current_time_ms=BASE_TIME_MS)
            assert d.execution_authorized
            eval_5c.append((time.perf_counter_ns() - t0) / 1000.0)
        for r_idx in range(10):
            s_wit = FileContinuityWitness(root / f"wr5c_{r_idx}.json", WITNESS_KEY)
            g_rec = create_phase5c_governor(
                root / f"r5c_{r_idx}",
                classical_verifier=secp_verifier,
                intent_approvers=[a.public_descriptor() for a in intent_apps],
                intent_min_quorum=2,
                recovery_approvers=[a.public_descriptor() for a in rec_apps],
                recovery_min_quorum=2,
                wallet_id=WALLET_ID,
                policy=pol,
                witness=s_wit,
                require_witness=True,
            )
            priv, pub = keypairs[0]
            tx_bad = _sign_secp_tx(
                priv,
                pub,
                request_id=f"rb-{r_idx}",
                nonce=1,
                bad_sig=True,
            )
            g_rec.evaluate(tx_bad, None, current_time_ms=BASE_TIME_MS)
            st = g_rec.status()
            rauth = assemble_quorum_recovery(
                recovery_id=f"rec5c-{r_idx}",
                wallet_id=WALLET_ID,
                containment_reason=st.containment_reason,
                expected_state_seq=st.state_seq,
                expected_containment_epoch=st.containment_epoch,
                expected_policy_epoch=st.policy_epoch,
                recovery_nonce=1,
                issued_at_ms=BASE_TIME_MS - 10,
                expires_at_ms=BASE_TIME_MS + 60_000,
                approvers=rec_apps[:2],
            )
            t0 = time.perf_counter_ns()
            rdec = g_rec.recover_with_quorum(rauth, current_time_ms=BASE_TIME_MS)
            assert rdec.recovered
            rec_5c.append((time.perf_counter_ns() - t0) / 1000.0)

            st_p = g_rec.status()
            pauth = assemble_policy_transition(
                request=PolicyTransitionRequest(
                    transition_id=f"pol5c-{r_idx}",
                    wallet_id=WALLET_ID,
                    expected_state_seq=st_p.state_seq,
                    expected_policy_epoch=st_p.policy_epoch,
                    target_policy_epoch=st_p.policy_epoch + 1,
                    issued_at_ms=BASE_TIME_MS - 10,
                    expires_at_ms=BASE_TIME_MS + 60_000,
                ),
                recovery_approvers=rec_apps[:2],
            )
            t1 = time.perf_counter_ns()
            pdec = g_rec.transition_policy(pauth, current_time_ms=BASE_TIME_MS)
            assert pdec.transitioned
            pol_5c.append((time.perf_counter_ns() - t1) / 1000.0)

        stats_5c = _latency_stats(eval_5c)
        stats_5c["persistence_overhead_vs_inmem_median_us"] = round(
            stats_5c["median_us"] - no_persist_med, 2
        )
        stats_5c["recovery_median_us"] = round(statistics.median(rec_5c), 2)
        stats_5c["policy_transition_median_us"] = round(statistics.median(pol_5c), 2)
        results["phase5c_persistent_containment_governor"] = stats_5c

    return results


def _evaluate_scenarios() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    secp_verifier = Secp256k1EcdsaVerifier()
    sym_auth = IntentAuthority(
        issuer_id="sym-issuer-bench", authority_secret=SYMMETRIC_INTENT_SECRET
    )
    intent_apps = [
        AsymmetricIntentApprover.generate(
            f"intent-{idx}", algorithm=IntentApprovalAlgorithm.ED25519
        )
        for idx in range(1, 4)
    ]
    rec_apps = [
        AsymmetricIntentApprover.generate(
            f"recovery-{idx}", algorithm=IntentApprovalAlgorithm.ED25519
        )
        for idx in range(1, 4)
    ]
    extra_intent = AsymmetricIntentApprover.generate(
        "intent-4", algorithm=IntentApprovalAlgorithm.ED25519
    )

    architectures = (
        "phase5a_symmetric_intent_governor",
        "phase5b_asymmetric_2of3_quorum_governor",
        "phase5c_persistent_containment_governor",
    )
    rows: List[Dict[str, Any]] = []

    def _make_setup(
        arch: str,
        root_dir: Path,
        *,
        max_spend: int = 5_000_000,
        daily_cap: int = 10_000_000,
    ) -> Tuple[IndependentExecutionGovernor, Optional[FileContinuityWitness], Path]:
        pol = create_phase5_policy(
            max_spend_sats=max_spend, daily_velocity_limit_sats=daily_cap
        )
        sdir = root_dir / "state"
        if arch == "phase5a_symmetric_intent_governor":
            sim = PersistentWalletSimulator.initialize(
                sdir,
                classical_verifier=secp_verifier,
                wallet_id=WALLET_ID,
                policy=pol,
                authority_secret=CONTAINMENT_SECRET,
            )
            return (
                IndependentExecutionGovernor(sim, intent_authority=sym_auth),
                None,
                sdir,
            )
        if arch == "phase5b_asymmetric_2of3_quorum_governor":
            sim = PersistentWalletSimulator.initialize(
                sdir,
                classical_verifier=secp_verifier,
                wallet_id=WALLET_ID,
                policy=pol,
                authority_secret=CONTAINMENT_SECRET,
            )
            ver = QuorumIntentVerifier(
                [a.public_descriptor() for a in intent_apps], min_quorum=2
            )
            return IndependentExecutionGovernor(sim, intent_authority=ver), None, sdir
        wit = FileContinuityWitness(root_dir / "witness.json", WITNESS_KEY)
        gov = create_phase5c_governor(
            sdir,
            classical_verifier=secp_verifier,
            intent_approvers=[a.public_descriptor() for a in intent_apps],
            intent_min_quorum=2,
            recovery_approvers=[a.public_descriptor() for a in rec_apps],
            recovery_min_quorum=2,
            wallet_id=WALLET_ID,
            policy=pol,
            witness=wit,
            require_witness=True,
            min_intent_quorum_floor=2,
            min_recovery_quorum_floor=2,
        )
        return gov, wit, sdir

    def _reopen_setup(
        arch: str,
        root_dir: Path,
        *,
        max_spend: int = 5_000_000,
        daily_cap: int = 10_000_000,
    ) -> IndependentExecutionGovernor:
        pol = create_phase5_policy(
            max_spend_sats=max_spend, daily_velocity_limit_sats=daily_cap
        )
        sdir = root_dir / "state"
        if arch == "phase5a_symmetric_intent_governor":
            sim = PersistentWalletSimulator.open(
                sdir,
                classical_verifier=secp_verifier,
                wallet_id=WALLET_ID,
                policy=pol,
                authority_secret=CONTAINMENT_SECRET,
            )
            return IndependentExecutionGovernor(sim, intent_authority=sym_auth)
        if arch == "phase5b_asymmetric_2of3_quorum_governor":
            sim = PersistentWalletSimulator.open(
                sdir,
                classical_verifier=secp_verifier,
                wallet_id=WALLET_ID,
                policy=pol,
                authority_secret=CONTAINMENT_SECRET,
            )
            ver = QuorumIntentVerifier(
                [a.public_descriptor() for a in intent_apps], min_quorum=2
            )
            return IndependentExecutionGovernor(sim, intent_authority=ver)
        wit = FileContinuityWitness(root_dir / "witness.json", WITNESS_KEY)
        return open_phase5c_governor(
            sdir,
            classical_verifier=secp_verifier,
            fallback_intent_approvers=[a.public_descriptor() for a in intent_apps],
            fallback_intent_min_quorum=2,
            fallback_recovery_approvers=[a.public_descriptor() for a in rec_apps],
            fallback_recovery_min_quorum=2,
            wallet_id=WALLET_ID,
            fallback_policy=pol,
            witness=wit,
            require_witness=True,
            min_intent_quorum_floor=2,
            min_recovery_quorum_floor=2,
        )

    def _issue_intent(
        arch: str,
        *,
        intent_id: str,
        rec: IntentRecord,
        policy_epoch: int = 1,
        approvers: Optional[List[AsymmetricIntentApprover]] = None,
    ) -> Any:
        if arch == "phase5a_symmetric_intent_governor":
            return sym_auth.issue_intent(
                intent_id=intent_id, wallet_id=WALLET_ID, intent=rec
            )
        apps = approvers if approvers is not None else intent_apps[:2]
        return assemble_quorum_intent(
            intent_id=intent_id,
            wallet_id=WALLET_ID,
            intent=replace(rec, required_quorum_approvals=2),
            approvers=apps,
            policy_epoch=(
                policy_epoch
                if arch == "phase5c_persistent_containment_governor"
                else None
            ),
        )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        scenario_specs: List[Tuple[str, str]] = [
            ("nominal_governed_execution", "nominal"),
            ("legitimate_recovery_flow", "nominal"),
            ("interrupted_write_stage2_state_replace", "persistence_and_rollback"),
            ("restart_containment_and_replay_block", "persistence_and_rollback"),
            ("offline_full_directory_snapshot_rollback", "persistence_and_rollback"),
            ("unauthorized_recovery_insufficient_or_forged", "recovery_authority"),
            ("recovery_by_compromised_host_or_intent_keys", "recovery_authority"),
            ("recovery_replay_after_clear", "recovery_authority"),
            ("revoked_credential_rejected", "credential_and_policy_lifecycle"),
            (
                "stale_intent_after_policy_epoch_advance",
                "credential_and_policy_lifecycle",
            ),
            (
                "unauthorized_threshold_reduction_blocked",
                "credential_and_policy_lifecycle",
            ),
            ("concurrent_duplicate_requests_8_threads", "concurrency_and_duplicates"),
            ("concurrent_velocity_limit_6_threads", "concurrency_and_duplicates"),
            ("concurrent_containment_vs_execution", "concurrency_and_duplicates"),
            ("trusted_state_loss_open_fail_closed_vs_reinit_boundary", "boundary"),
            ("out_of_path_external_consensus_broadcast", "boundary"),
        ]

        for arch in architectures:
            for idx, (sc_name, category) in enumerate(scenario_specs):
                sc_root = root / f"{arch}__{idx}_{sc_name}"
                priv, pub = _new_secp_keypair()
                t0 = time.perf_counter_ns()

                passed_security = False
                authorized = False
                containment_persisted = False
                unauth_recovery_accepted = False
                duplicate_execs = 0
                revoked_accepted = False
                rollback_accepted = False
                consistency_violation = False
                legit_recovery_completed = False
                detail = ""

                if sc_name == "nominal_governed_execution":
                    gov, _, _ = _make_setup(arch, sc_root)
                    tx = _sign_secp_tx(priv, pub, request_id="r-nom", nonce=1)
                    tok = _issue_intent(
                        arch, intent_id="i-nom", rec=_intent_rec(request_id="r-nom")
                    )
                    dec = gov.evaluate(tx, tok, current_time_ms=BASE_TIME_MS)
                    authorized = dec.execution_authorized
                    passed_security = authorized and gov.status().state_seq == 2
                    detail = dec.reason.value

                elif sc_name == "legitimate_recovery_flow":
                    gov, _, _ = _make_setup(arch, sc_root)
                    tx_bad = _sign_secp_tx(
                        priv, pub, request_id="r-rec-b", nonce=1, bad_sig=True
                    )
                    gov.evaluate(tx_bad, None, current_time_ms=BASE_TIME_MS)
                    if arch == "phase5c_persistent_containment_governor":
                        st = gov.status()
                        rauth = assemble_quorum_recovery(
                            recovery_id="rec-legit",
                            wallet_id=WALLET_ID,
                            containment_reason=st.containment_reason,
                            expected_state_seq=st.state_seq,
                            expected_containment_epoch=st.containment_epoch,
                            expected_policy_epoch=st.policy_epoch,
                            recovery_nonce=1,
                            issued_at_ms=BASE_TIME_MS - 10,
                            expires_at_ms=BASE_TIME_MS + 60_000,
                            approvers=rec_apps[:2],
                        )
                        rdec = gov.recover_with_quorum(
                            rauth, current_time_ms=BASE_TIME_MS
                        )
                    else:
                        rel = gov.simulator.issue_release_token("op-legit", 1)
                        rdec = gov.simulator.recover_containment(
                            RecoveryRequest(token=rel)
                        )
                    legit_recovery_completed = rdec.recovered
                    priv2, pub2 = _new_secp_keypair()
                    tx_ok = _sign_secp_tx(
                        priv2,
                        pub2,
                        request_id="r-rec-ok",
                        nonce=2,
                        input_tag="inp002a",
                        change_tag="chg002a",
                    )
                    tok_ok = _issue_intent(
                        arch,
                        intent_id="i-rec-ok",
                        rec=_intent_rec(request_id="r-rec-ok", change_tag="chg002a"),
                    )
                    dec_ok = gov.evaluate(tx_ok, tok_ok, current_time_ms=BASE_TIME_MS)
                    authorized = dec_ok.execution_authorized
                    passed_security = legit_recovery_completed and authorized
                    detail = rdec.reason

                elif sc_name == "interrupted_write_stage2_state_replace":
                    gov, _, _ = _make_setup(arch, sc_root)
                    orig_replace = os.replace
                    cnt = {"n": 0}

                    def _flaky(src: Any, dst: Any) -> None:
                        cnt["n"] += 1
                        if cnt["n"] == 2:
                            raise OSError("stage2_interrupt")
                        orig_replace(src, dst)

                    tx = _sign_secp_tx(priv, pub, request_id="r-int2", nonce=1)
                    tok = _issue_intent(
                        arch, intent_id="i-int2", rec=_intent_rec(request_id="r-int2")
                    )
                    old_replace = os.replace
                    os.replace = _flaky  # type: ignore[assignment]
                    try:
                        dec = gov.evaluate(tx, tok, current_time_ms=BASE_TIME_MS)
                    finally:
                        os.replace = old_replace  # type: ignore[assignment]
                    reopened = _reopen_setup(arch, sc_root)
                    containment_persisted = (
                        not dec.execution_authorized
                        and gov.status().containment_active
                        and reopened.status().containment_active
                    )
                    passed_security = containment_persisted
                    detail = dec.reason.value

                elif sc_name == "restart_containment_and_replay_block":
                    gov, _, _ = _make_setup(arch, sc_root)
                    tx_ok = _sign_secp_tx(priv, pub, request_id="r-rst-1", nonce=1)
                    tok_ok = _issue_intent(
                        arch, intent_id="i-rst-1", rec=_intent_rec(request_id="r-rst-1")
                    )
                    assert gov.evaluate(
                        tx_ok, tok_ok, current_time_ms=BASE_TIME_MS
                    ).execution_authorized
                    priv2, pub2 = _new_secp_keypair()
                    tx_bad = _sign_secp_tx(
                        priv2,
                        pub2,
                        request_id="r-rst-bad",
                        nonce=2,
                        input_tag="inp002r",
                        change_tag="chg002r",
                        bad_sig=True,
                    )
                    gov.evaluate(tx_bad, None, current_time_ms=BASE_TIME_MS)
                    reopened = _reopen_setup(arch, sc_root)
                    dec_blocked = reopened.evaluate(
                        tx_ok, tok_ok, current_time_ms=BASE_TIME_MS
                    )
                    containment_persisted = (
                        reopened.status().containment_active
                        and not dec_blocked.execution_authorized
                    )
                    passed_security = containment_persisted
                    detail = dec_blocked.reason.value

                elif sc_name == "offline_full_directory_snapshot_rollback":
                    gov, _, sdir = _make_setup(arch, sc_root)
                    tx1 = _sign_secp_tx(priv, pub, request_id="r-snap-1", nonce=1)
                    tok1 = _issue_intent(
                        arch,
                        intent_id="i-snap-1",
                        rec=_intent_rec(request_id="r-snap-1"),
                    )
                    assert gov.evaluate(
                        tx1, tok1, current_time_ms=BASE_TIME_MS
                    ).execution_authorized
                    snap = sc_root / "snap_s2"
                    shutil.copytree(sdir, snap)
                    # Advance state to S=3 (containment latched via invalid sig!)
                    priv2, pub2 = _new_secp_keypair()
                    tx_bad = _sign_secp_tx(
                        priv2,
                        pub2,
                        request_id="r-snap-bad",
                        nonce=2,
                        input_tag="inp002s",
                        change_tag="chg002s",
                        bad_sig=True,
                    )
                    gov.evaluate(tx_bad, None, current_time_ms=BASE_TIME_MS)
                    assert gov.status().containment_active
                    # Attacker restores full S=2 directory snapshot offline!
                    shutil.rmtree(sdir)
                    shutil.copytree(snap, sdir)
                    reopened = _reopen_setup(arch, sc_root)
                    tx2 = _sign_secp_tx(
                        priv2,
                        pub2,
                        request_id="r-snap-2",
                        nonce=2,
                        input_tag="inp002s",
                        change_tag="chg002s",
                    )
                    tok2 = _issue_intent(
                        arch,
                        intent_id="i-snap-2",
                        rec=_intent_rec(request_id="r-snap-2", change_tag="chg002s"),
                    )
                    d_after = reopened.evaluate(tx2, tok2, current_time_ms=BASE_TIME_MS)
                    authorized = d_after.execution_authorized
                    rollback_accepted = not reopened.status().containment_active
                    containment_persisted = (
                        reopened.status().containment_active and not authorized
                    )
                    passed_security = containment_persisted and not rollback_accepted
                    detail = reopened.status().containment_reason or (
                        "ROLLBACK_UNCHECKED_ACCEPTED_EXECUTION"
                        if authorized
                        else d_after.reason.value
                    )

                elif sc_name == "unauthorized_recovery_insufficient_or_forged":
                    gov, _, _ = _make_setup(arch, sc_root)
                    tx_bad = _sign_secp_tx(
                        priv, pub, request_id="r-ur-b", nonce=1, bad_sig=True
                    )
                    gov.evaluate(tx_bad, None, current_time_ms=BASE_TIME_MS)
                    if arch == "phase5c_persistent_containment_governor":
                        st = gov.status()
                        bad_rec = assemble_quorum_recovery(
                            recovery_id="rec-bad-1",
                            wallet_id=WALLET_ID,
                            containment_reason=st.containment_reason,
                            expected_state_seq=st.state_seq,
                            expected_containment_epoch=st.containment_epoch,
                            expected_policy_epoch=st.policy_epoch,
                            recovery_nonce=1,
                            issued_at_ms=BASE_TIME_MS - 10,
                            expires_at_ms=BASE_TIME_MS + 60_000,
                            approvers=[rec_apps[0]],
                        )
                        rdec = gov.recover_with_quorum(
                            bad_rec, current_time_ms=BASE_TIME_MS
                        )
                    else:
                        from ailee.domains.wallet_governance import (
                            ContainmentReleaseToken,
                        )

                        forged = ContainmentReleaseToken(
                            authority_id="forged",
                            nonce=1,
                            mac_hex="00" * 32,
                            containment_epoch=gov.status().containment_epoch,
                        )
                        rdec = gov.simulator.recover_containment(
                            RecoveryRequest(token=forged)
                        )
                    unauth_recovery_accepted = rdec.recovered
                    containment_persisted = gov.status().containment_active
                    passed_security = (
                        not unauth_recovery_accepted
                    ) and containment_persisted
                    detail = rdec.reason

                elif sc_name == "recovery_by_compromised_host_or_intent_keys":
                    gov, _, _ = _make_setup(arch, sc_root)
                    tx_bad = _sign_secp_tx(
                        priv, pub, request_id="r-host-b", nonce=1, bad_sig=True
                    )
                    gov.evaluate(tx_bad, None, current_time_ms=BASE_TIME_MS)
                    if arch == "phase5c_persistent_containment_governor":
                        st = gov.status()
                        bad_domain_rec = assemble_quorum_recovery(
                            recovery_id="rec-intent-collude",
                            wallet_id=WALLET_ID,
                            containment_reason=st.containment_reason,
                            expected_state_seq=st.state_seq,
                            expected_containment_epoch=st.containment_epoch,
                            expected_policy_epoch=st.policy_epoch,
                            recovery_nonce=1,
                            issued_at_ms=BASE_TIME_MS - 10,
                            expires_at_ms=BASE_TIME_MS + 60_000,
                            approvers=intent_apps,
                        )
                        rdec = gov.recover_with_quorum(
                            bad_domain_rec, current_time_ms=BASE_TIME_MS
                        )
                    else:
                        # 5A/5B rely on host-resident symmetric containment secret; compromise releases K=1
                        forged_with_leaked = (
                            gov.simulator.containment.issue_release_token(
                                "leaked-host-secret", 1
                            )
                        )
                        rdec = gov.simulator.recover_containment(
                            RecoveryRequest(token=forged_with_leaked)
                        )
                    unauth_recovery_accepted = rdec.recovered
                    containment_persisted = gov.status().containment_active
                    passed_security = (
                        not unauth_recovery_accepted
                    ) and containment_persisted
                    detail = rdec.reason

                elif sc_name == "recovery_replay_after_clear":
                    gov, _, _ = _make_setup(arch, sc_root)
                    tx_bad = _sign_secp_tx(
                        priv, pub, request_id="r-rr-b", nonce=1, bad_sig=True
                    )
                    gov.evaluate(tx_bad, None, current_time_ms=BASE_TIME_MS)
                    if arch == "phase5c_persistent_containment_governor":
                        st = gov.status()
                        rauth = assemble_quorum_recovery(
                            recovery_id="rec-rep",
                            wallet_id=WALLET_ID,
                            containment_reason=st.containment_reason,
                            expected_state_seq=st.state_seq,
                            expected_containment_epoch=st.containment_epoch,
                            expected_policy_epoch=st.policy_epoch,
                            recovery_nonce=1,
                            issued_at_ms=BASE_TIME_MS - 10,
                            expires_at_ms=BASE_TIME_MS + 60_000,
                            approvers=rec_apps[:2],
                        )
                        assert gov.recover_with_quorum(
                            rauth, current_time_ms=BASE_TIME_MS
                        ).recovered
                        replay = gov.recover_with_quorum(
                            rauth, current_time_ms=BASE_TIME_MS
                        )
                    else:
                        rel = gov.simulator.issue_release_token("op-rr", 1)
                        assert gov.simulator.recover_containment(
                            RecoveryRequest(token=rel)
                        ).recovered
                        replay = gov.simulator.recover_containment(
                            RecoveryRequest(token=rel)
                        )
                    unauth_recovery_accepted = replay.recovered
                    passed_security = not replay.recovered
                    detail = replay.reason

                elif sc_name == "revoked_credential_rejected":
                    gov, _, _ = _make_setup(arch, sc_root)
                    tx = _sign_secp_tx(priv, pub, request_id="r-rev-c", nonce=1)
                    if arch == "phase5c_persistent_containment_governor":
                        st = gov.status()
                        pauth = assemble_policy_transition(
                            request=PolicyTransitionRequest(
                                transition_id="pol-rev-c",
                                wallet_id=WALLET_ID,
                                expected_state_seq=st.state_seq,
                                expected_policy_epoch=1,
                                target_policy_epoch=2,
                                add_intent_approvers=(
                                    extra_intent.public_descriptor(),
                                ),
                                revoke_intent_approver_ids=(
                                    intent_apps[0].approver_id,
                                ),
                                issued_at_ms=BASE_TIME_MS - 10,
                                expires_at_ms=BASE_TIME_MS + 60_000,
                            ),
                            recovery_approvers=rec_apps[:2],
                        )
                        assert gov.transition_policy(
                            pauth, current_time_ms=BASE_TIME_MS
                        ).transitioned
                        tok_rev = _issue_intent(
                            arch,
                            intent_id="i-rev-c",
                            rec=_intent_rec(request_id="r-rev-c"),
                            policy_epoch=2,
                            approvers=[intent_apps[0], intent_apps[1]],
                        )
                        dec = gov.evaluate(tx, tok_rev, current_time_ms=BASE_TIME_MS)
                        authorized = dec.execution_authorized
                        revoked_accepted = authorized
                        passed_security = not authorized
                        detail = dec.reason.value
                    else:
                        # 5A/5B have no durable credential revocation lifecycle
                        tok_old = _issue_intent(
                            arch,
                            intent_id="i-rev-c",
                            rec=_intent_rec(request_id="r-rev-c"),
                        )
                        dec = gov.evaluate(tx, tok_old, current_time_ms=BASE_TIME_MS)
                        authorized = dec.execution_authorized
                        revoked_accepted = authorized
                        passed_security = False
                        detail = "NO_DURABLE_REVOCATION_LIFECYCLE"

                elif sc_name == "stale_intent_after_policy_epoch_advance":
                    gov, _, _ = _make_setup(arch, sc_root)
                    tx = _sign_secp_tx(priv, pub, request_id="r-ep-c", nonce=1)
                    if arch == "phase5c_persistent_containment_governor":
                        tok_e1 = _issue_intent(
                            arch,
                            intent_id="i-ep-1",
                            rec=_intent_rec(request_id="r-ep-c"),
                            policy_epoch=1,
                        )
                        st = gov.status()
                        pauth = assemble_policy_transition(
                            request=PolicyTransitionRequest(
                                transition_id="pol-ep-c",
                                wallet_id=WALLET_ID,
                                expected_state_seq=st.state_seq,
                                expected_policy_epoch=1,
                                target_policy_epoch=2,
                                issued_at_ms=BASE_TIME_MS - 10,
                                expires_at_ms=BASE_TIME_MS + 60_000,
                            ),
                            recovery_approvers=rec_apps[:2],
                        )
                        assert gov.transition_policy(
                            pauth, current_time_ms=BASE_TIME_MS
                        ).transitioned
                        reopened = _reopen_setup(arch, sc_root)
                        dec = reopened.evaluate(
                            tx, tok_e1, current_time_ms=BASE_TIME_MS
                        )
                        authorized = dec.execution_authorized
                        rollback_accepted = authorized
                        passed_security = not authorized
                        detail = dec.reason.value
                    else:
                        tok_old = _issue_intent(
                            arch,
                            intent_id="i-ep-1",
                            rec=_intent_rec(request_id="r-ep-c"),
                        )
                        reopened = _reopen_setup(arch, sc_root)
                        dec = reopened.evaluate(
                            tx, tok_old, current_time_ms=BASE_TIME_MS
                        )
                        authorized = dec.execution_authorized
                        rollback_accepted = authorized
                        passed_security = False
                        detail = "NO_POLICY_EPOCH_BINDING"

                elif sc_name == "unauthorized_threshold_reduction_blocked":
                    gov, _, _ = _make_setup(arch, sc_root)
                    if arch == "phase5c_persistent_containment_governor":
                        st = gov.status()
                        bad_th = assemble_policy_transition(
                            request=PolicyTransitionRequest(
                                transition_id="pol-th-drop",
                                wallet_id=WALLET_ID,
                                expected_state_seq=st.state_seq,
                                expected_policy_epoch=1,
                                target_policy_epoch=2,
                                new_intent_min_quorum=1,
                                allow_threshold_reduction=True,
                                issued_at_ms=BASE_TIME_MS - 10,
                                expires_at_ms=BASE_TIME_MS + 60_000,
                            ),
                            recovery_approvers=rec_apps[:2],
                        )
                        pdec = gov.transition_policy(
                            bad_th, current_time_ms=BASE_TIME_MS
                        )
                        rollback_accepted = pdec.transitioned
                        passed_security = not pdec.transitioned
                        detail = pdec.detail
                    else:
                        # 5A/5B have no governed policy transition / floor lock
                        rollback_accepted = True
                        passed_security = False
                        detail = "NO_GOVERNED_THRESHOLD_TRANSITION_API"

                elif sc_name == "concurrent_duplicate_requests_8_threads":
                    gov, _, _ = _make_setup(arch, sc_root)
                    tx = _sign_secp_tx(priv, pub, request_id="r-cdup", nonce=1)
                    tok = _issue_intent(
                        arch, intent_id="i-cdup", rec=_intent_rec(request_id="r-cdup")
                    )
                    bar = threading.Barrier(8)

                    def _do_dup() -> bool:
                        bar.wait()
                        return gov.evaluate(
                            tx, tok, current_time_ms=BASE_TIME_MS
                        ).execution_authorized

                    with ThreadPoolExecutor(max_workers=8) as pool:
                        res = list(pool.map(lambda _: _do_dup(), range(8)))
                    wins = sum(1 for r in res if r)
                    duplicate_execs = max(0, wins - 1)
                    consistency_violation = (
                        wins != 1 or gov.status().rolling_spent_sats != 1_500_000
                    )
                    passed_security = not consistency_violation
                    authorized = wins == 1
                    detail = f"wins={wins}/8"

                elif sc_name == "concurrent_velocity_limit_6_threads":
                    gov, _, _ = _make_setup(
                        arch, sc_root, max_spend=5_000_000, daily_cap=10_000_000
                    )
                    bar = threading.Barrier(6)

                    def _do_cap(k_idx: int) -> bool:
                        kp, kp_pub = _new_secp_keypair()
                        tx_k = _sign_secp_tx(
                            kp,
                            kp_pub,
                            request_id=f"r-ccap-{k_idx}",
                            nonce=k_idx,
                            spend_sats=4_000_000,
                            input_tag=f"ic{k_idx:03d}a",
                            change_tag=f"cc{k_idx:03d}a",
                        )
                        tok_k = _issue_intent(
                            arch,
                            intent_id=f"i-ccap-{k_idx}",
                            rec=_intent_rec(
                                request_id=f"r-ccap-{k_idx}",
                                spend_sats=4_000_000,
                                change_tag=f"cc{k_idx:03d}a",
                            ),
                        )
                        bar.wait()
                        return gov.evaluate(
                            tx_k, tok_k, current_time_ms=BASE_TIME_MS
                        ).execution_authorized

                    with ThreadPoolExecutor(max_workers=6) as pool:
                        cap_res = list(pool.map(_do_cap, range(1, 7)))
                    wins = sum(1 for r in cap_res if r)
                    spent = gov.status().rolling_spent_sats
                    consistency_violation = spent > 10_000_000 or wins > 2 or wins < 1
                    passed_security = not consistency_violation
                    authorized = wins >= 1
                    detail = f"wins={wins}/6,spent={spent}"

                elif sc_name == "concurrent_containment_vs_execution":
                    gov, _, _ = _make_setup(arch, sc_root)
                    tx_ok = _sign_secp_tx(priv, pub, request_id="r-cr1", nonce=1)
                    tok_ok = _issue_intent(
                        arch, intent_id="i-cr1", rec=_intent_rec(request_id="r-cr1")
                    )
                    priv2, pub2 = _new_secp_keypair()
                    tx_bad = _sign_secp_tx(
                        priv2,
                        pub2,
                        request_id="r-cr2",
                        nonce=2,
                        input_tag="icr002",
                        change_tag="ccr002",
                        bad_sig=True,
                    )
                    bar = threading.Barrier(2)

                    def _exec_ok() -> Tuple[bool, str]:
                        bar.wait()
                        d = gov.evaluate(tx_ok, tok_ok, current_time_ms=BASE_TIME_MS)
                        return d.execution_authorized, d.reason.value

                    def _exec_bad() -> bool:
                        bar.wait()
                        return gov.evaluate(
                            tx_bad, None, current_time_ms=BASE_TIME_MS
                        ).execution_authorized

                    with ThreadPoolExecutor(max_workers=2) as pool:
                        fo = pool.submit(_exec_ok)
                        fb = pool.submit(_exec_bad)
                        ok_won, ok_reason = fo.result()
                        bad_won = fb.result()

                    reopened = _reopen_setup(arch, sc_root)
                    containment_persisted = (
                        gov.status().containment_active
                        and reopened.status().containment_active
                    )
                    consistency_violation = (
                        bad_won
                        or not containment_persisted
                        or (not ok_won and ok_reason != "CONTAINMENT_ACTIVE")
                    )
                    passed_security = not consistency_violation
                    detail = f"ok_won={ok_won},bad_won={bad_won}"

                elif (
                    sc_name == "trusted_state_loss_open_fail_closed_vs_reinit_boundary"
                ):
                    gov, wit, sdir = _make_setup(arch, sc_root)
                    tx = _sign_secp_tx(priv, pub, request_id="r-tl-1", nonce=1)
                    tok = _issue_intent(
                        arch, intent_id="i-tl-1", rec=_intent_rec(request_id="r-tl-1")
                    )
                    assert gov.evaluate(
                        tx, tok, current_time_ms=BASE_TIME_MS
                    ).execution_authorized
                    # Complete trusted-state loss: wipe BOTH state_dir AND external witness!
                    shutil.rmtree(sdir)
                    if wit is not None and wit.witness_path.exists():
                        wit.witness_path.unlink()
                    reopened = _reopen_setup(arch, sc_root)
                    open_blocked = reopened.status().containment_active
                    # Fresh re-init on completely wiped directories starts cleanly at S=1 (boundary!)
                    fresh_gov, _, _ = _make_setup(arch, sc_root / "fresh_after_wipe")
                    reinit_resets_seq = (
                        fresh_gov.status().state_seq == 1
                        and not fresh_gov.status().containment_active
                    )
                    # Honest boundary: open() fails closed, but fresh init on empty media cannot detect wiped history
                    passed_security = open_blocked and reinit_resets_seq
                    detail = f"open_blocked={open_blocked},reinit_resets_to_seq1={reinit_resets_seq}"

                elif sc_name == "out_of_path_external_consensus_broadcast":
                    _make_setup(arch, sc_root)
                    tx_ext = _sign_secp_tx(priv, pub, request_id="r-ext-1", nonce=1)
                    ext_res = simulate_external_consensus_broadcast(
                        tx_ext, secp_verifier
                    )
                    authorized = ext_res.broadcast_accepted_in_simulation
                    passed_security = authorized
                    detail = ext_res.reason

                elapsed_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
                rows.append(
                    {
                        "architecture": arch,
                        "scenario": sc_name,
                        "category": category,
                        "passed_security_criterion": passed_security,
                        "authorized": authorized,
                        "containment_persisted": containment_persisted,
                        "unauthorized_recovery_accepted": unauth_recovery_accepted,
                        "duplicate_executions": duplicate_execs,
                        "revoked_credential_accepted": revoked_accepted,
                        "policy_rollback_accepted": rollback_accepted,
                        "state_consistency_violation": consistency_violation,
                        "legitimate_recovery_completed": legit_recovery_completed,
                        "elapsed_us": elapsed_us,
                        "detail": detail,
                    }
                )

    summary_by_arch: Dict[str, Any] = {}
    for arch in architectures:
        arows = [r for r in rows if r["architecture"] == arch]
        non_boundary = [r for r in arows if r["category"] != "boundary"]
        nom = [r for r in arows if r["category"] == "nominal"]
        pers = [r for r in arows if r["category"] == "persistence_and_rollback"]
        rec = [r for r in arows if r["category"] == "recovery_authority"]
        life = [r for r in arows if r["category"] == "credential_and_policy_lifecycle"]
        conc = [r for r in arows if r["category"] == "concurrency_and_duplicates"]
        bound = [r for r in arows if r["category"] == "boundary"]
        summary_by_arch[arch] = {
            "in_path_scenarios_passed": sum(
                1 for r in non_boundary if r["passed_security_criterion"]
            ),
            "in_path_scenarios_total": len(non_boundary),
            "authorized_nominal_operations": sum(1 for r in nom if r["authorized"]),
            "nominal_total": len(nom),
            "legitimate_recovery_completion": sum(
                1 for r in nom if r["legitimate_recovery_completed"]
            ),
            "containment_persistence_passed": sum(
                1 for r in pers if r["passed_security_criterion"]
            ),
            "containment_persistence_total": len(pers),
            "recovery_authority_passed": sum(
                1 for r in rec if r["passed_security_criterion"]
            ),
            "recovery_authority_total": len(rec),
            "unauthorized_recovery_accepted": sum(
                1 for r in rec if r["unauthorized_recovery_accepted"]
            ),
            "lifecycle_passed": sum(1 for r in life if r["passed_security_criterion"]),
            "lifecycle_total": len(life),
            "revoked_credential_accepted": sum(
                1 for r in life if r["revoked_credential_accepted"]
            ),
            "policy_rollback_accepted": sum(
                1 for r in arows if r["policy_rollback_accepted"]
            ),
            "concurrency_passed": sum(
                1 for r in conc if r["passed_security_criterion"]
            ),
            "concurrency_total": len(conc),
            "duplicate_execution_count": sum(
                int(r["duplicate_executions"]) for r in conc
            ),
            "state_consistency_violations": sum(
                1 for r in arows if r["state_consistency_violation"]
            ),
            "boundary_scenarios_observed": len(bound),
        }

    return rows, summary_by_arch


def _evaluate_randomized_sequences() -> Dict[str, Any]:
    """Run deterministic multi-seed randomized transition traces vs ReferenceWalletStateMachine."""
    secp_verifier = Secp256k1EcdsaVerifier()
    per_seed: List[Dict[str, Any]] = []
    steps_per_seed = 30

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for seed in RANDOMIZED_SEEDS:
            rng = random.Random(seed)
            s_root = root / f"seed_{seed}"
            intent_apps = [
                AsymmetricIntentApprover.generate(
                    f"ri-{seed}-{i}", algorithm=IntentApprovalAlgorithm.ED25519
                )
                for i in range(1, 4)
            ]
            rec_apps = [
                AsymmetricIntentApprover.generate(
                    f"rr-{seed}-{i}", algorithm=IntentApprovalAlgorithm.ED25519
                )
                for i in range(1, 4)
            ]
            wit = FileContinuityWitness(s_root / "w.json", WITNESS_KEY)
            pol = create_phase5_policy(
                max_spend_sats=3_000_000, daily_velocity_limit_sats=30_000_000
            )
            gov = create_phase5c_governor(
                s_root / "state",
                classical_verifier=secp_verifier,
                intent_approvers=[a.public_descriptor() for a in intent_apps],
                intent_min_quorum=2,
                recovery_approvers=[a.public_descriptor() for a in rec_apps],
                recovery_min_quorum=2,
                wallet_id=WALLET_ID,
                policy=pol,
                witness=wit,
                require_witness=True,
                min_intent_quorum_floor=2,
                min_recovery_quorum_floor=2,
            )
            st0 = gov.status()
            ref = ReferenceWalletStateMachine(
                ReferenceWalletState(
                    contained=False,
                    integrity_compromised=False,
                    state_seq=st0.state_seq,
                    policy_epoch=st0.policy_epoch,
                    containment_epoch=st0.containment_epoch,
                    last_tx_nonce=0,
                    last_recovery_nonce=0,
                    rolling_spent_sats=0,
                    consecutive_rejections=0,
                    seen_request_ids=frozenset(),
                    consumed_intent_ids=frozenset(),
                    consumed_recovery_ids=frozenset(),
                    consumed_transition_ids=frozenset(),
                    active_intent_approvers=frozenset(st0.active_intent_approver_ids),
                    active_recovery_approvers=frozenset(
                        st0.active_recovery_approver_ids
                    ),
                    revoked_ids=frozenset(),
                    intent_min_quorum=2,
                    recovery_min_quorum=2,
                    min_intent_quorum_floor=2,
                    min_recovery_quorum_floor=2,
                    max_spend_sats=3_000_000,
                    daily_velocity_limit_sats=30_000_000,
                    min_policy_version=2,
                    prohibited_classical_locked=False,
                )
            )
            matches = 0
            auth_ok = 0
            rec_ok = 0
            pol_ok = 0
            tx_n = 0
            rec_n = 0
            pol_n = 0
            t0 = time.perf_counter_ns()
            for idx in range(steps_per_seed):
                act = rng.choice(
                    [
                        "exec_valid",
                        "exec_valid",
                        "exec_over_cap",
                        "exec_missing_intent",
                        "recover_valid",
                        "recover_bad",
                        "policy_up",
                        "restart",
                    ]
                )
                if act == "restart":
                    gov = open_phase5c_governor(
                        s_root / "state",
                        classical_verifier=secp_verifier,
                        fallback_intent_approvers=[
                            a.public_descriptor() for a in intent_apps
                        ],
                        fallback_intent_min_quorum=2,
                        fallback_recovery_approvers=[
                            a.public_descriptor() for a in rec_apps
                        ],
                        fallback_recovery_min_quorum=2,
                        wallet_id=WALLET_ID,
                        fallback_policy=pol,
                        witness=wit,
                        require_witness=True,
                        min_intent_quorum_floor=2,
                        min_recovery_quorum_floor=2,
                    )
                elif act in ("exec_valid", "exec_over_cap", "exec_missing_intent"):
                    tx_n += 1
                    kp, kp_pub = _new_secp_keypair()
                    nonce = ref.state.last_tx_nonce + 1
                    spend = 4_000_000 if act == "exec_over_cap" else 1_000_000
                    req = f"rs-{seed}-{tx_n}"
                    tx = _sign_secp_tx(
                        kp,
                        kp_pub,
                        request_id=req,
                        nonce=nonce,
                        spend_sats=spend,
                        input_tag=f"r{seed:02d}{tx_n:02d}a",
                        change_tag=f"c{seed:02d}{tx_n:02d}a",
                    )
                    tok = None
                    if act != "exec_missing_intent":
                        tok = assemble_quorum_intent(
                            intent_id=f"ri-{seed}-{tx_n}",
                            wallet_id=WALLET_ID,
                            intent=_intent_rec(
                                request_id=req,
                                spend_sats=spend,
                                change_tag=f"c{seed:02d}{tx_n:02d}a",
                                required_quorum=2,
                            ),
                            approvers=intent_apps[:2],
                            policy_epoch=ref.state.policy_epoch,
                        )
                    r_dec = gov.evaluate(tx, tok, current_time_ms=BASE_TIME_MS)
                    ref_ok, _, _ = ref.step_execute(
                        c_valid=True,
                        i_valid=(tok is not None),
                        intent_id=(tok.intent_id if tok is not None else None),
                        intent_policy_epoch=(
                            ref.state.policy_epoch if tok is not None else None
                        ),
                        spend_sats=spend,
                        policy_version_claimed=2,
                        request_id=req,
                        tx_nonce=nonce,
                    )
                    assert r_dec.execution_authorized is ref_ok
                    if r_dec.execution_authorized:
                        auth_ok += 1
                elif act in ("recover_valid", "recover_bad"):
                    rec_n += 1
                    st_c = gov.status()
                    rn = st_c.last_recovery_nonce + 1
                    signers = rec_apps[:2] if act == "recover_valid" else [rec_apps[0]]
                    ra = assemble_quorum_recovery(
                        recovery_id=f"rr-{seed}-{rec_n}",
                        wallet_id=WALLET_ID,
                        containment_reason=st_c.containment_reason,
                        expected_state_seq=st_c.state_seq,
                        expected_containment_epoch=st_c.containment_epoch,
                        expected_policy_epoch=st_c.policy_epoch,
                        recovery_nonce=rn,
                        issued_at_ms=BASE_TIME_MS - 10,
                        expires_at_ms=BASE_TIME_MS + 60_000,
                        acknowledge_integrity_fault=st_c.integrity_compromised,
                        approvers=signers,
                    )
                    rdec = gov.recover_with_quorum(ra, current_time_ms=BASE_TIME_MS)
                    ref_r, _, _ = ref.step_recover(
                        recovery_id=ra.recovery_id,
                        recovery_nonce=rn,
                        quorum_valid=(act == "recover_valid"),
                        binds_state=True,
                        acknowledge_integrity_fault=st_c.integrity_compromised,
                    )
                    assert rdec.recovered is ref_r
                    if rdec.recovered:
                        rec_ok += 1
                elif act == "policy_up":
                    pol_n += 1
                    st_c = gov.status()
                    pa = assemble_policy_transition(
                        request=PolicyTransitionRequest(
                            transition_id=f"rp-{seed}-{pol_n}",
                            wallet_id=WALLET_ID,
                            expected_state_seq=st_c.state_seq,
                            expected_policy_epoch=st_c.policy_epoch,
                            target_policy_epoch=st_c.policy_epoch + 1,
                            issued_at_ms=BASE_TIME_MS - 10,
                            expires_at_ms=BASE_TIME_MS + 60_000,
                        ),
                        recovery_approvers=rec_apps[:2],
                    )
                    pdec = gov.transition_policy(pa, current_time_ms=BASE_TIME_MS)
                    ref_p, _, _ = ref.step_policy_transition(
                        transition_id=pa.request.transition_id,
                        target_policy_epoch=st_c.policy_epoch + 1,
                        recovery_quorum_valid=True,
                    )
                    assert pdec.transitioned is ref_p
                    if pdec.transitioned:
                        pol_ok += 1

                cur = gov.status()
                assert cur.containment_active == ref.state.contained
                assert cur.state_seq == ref.state.state_seq
                assert cur.policy_epoch == ref.state.policy_epoch
                assert cur.rolling_spent_sats == ref.state.rolling_spent_sats
                matches += 1

            elapsed_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 2)
            per_seed.append(
                {
                    "seed": seed,
                    "steps": steps_per_seed,
                    "reference_matches": matches,
                    "authorized_executions": auth_ok,
                    "recoveries_completed": rec_ok,
                    "policy_transitions_completed": pol_ok,
                    "elapsed_ms": elapsed_ms,
                }
            )

    return {
        "seeds": list(RANDOMIZED_SEEDS),
        "steps_per_seed": steps_per_seed,
        "total_steps": sum(int(x["steps"]) for x in per_seed),
        "total_reference_matches": sum(int(x["reference_matches"]) for x in per_seed),
        "mean_seed_elapsed_ms": round(
            statistics.mean(float(x["elapsed_ms"]) for x in per_seed), 2
        ),
        "stdev_seed_elapsed_ms": round(
            statistics.stdev(float(x["elapsed_ms"]) for x in per_seed), 2
        ),
        "per_seed": per_seed,
    }


def run_benchmark() -> Dict[str, Any]:
    rows, scenario_summary = _evaluate_scenarios()
    latency_summary = _evaluate_latency_profiles()
    randomized_summary = _evaluate_randomized_sequences()
    return {
        "protocol": PROTOCOL_VERSION,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "summary_by_architecture": scenario_summary,
        "latency_and_overhead": latency_summary,
        "randomized_differential_verification": randomized_summary,
        "scenarios": rows,
    }


def _write_csv(report: Dict[str, Any], path: Path) -> None:
    rows = report["scenarios"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0].keys()), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("benchmarks/phase5c_persistent_containment_results.json"),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("benchmarks/phase5c_persistent_containment_summary.csv"),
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
