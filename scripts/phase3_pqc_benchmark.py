# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 3 Post-Quantum Performance, Governance Overhead & Fault-Injection Benchmark.

Measures:
  1. Standards-based crypto latency, sizes, and peak Python traced memory:
     - ECDSA secp256k1 (classical baseline)
     - ML-DSA-44 / ML-DSA-65 / ML-DSA-87 (NIST FIPS 204)
     - SLH-DSA-SHA2-128f / SLH-DSA-SHA2-128s (NIST FIPS 205 via OpenSSL >= 3.5)
     - ML-KEM-768 / ML-KEM-1024 (NIST FIPS 203 supporting transport)
  2. Decomposition of cryptographic verification vs operational L2 policy vs
     incremental Layer 3 geometric governance vs Layer 4 containment latency.
  3. Migration state machine reliability & fault-injection containment tests.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from ailee.domains.wallet_governance import (
    GeometricWalletObserver,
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
    WalletActionKind,
    WalletCandidateTx,
    WalletGovernancePipeline,
    WalletLedgerState,
    WalletPolicyConfig,
)


def _stats_us(ns_list: List[int]) -> Dict[str, float]:
    us = sorted(v / 1000.0 for v in ns_list)
    p95_idx = min(len(us) - 1, max(0, int(len(us) * 0.95) - 1))
    return {
        "median_us": round(statistics.median(us), 3),
        "p95_us": round(us[p95_idx], 3),
        "mean_us": round(statistics.mean(us), 3),
    }


def _benchmark_primitives() -> Dict[str, Any]:
    msg = hashlib.sha256(b"ailee-pqc-benchmark-tx-commitment").digest()
    results: Dict[str, Any] = {}

    # 1. Classical secp256k1 baseline (N=100)
    kg_ns, sign_ns, ver_ns = [], [], []
    sig_sizes, pk_sizes = [], []
    tracemalloc.start()
    for _ in range(100):
        t0 = time.perf_counter_ns()
        priv = ec.generate_private_key(ec.SECP256K1())
        t1 = time.perf_counter_ns()
        sig = priv.sign(msg, ec.ECDSA(hashes.SHA256()))
        t2 = time.perf_counter_ns()
        priv.public_key().verify(sig, msg, ec.ECDSA(hashes.SHA256()))
        t3 = time.perf_counter_ns()
        kg_ns.append(t1 - t0)
        sign_ns.append(t2 - t1)
        ver_ns.append(t3 - t2)
        sig_sizes.append(len(sig))
        pk_sizes.append(
            len(
                priv.public_key().public_bytes(
                    Encoding.X962, PublicFormat.CompressedPoint
                )
            )
        )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results["ECDSA-secp256k1"] = {
        "standard": "SEC1/ANSI X9.62",
        "backend": "cryptography/OpenSSL",
        "iterations": 100,
        "pubkey_bytes": pk_sizes[0],
        "sig_or_ct_bytes_mean": round(statistics.mean(sig_sizes), 2),
        "keygen": _stats_us(kg_ns),
        "sign_or_encap": _stats_us(sign_ns),
        "verify_or_decap": _stats_us(ver_ns),
        "peak_traced_bytes": peak,
    }

    # 2. ML-DSA-44 / 65 / 87 (NIST FIPS 204, N=50)
    verifier = StandardsPQVerifier()
    for alg in (
        PQSignatureAlgorithm.ML_DSA_44,
        PQSignatureAlgorithm.ML_DSA_65,
        PQSignatureAlgorithm.ML_DSA_87,
    ):
        kg_ns, sign_ns, ver_ns = [], [], []
        tracemalloc.start()
        sig_len = 0
        pk_len = 0
        for _ in range(50):
            t0 = time.perf_counter_ns()
            kp = PQKeyPair(alg)
            t1 = time.perf_counter_ns()
            sig = kp.sign(msg)
            t2 = time.perf_counter_ns()
            ok = verifier.verify(alg.value, msg, kp.public_key_bytes.hex(), sig.hex())
            t3 = time.perf_counter_ns()
            assert ok
            kg_ns.append(t1 - t0)
            sign_ns.append(t2 - t1)
            ver_ns.append(t3 - t2)
            sig_len = len(sig)
            pk_len = len(kp.public_key_bytes)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        results[alg.value] = {
            "standard": "NIST FIPS 204",
            "backend": "cryptography/OpenSSL",
            "iterations": 50,
            "pubkey_bytes": pk_len,
            "sig_or_ct_bytes_mean": sig_len,
            "keygen": _stats_us(kg_ns),
            "sign_or_encap": _stats_us(sign_ns),
            "verify_or_decap": _stats_us(ver_ns),
            "peak_traced_bytes": peak,
        }

    # 3. SLH-DSA-SHA2-128f and 128s (NIST FIPS 205 via OpenSSL CLI subprocess, N=5)
    for alg in (
        PQSignatureAlgorithm.SLH_DSA_SHA2_128F,
        PQSignatureAlgorithm.SLH_DSA_SHA2_128S,
    ):
        kg_ns, sign_ns, ver_ns = [], [], []
        tracemalloc.start()
        sig_len = 0
        pk_len = 0
        for _ in range(5):
            t0 = time.perf_counter_ns()
            kp = PQKeyPair(alg)
            t1 = time.perf_counter_ns()
            sig = kp.sign(msg)
            t2 = time.perf_counter_ns()
            ok = verifier.verify(alg.value, msg, kp.public_key_bytes.hex(), sig.hex())
            t3 = time.perf_counter_ns()
            assert ok
            kg_ns.append(t1 - t0)
            sign_ns.append(t2 - t1)
            ver_ns.append(t3 - t2)
            sig_len = len(sig)
            pk_len = len(kp.public_key_bytes)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        results[alg.value] = {
            "standard": "NIST FIPS 205",
            "backend": "OpenSSL CLI subprocess (includes process spawn overhead)",
            "iterations": 5,
            "pubkey_bytes": pk_len,
            "sig_or_ct_bytes_mean": sig_len,
            "keygen": _stats_us(kg_ns),
            "sign_or_encap": _stats_us(sign_ns),
            "verify_or_decap": _stats_us(ver_ns),
            "peak_traced_bytes": peak,
        }

    # 4. ML-KEM-768 / 1024 (NIST FIPS 203 channel transport, N=50)
    for kem_alg in (MLKEMAlgorithm.ML_KEM_768, MLKEMAlgorithm.ML_KEM_1024):
        kg_ns, enc_ns, dec_ns = [], [], []
        tracemalloc.start()
        ek_len = 0
        ct_len = 0
        for _ in range(50):
            t0 = time.perf_counter_ns()
            ch = MLKEMSupportingChannel(kem_alg)
            t1 = time.perf_counter_ns()
            kem_ct, nonce, aead_ct = ch.seal_for_recipient(
                ch.encapsulation_key_bytes, msg, b"session"
            )
            t2 = time.perf_counter_ns()
            pt = ch.open_sealed(kem_ct, nonce, aead_ct, b"session")
            t3 = time.perf_counter_ns()
            assert pt == msg
            kg_ns.append(t1 - t0)
            enc_ns.append(t2 - t1)
            dec_ns.append(t3 - t2)
            ek_len = len(ch.encapsulation_key_bytes)
            ct_len = len(kem_ct)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        results[kem_alg.value] = {
            "standard": "NIST FIPS 203 (Channel AEAD)",
            "backend": "cryptography/OpenSSL",
            "iterations": 50,
            "pubkey_bytes": ek_len,
            "sig_or_ct_bytes_mean": ct_len,
            "keygen": _stats_us(kg_ns),
            "sign_or_encap": _stats_us(enc_ns),
            "verify_or_decap": _stats_us(dec_ns),
            "peak_traced_bytes": peak,
        }

    return results


def _benchmark_governance_and_migration() -> Dict[str, Any]:
    c_priv = ec.generate_private_key(ec.SECP256K1())
    c_pub = c_priv.public_key().public_bytes(
        Encoding.X962, PublicFormat.CompressedPoint
    )
    pq_key = PQKeyPair(PQSignatureAlgorithm.ML_DSA_65)
    c_ver = Secp256k1EcdsaVerifier()
    pq_ver = StandardsPQVerifier()
    observer = GeometricWalletObserver()
    base_time = 1_780_300_000_000

    draft = WalletCandidateTx(
        request_id="bench-tx",
        network=NetworkMode.REGTEST,
        action_kind=WalletActionKind.MIGRATE_TO_PQ,
        inputs=(
            TxInputSpec(
                "dd" * 32,
                0,
                5_000_000,
                ScriptType.P2WPKH_UNEXPOSED,
                c_pub.hex(),
                "bcrt1qbenchin00000000000000000000000000",
            ),
        ),
        outputs=(
            TxOutputSpec(
                "bcrt1qbenchout0000000000000000000000000",
                4_995_000,
                is_change=False,
                script_type=ScriptType.BIP360_P2MR_SIMULATED,
            ),
        ),
        fee_sats=5_000,
        tx_vbytes=250,
        nonce=1,
        created_at_ms=base_time,
        policy_version_claimed=3,
        classical_pubkey_hex=c_pub.hex(),
        classical_signature_hex="00",
        pq_algorithm=PQSignatureAlgorithm.ML_DSA_65.value,
        pq_pubkey_hex=pq_key.public_key_bytes.hex(),
        pq_signature_hex="00",
    )
    msg = draft.canonical_message_bytes()
    signed_tx = replace(
        draft,
        classical_signature_hex=c_priv.sign(msg, ec.ECDSA(hashes.SHA256())).hex(),
        pq_signature_hex=pq_key.sign(msg).hex(),
    )
    intent = IntentRecord(
        request_id="bench-tx",
        expected_recipient_address="bcrt1qbenchout0000000000000000000000000",
        expected_spend_sats=4_995_000,
        max_fee_sats=10_000,
        owned_change_addresses=(),
        current_time_ms=base_time + 500,
    )

    class _NoOpGeo(GeometricWalletObserver):
        def evaluate(self, state):  # type: ignore[override]
            return True, 0.0, 1

    # Measure 4 pipeline modes (N=100 fresh evaluations)
    configs = {
        "classical_no_geo": (False, _NoOpGeo()),
        "classical_plus_geo": (False, observer),
        "hybrid_mldsa65_no_geo": (True, _NoOpGeo()),
        "hybrid_mldsa65_plus_geo": (True, observer),
    }
    pipeline_lat: Dict[str, Any] = {}
    for label, (req_pq, obs) in configs.items():
        ns_list = []
        policy = WalletPolicyConfig(
            require_pq_hybrid=req_pq,
            enrolled_pq_pubkeys=(
                (pq_key.public_key_bytes.hex(),) if req_pq else ()
            ),
        )
        for i in range(100):
            pipe = WalletGovernancePipeline(
                policy,
                WalletLedgerState(),
                IndependentContainmentGuard(),
                c_ver,
                obs,
                pq_ver if req_pq else None,
            )
            t0 = time.perf_counter_ns()
            dec = pipe.evaluate(signed_tx, intent)
            t1 = time.perf_counter_ns()
            assert dec.execution_authorized
            ns_list.append(t1 - t0)
        pipeline_lat[label] = _stats_us(ns_list)

    # Containment trigger & pre-check enforcement latency (N=200)
    cont = IndependentContainmentGuard()
    cont.trigger("fault_injection_probe")
    cont_pipe = WalletGovernancePipeline(
        WalletPolicyConfig(
            require_pq_hybrid=True,
            enrolled_pq_pubkeys=(pq_key.public_key_bytes.hex(),),
        ),
        WalletLedgerState(),
        cont,
        c_ver,
        observer,
        pq_ver,
    )
    cont_ns = []
    for _ in range(200):
        t0 = time.perf_counter_ns()
        dec = cont_pipe.evaluate(signed_tx, intent)
        t1 = time.perf_counter_ns()
        assert not dec.execution_authorized and dec.layer4_containment_active
        cont_ns.append(t1 - t0)

    # Migration state machine end-to-end cycle & adversarial fault injection reliability
    mig_ns = []
    fault_rejections = 0
    for _ in range(50):
        sm = QuantumMigrationStateMachine(IndependentContainmentGuard())
        nom = (0.05, 0.05, 0.0, 0.1, 0.05)
        steps = (
            MigrationState.EXPOSURE_ASSESSMENT,
            MigrationState.MIGRATION_PREPARATION,
            MigrationState.HYBRID_AUTHORIZATION,
            MigrationState.MIGRATION_VERIFICATION,
            MigrationState.QUANTUM_RESISTANT_CONFIGURATION,
        )
        t0 = time.perf_counter_ns()
        for st in steps:
            dec = sm.transition(
                MigrationTransitionEvidence(
                    target_state=st,
                    classical_sig_valid=True,
                    pq_sig_valid=True,
                    intent_verified=True,
                    environment_clean=True,
                    destination_script=ScriptType.BIP360_P2MR_SIMULATED,
                    pq_keys_registered=True,
                    exposed_utxos_remaining=0,
                    operational_state_5d=nom,
                )
            )
            assert dec.executed
        t1 = time.perf_counter_ns()
        mig_ns.append(t1 - t0)
        # Adversarial rollback injection
        rb = sm.transition(
            MigrationTransitionEvidence(
                target_state=MigrationState.CLASSICAL_OPERATION,
                classical_sig_valid=True,
                pq_sig_valid=True,
                intent_verified=True,
                environment_clean=True,
                destination_script=ScriptType.BIP360_P2MR_SIMULATED,
                pq_keys_registered=True,
                exposed_utxos_remaining=0,
                operational_state_5d=nom,
            )
        )
        if not rb.executed and sm.state is MigrationState.CONTAINMENT:
            fault_rejections += 1

    inc_geo_classical_us = round(
        pipeline_lat["classical_plus_geo"]["median_us"]
        - pipeline_lat["classical_no_geo"]["median_us"],
        3,
    )
    inc_geo_hybrid_us = round(
        pipeline_lat["hybrid_mldsa65_plus_geo"]["median_us"]
        - pipeline_lat["hybrid_mldsa65_no_geo"]["median_us"],
        3,
    )

    return {
        "pipeline_latency": pipeline_lat,
        "incremental_geometric_overhead_us": {
            "over_classical": inc_geo_classical_us,
            "over_hybrid_mldsa65": inc_geo_hybrid_us,
        },
        "containment_enforcement_latency": _stats_us(cont_ns),
        "migration_5step_cycle_latency": _stats_us(mig_ns),
        "migration_rollback_fault_injection_blocked": f"{fault_rejections}/50",
    }


def run_benchmark() -> Dict[str, Any]:
    return {
        "protocol": "phase3-pqc-hybrid-migration-performance/v1",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "consensus_scope_disclaimer": (
            "Measurements reflect local Python/OpenSSL wallet authorization & transport only; "
            "they do not measure or extrapolate Bitcoin Layer-1 block-space scalability."
        ),
        "primitive_benchmarks": _benchmark_primitives(),
        "governance_and_migration_benchmarks": _benchmark_governance_and_migration(),
    }


def _write_csv(report: Dict[str, Any], path: Path) -> None:
    rows = []
    for name, data in report["primitive_benchmarks"].items():
        rows.append(
            {
                "primitive": name,
                "standard": data["standard"],
                "pubkey_bytes": data["pubkey_bytes"],
                "sig_or_ct_bytes": data["sig_or_ct_bytes_mean"],
                "keygen_median_us": data["keygen"]["median_us"],
                "sign_or_encap_median_us": data["sign_or_encap"]["median_us"],
                "verify_or_decap_median_us": data["verify_or_decap"]["median_us"],
                "peak_traced_bytes": data["peak_traced_bytes"],
            }
        )
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args(argv)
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
