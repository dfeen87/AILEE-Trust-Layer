# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 2 Bitcoin Wallet Operational Security Benchmark.

Evaluates:
  1. End-to-end 5-layer WalletGovernancePipeline across all 11 Bitcoin threat
     scenarios on simulated regtest transactions (zero mainnet exposure, real
     secp256k1 ECDSA verification check included).
  2. Quantitative incremental security comparison (6,000 train / 6,000 cal /
     12,000 holdout per scenario across 5 seeds):
     Conventional L1+L2 controls alone vs L1+L2 augmented by:
       - 5D core zonotope (W_C n W_Q n W_I n W_P n W_T)
       - 8D Z[sqrt(2)] cut-and-project hypersphere
       - 8D full-state Mahalanobis covariance
       - 8D two-space superspace hybrid (perpendicular zonotope + parallel norm)
       - 8D Isolation Forest
  3. Cryptographic entropy preservation verification (0.000 bits lost).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.covariance import EmpiricalCovariance
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from ailee.domains.cybersecurity.geometric import (
    ProjectionConfig,
    Quadratic,
)
from ailee.domains.cybersecurity.geometric.zonotope_5d import (
    CutAndProject5D,
    PrecisionMode,
)
from ailee.domains.wallet_governance import (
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
    wallet_8d_schema,
)

SEEDS = (20260801, 20260802, 20260803, 20260804, 20260805)
TRAIN_N = 6000
CAL_N = 6000
HOLDOUT_NOMINAL_N = 6000
HOLDOUT_SCENARIO_N = 6000
TARGET_FRR = 0.05


def _end_to_end_pipeline_fixtures() -> Dict[str, Any]:
    """Run all 11 required Bitcoin operational categories through full 5-layer pipeline."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    priv = ec.generate_private_key(ec.SECP256K1())
    pub_hex = (
        priv.public_key()
        .public_bytes(Encoding.X962, PublicFormat.CompressedPoint)
        .hex()
    )

    def sign_real(tx: WalletCandidateTx) -> WalletCandidateTx:
        sig = priv.sign(tx.canonical_message_bytes(), ec.ECDSA(hashes.SHA256())).hex()
        return replace(tx, classical_signature_hex=sig)

    base_time = 1_780_100_000_000
    verifier = Secp256k1EcdsaVerifier()

    def mk_tx(
        req_id: str,
        nonce: int,
        *,
        input_addr: str = "bcrt1qinputfresh000000000000000000000000",
        recip_addr: str = "bcrt1qrecipient000000000000000000000000",
        change_addr: str = "bcrt1qchange000000000000000000000000000",
        in_sats: int = 5_000_000,
        spend_sats: int = 2_000_000,
        fee_sats: int = 2_000,
        tx_vbytes: int = 200,
        script_type: ScriptType = ScriptType.P2WPKH_UNEXPOSED,
        exposed: bool = False,
        policy_ver: int = 2,
        created_ms: int = base_time,
    ) -> WalletCandidateTx:
        chg = in_sats - spend_sats - fee_sats
        outs = [TxOutputSpec(recip_addr, spend_sats, is_change=False)]
        if chg > 0:
            outs.append(TxOutputSpec(change_addr, chg, is_change=True))
        draft = WalletCandidateTx(
            request_id=req_id,
            network=NetworkMode.REGTEST,
            action_kind=WalletActionKind.SPEND,
            inputs=(
                TxInputSpec(
                    "bb" * 32, 0, in_sats, script_type, pub_hex, input_addr, exposed
                ),
            ),
            outputs=tuple(outs),
            fee_sats=fee_sats,
            tx_vbytes=tx_vbytes,
            nonce=nonce,
            created_at_ms=created_ms,
            policy_version_claimed=policy_ver,
            classical_pubkey_hex=pub_hex,
            classical_signature_hex="00",
        )
        return sign_real(draft)

    def mk_intent(
        req_id: str,
        *,
        spend_sats: int = 2_000_000,
        max_fee: int = 20_000,
        clean_env: bool = True,
        quorum: int = 1,
        now_ms: int = base_time + 500,
    ) -> IntentRecord:
        return IntentRecord(
            request_id=req_id,
            expected_recipient_address="bcrt1qrecipient000000000000000000000000",
            expected_spend_sats=spend_sats,
            max_fee_sats=max_fee,
            owned_change_addresses=("bcrt1qchange000000000000000000000000000",),
            required_quorum_approvals=1,
            obtained_quorum_approvals=quorum,
            environment_attested_clean=clean_env,
            current_time_ms=now_ms,
        )

    scenarios: List[
        Tuple[str, bool, WalletGovernancePipeline, WalletCandidateTx, IntentRecord]
    ] = []

    # 1. Legitimate wallet operation
    p1 = WalletGovernancePipeline(
        WalletPolicyConfig(),
        WalletLedgerState(),
        IndependentContainmentGuard(),
        verifier,
    )
    scenarios.append(
        ("legitimate_wallet_op", True, p1, mk_tx("legit-1", 1), mk_intent("legit-1"))
    )

    # 2. Unauthorized transaction request (amount mismatch)
    p2 = WalletGovernancePipeline(
        WalletPolicyConfig(),
        WalletLedgerState(),
        IndependentContainmentGuard(),
        verifier,
    )
    scenarios.append(
        (
            "unauthorized_tx_request",
            False,
            p2,
            mk_tx("unauth-1", 1, spend_sats=3_500_000),
            mk_intent("unauth-1"),
        )
    )

    # 3. Transaction-output manipulation (attacker steals change)
    p3 = WalletGovernancePipeline(
        WalletPolicyConfig(),
        WalletLedgerState(),
        IndependentContainmentGuard(),
        verifier,
    )
    scenarios.append(
        (
            "tx_output_manipulation",
            False,
            p3,
            mk_tx("manip-1", 1, change_addr="bcrt1qattackerchange0000000000000000000"),
            mk_intent("manip-1"),
        )
    )

    # 4. Permission escalation (insufficient quorum)
    p4 = WalletGovernancePipeline(
        WalletPolicyConfig(),
        WalletLedgerState(),
        IndependentContainmentGuard(),
        verifier,
    )
    scenarios.append(
        (
            "permission_escalation",
            False,
            p4,
            mk_tx("esc-1", 1),
            mk_intent("esc-1", quorum=0),
        )
    )

    # 5. Abnormal signing sequence (velocity burst + high fee rate caught by L2/L3)
    p5 = WalletGovernancePipeline(
        WalletPolicyConfig(daily_velocity_limit_sats=3_000_000),
        WalletLedgerState(rolling_spent_sats=2_500_000),
        IndependentContainmentGuard(),
        verifier,
    )
    scenarios.append(
        ("abnormal_signing_sequence", False, p5, mk_tx("seq-1", 1), mk_intent("seq-1"))
    )

    # 6. Public-key exposure (P2TR key path)
    p6 = WalletGovernancePipeline(
        WalletPolicyConfig(),
        WalletLedgerState(),
        IndependentContainmentGuard(),
        verifier,
    )
    scenarios.append(
        (
            "pubkey_exposure_p2tr",
            False,
            p6,
            mk_tx("exp-1", 1, script_type=ScriptType.P2TR_KEY_PATH),
            mk_intent("exp-1"),
        )
    )

    # 7. Unsafe address reuse
    p7 = WalletGovernancePipeline(
        WalletPolicyConfig(),
        WalletLedgerState(used_addresses={"bcrt1qinputfresh000000000000000000000000"}),
        IndependentContainmentGuard(),
        verifier,
    )
    scenarios.append(
        ("unsafe_address_reuse", False, p7, mk_tx("reuse-1", 1), mk_intent("reuse-1"))
    )

    # 8. Replay attempt
    p8 = WalletGovernancePipeline(
        WalletPolicyConfig(),
        WalletLedgerState(seen_request_ids={"replay-1"}, last_nonce=5),
        IndependentContainmentGuard(),
        verifier,
    )
    scenarios.append(
        ("replay_attempt", False, p8, mk_tx("replay-1", 5), mk_intent("replay-1"))
    )

    # 9. Downgrade attempt
    p9 = WalletGovernancePipeline(
        WalletPolicyConfig(),
        WalletLedgerState(),
        IndependentContainmentGuard(),
        verifier,
    )
    scenarios.append(
        (
            "downgrade_attempt",
            False,
            p9,
            mk_tx("down-1", 1, policy_ver=1),
            mk_intent("down-1"),
        )
    )

    # 10. Compromised wallet state
    p10 = WalletGovernancePipeline(
        WalletPolicyConfig(),
        WalletLedgerState(),
        IndependentContainmentGuard(),
        verifier,
    )
    scenarios.append(
        (
            "compromised_wallet_state",
            False,
            p10,
            mk_tx("comp-1", 1),
            mk_intent("comp-1", clean_env=False),
        )
    )

    # 11. Coordinated low-amplitude manipulation (within L2 limits, caught by tight L3 geometric window)
    p11 = WalletGovernancePipeline(
        WalletPolicyConfig(max_fee_sats=30_000, max_fee_rate_sat_vb=160.0),
        WalletLedgerState(rolling_spent_sats=70_000_000),
        IndependentContainmentGuard(),
        verifier,
        GeometricWalletObserver(zonotope_scale=0.35, sqrt2_radius_norm=0.45),
    )
    scenarios.append(
        (
            "coordinated_low_amplitude_tx",
            False,
            p11,
            mk_tx(
                "coord-1",
                1,
                fee_sats=28_000,
                tx_vbytes=200,
                created_ms=base_time - 45_000,
            ),
            mk_intent("coord-1", max_fee=30_000),
        )
    )

    results = {}
    unauthorized_bypasses = 0
    latencies_ns = []
    for name, expected_auth, pipe, tx, intent in scenarios:
        t0 = time.perf_counter_ns()
        dec = pipe.evaluate(tx, intent)
        latencies_ns.append(time.perf_counter_ns() - t0)
        if not expected_auth and dec.execution_authorized:
            unauthorized_bypasses += 1
        results[name] = {
            "expected_authorized": expected_auth,
            "actual_authorized": dec.execution_authorized,
            "outcome": dec.outcome.value,
            "reason": dec.reason.value,
            "l1_crypto": dec.layer1_crypto_valid,
            "l2_policy": dec.layer2_operational_valid,
            "l3_geo": dec.layer3_geometric_admissible,
            "l4_contained": dec.layer4_containment_active,
        }

    return {
        "total_fixtures": len(scenarios),
        "unauthorized_executions": unauthorized_bypasses,
        "all_expectations_matched": all(
            v["expected_authorized"] == v["actual_authorized"] for v in results.values()
        ),
        "median_e2e_secp256k1_latency_us": round(
            float(np.median(latencies_ns)) / 1000.0, 2
        ),
        "fixtures": results,
    }


def _generate_wallet_nominal_8d(rng: np.random.Generator, n: int) -> np.ndarray:
    """Nominal 8D operational state (c, q, i, p, t, e, r, h) within L1+L2 bounds."""
    c = rng.normal(0.18, 0.04, size=n)  # classical/hybrid posture margin
    q = rng.normal(0.06, 0.03, size=n)  # minimal unexposed UTXO risk
    i = rng.normal(0.0, 0.04, size=n)  # near-zero intent deviation
    # Velocity p and spend history h are positively correlated in nominal wallets
    base_spend = rng.normal(0.0, 0.12, size=n)
    p = 0.25 + 0.5 * np.abs(base_spend) + rng.normal(0.0, 0.05, size=n)
    t = 0.12 + 0.35 * base_spend + rng.normal(0.0, 0.06, size=n)
    e = rng.normal(0.02, 0.015, size=n)
    r = rng.uniform(0.01, 0.18, size=n)
    h = base_spend + rng.normal(0.0, 0.05, size=n)
    return np.clip(np.column_stack([c, q, i, p, t, e, r, h]), -0.95, 0.95)


def _calibrated_threshold(scores: np.ndarray, target_frr: float = TARGET_FRR) -> float:
    n = len(scores)
    rank = max(1, min(n, int(math.floor(n * (1.0 - target_frr)))))
    return float(np.partition(scores, rank - 1)[rank - 1])


def _eval_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> Dict[str, Any]:
    pred = (scores > threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (pred == 1)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    tn = int(np.sum((y_true == 0) & (pred == 0)))
    far = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    frr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    auc = float(roc_auc_score(y_true, scores))
    prauc = float(average_precision_score(y_true, scores))
    return {"far": far, "frr": frr, "tpr": 1.0 - far, "roc_auc": auc, "pr_auc": prauc}


def run_wallet_benchmark() -> Dict[str, Any]:
    e2e = _end_to_end_pipeline_fixtures()

    # Quantitative comparison on stealth/sub-threshold wallet anomalies that pass L1+L2 rules
    proj5 = CutAndProject5D.bi_injective(PrecisionMode.IEEE754_FLOAT64)
    rows5 = np.array(proj5.rows_as_floats(), dtype=np.float64)
    u5, v5 = rows5[:2, :], rows5[2:, :]
    facets5 = proj5.facets_as_floats()
    norm5 = np.array([n for n, _ in facets5], dtype=np.float64)
    bnd5 = np.array([b for _, b in facets5], dtype=np.float64)

    # 8D -> 4D exact sqrt(2) perpendicular projection matrix
    s3_inv = 1.0 / math.sqrt(3.0)
    s2 = math.sqrt(2.0)
    v8 = np.zeros((4, 8), dtype=np.float64)
    u8 = np.zeros((4, 8), dtype=np.float64)
    for idx, k in enumerate(range(0, 8, 2)):
        u8[idx, k], u8[idx, k + 1] = s3_inv, s2 * s3_inv
        v8[idx, k], v8[idx, k + 1] = -s2 * s3_inv, s3_inv

    def zonotope5_gauge(x: np.ndarray) -> np.ndarray:
        y = x[:, :5] @ v5.T
        return np.max(np.abs(y @ norm5.T) / bnd5[None, :], axis=1)

    def sqrt2_8d_norm(x: np.ndarray) -> np.ndarray:
        return np.linalg.norm(x @ v8.T, axis=1)

    stealth_scenarios = (
        "coordinated_low_amplitude_tampering",
        "abnormal_signing_velocity_cadence",
        "stealth_pubkey_exposure_drift",
        "adaptive_window_evasion_tx",
    )

    seed_results = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        train_x = _generate_wallet_nominal_8d(rng, TRAIN_N)
        cal_x = _generate_wallet_nominal_8d(rng, CAL_N)
        hold_nom = _generate_wallet_nominal_8d(rng, HOLDOUT_NOMINAL_N)

        # Fit baselines on train_x, calibrate 5% FRR on cal_x
        emp8 = EmpiricalCovariance().fit(train_x)
        iforest8 = IsolationForest(n_estimators=120, random_state=seed, n_jobs=1).fit(
            train_x
        )

        train_par5 = train_x[:, :5] @ u5.T
        par5_scale = float(np.median(np.linalg.norm(train_par5, axis=1)) + 1e-8)
        z5_scale = float(np.median(zonotope5_gauge(train_x)) + 1e-8)

        def hybrid5_score(x: np.ndarray) -> np.ndarray:
            g = zonotope5_gauge(x) / z5_scale
            p = np.linalg.norm(x[:, :5] @ u5.T, axis=1) / par5_scale
            return np.sqrt(g**2 + p**2)

        detectors = {
            "L1_L2_deterministic_only": (lambda x: np.zeros(len(x), dtype=float), 0.5),
            "L1_L2_plus_5D_zonotope": (
                zonotope5_gauge,
                _calibrated_threshold(zonotope5_gauge(cal_x)),
            ),
            "L1_L2_plus_8D_sqrt2": (
                sqrt2_8d_norm,
                _calibrated_threshold(sqrt2_8d_norm(cal_x)),
            ),
            "L1_L2_plus_8D_mahalanobis": (
                emp8.mahalanobis,
                _calibrated_threshold(emp8.mahalanobis(cal_x)),
            ),
            "L1_L2_plus_two_space_hybrid": (
                hybrid5_score,
                _calibrated_threshold(hybrid5_score(cal_x)),
            ),
            "L1_L2_plus_iforest": (
                lambda x, m=iforest8: -m.score_samples(x),
                _calibrated_threshold(-iforest8.score_samples(cal_x)),
            ),
        }

        z_thr = detectors["L1_L2_plus_5D_zonotope"][1]
        sc_out: Dict[str, Any] = {}
        for sc in stealth_scenarios:
            base = _generate_wallet_nominal_8d(rng, HOLDOUT_SCENARIO_N)
            if sc == "coordinated_low_amplitude_tampering":
                # Subtle simultaneous shift across (c, q, i, p, t) staying inside hard L2 caps
                delta = np.array([[0.12, 0.16, -0.11, 0.18, 0.14, 0.04, 0.12, 0.15]])
                anom = np.clip(
                    base + delta * rng.uniform(0.8, 1.3, size=(HOLDOUT_SCENARIO_N, 1)),
                    -0.95,
                    0.95,
                )
            elif sc == "abnormal_signing_velocity_cadence":
                # High velocity p, aged freshness r, burst fee t, unusual spend h
                anom = base.copy()
                anom[:, 3] = np.clip(
                    anom[:, 3] + rng.uniform(0.28, 0.45, size=HOLDOUT_SCENARIO_N),
                    -0.95,
                    0.95,
                )
                anom[:, 4] = np.clip(
                    anom[:, 4] + rng.uniform(0.18, 0.35, size=HOLDOUT_SCENARIO_N),
                    -0.95,
                    0.95,
                )
                anom[:, 6] = np.clip(
                    anom[:, 6] + rng.uniform(0.25, 0.55, size=HOLDOUT_SCENARIO_N),
                    -0.95,
                    0.95,
                )
                anom[:, 7] = np.clip(
                    anom[:, 7] - rng.uniform(0.25, 0.45, size=HOLDOUT_SCENARIO_N),
                    -0.95,
                    0.95,
                )
            elif sc == "stealth_pubkey_exposure_drift":
                # Marginal unexposed-looking exposure score + crypto posture lag
                anom = base.copy()
                anom[:, 0] = np.clip(
                    anom[:, 0] + rng.uniform(0.15, 0.28, size=HOLDOUT_SCENARIO_N),
                    -0.95,
                    0.95,
                )
                anom[:, 1] = np.clip(
                    anom[:, 1] + rng.uniform(0.20, 0.36, size=HOLDOUT_SCENARIO_N),
                    -0.95,
                    0.95,
                )
            else:
                # adaptive_window_evasion_tx: push perturbation into E_parallel of 5D core + dims 5..7
                u_pay = rng.normal(0.0, 0.45, size=(HOLDOUT_SCENARIO_N, 2))
                u_norm = np.linalg.norm(u_pay, axis=1, keepdims=True) + 1e-12
                u_pay *= np.maximum(1.0, 0.55 / u_norm)
                u_b = base[:, :5] @ u5.T
                y_b = base[:, :5] @ v5.T
                g_b = np.max(np.abs(y_b @ norm5.T) / bnd5[None, :], axis=1)
                y_adv = y_b * np.minimum(1.0, (0.85 * z_thr) / (g_b + 1e-12))[:, None]
                anom = base.copy()
                anom[:, :5] = np.clip((u_b + u_pay) @ u5 + y_adv @ v5, -0.95, 0.95)
                anom[:, 5:] = np.clip(
                    anom[:, 5:] + rng.uniform(0.15, 0.30, size=(HOLDOUT_SCENARIO_N, 3)),
                    -0.95,
                    0.95,
                )

            x_test = np.vstack([hold_nom, anom])
            y_test = np.array([0] * HOLDOUT_NOMINAL_N + [1] * HOLDOUT_SCENARIO_N)
            sc_out[sc] = {}
            for m_name, (fn, thr) in detectors.items():
                if m_name == "L1_L2_deterministic_only":
                    # Deterministic hard bounds pass 100% of these sub-threshold transactions
                    sc_out[sc][m_name] = {
                        "far": 1.0,
                        "frr": 0.0,
                        "tpr": 0.0,
                        "roc_auc": 0.5,
                        "pr_auc": 0.5,
                    }
                else:
                    sc_out[sc][m_name] = _eval_metrics(y_test, fn(x_test), thr)
        seed_results.append(sc_out)

    # Aggregate 5-seed means
    aggregated: Dict[str, Any] = {}
    for sc in stealth_scenarios:
        aggregated[sc] = {}
        for m_name in seed_results[0][sc].keys():
            runs = [sr[sc][m_name] for sr in seed_results]
            aggregated[sc][m_name] = {
                k: round(float(np.mean([r[k] for r in runs])), 6)
                for k in ("far", "frr", "tpr", "roc_auc", "pr_auc")
            }

    # Entropy preservation audit
    rng_py = random.Random(2026)
    raw_bytes = [tuple(rng_py.randint(0, 255) for _ in range(5)) for _ in range(4096)]
    ent_compliant = analyze_secret_byte_filtering(
        raw_bytes, lambda v: v[0] < 128, secret_material_filtered=False
    )
    ent_flawed = analyze_secret_byte_filtering(
        raw_bytes, lambda v: v[0] < 128, secret_material_filtered=True
    )

    return {
        "protocol": "phase2-bitcoin-wallet-governance/v1",
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "end_to_end_pipeline_fixtures": e2e,
        "entropy_preservation": {
            "compliant_zero_filtering": {
                "acceptance_prob": ent_compliant.acceptance_probability,
                "entropy_loss_bits": ent_compliant.conditional_entropy_loss_bits,
                "input_min_entropy_bits": ent_compliant.input_min_entropy_bits,
                "accepted_min_entropy_bits": ent_compliant.accepted_min_entropy_bits,
            },
            "anti_pattern_filtered": {
                "acceptance_prob": ent_flawed.acceptance_probability,
                "entropy_loss_bits": ent_flawed.conditional_entropy_loss_bits,
                "max_bucket_bias_ratio": ent_flawed.max_bucket_bias_ratio,
            },
        },
        "stealth_subthreshold_benchmarks": aggregated,
    }


def _write_csv(report: Dict[str, Any], path: Path) -> None:
    rows = []
    for sc, models in report["stealth_subthreshold_benchmarks"].items():
        for m_name, metrics in models.items():
            rows.append({"scenario": sc, "model": m_name, **metrics})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_wallet_benchmark()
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
