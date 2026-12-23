# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 4C Spike-Resistant Temporal Geometry Benchmark (One Variant Only).

Evaluates ONE single variant: clipping whitened projected step differences
(du_s, dy_s) to training-fitted 99th-percentile bounds before computing the
coupled Kruger-Feeney cross-projection co-movement score.

Pre-registered frozen configuration & tolerances (frozen BEFORE running):
  - Fresh seeds (10): 20261001..20261010 (disjoint from Phase 4B's 20260901..20260910)
  - Same causal 5D inputs and lookback W = 16 across all 4 models
  - Whole-run splits (120 train / 200 cal / 200 unseen nominal / 320 unseen anomaly per seed)
  - Calibration target: 5% run-level false-alarm target on calibration runs (frozen before holdout)
  - Held-out FA comparability tolerance vs comparator:
      |delta Run FAR| <= 2.0 pp (0.02) AND |delta FA Ep / 1k| <= 0.15
  - Non-inferior detection tolerance: delta Detection >= -1.0 pp (-0.01)
  - Earlier-warning win requirement (against BOTH kf_uncoupled_ablation AND temporal_covariance_baseline):
      comparable FA + non-inferior detection + mean censored TTFA faster by >= 2.0 steps
      AND faster on >= 8/10 seeds.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ailee.domains.wallet_governance.temporal_shadow_phase4c import (
    ClippedTemporalShadowBaseline,
    ClippedTemporalShadowConfig,
    ClippedTemporalShadowMonitor,
)
from scripts.phase4b_temporal_geometry_benchmark import (
    CAL_RUN_FA_BUDGET,
    LOOKBACK,
    N_CAL_RUNS,
    N_EVAL_ANOM_RUNS_PER_SCENARIO,
    N_EVAL_NOM_RUNS,
    N_TRAIN_RUNS,
    SCENARIOS,
    SEQ_LEN,
    _calibrate_run_budget_threshold,
    _eval_anomalies,
    _eval_nominal,
    _generate_anomalous_runs,
    _generate_nominal_runs,
    _random_orthonormal_5d,
    _score_runs_vectorized as _score_phase4b_vectorized,
    _summary_stats,
)

PHASE4C_SEEDS = (
    20261001,
    20261002,
    20261003,
    20261004,
    20261005,
    20261006,
    20261007,
    20261008,
    20261009,
    20261010,
)
CLIP_QUANTILE = 0.99

# Pre-registered comparison tolerances (frozen before evaluation)
COMPARABLE_RUN_FAR_TOL = 0.02
COMPARABLE_FA_EP_1K_TOL = 0.15
NON_INFERIOR_DET_TOL = -0.01
MIN_TTFA_GAIN_STEPS = 2.0
MIN_WINNING_SEEDS = 8


def _score_phase4c_vectorized(
    runs: np.ndarray, baseline: ClippedTemporalShadowBaseline
) -> Dict[str, np.ndarray]:
    """Exact vectorized scores matching ClippedTemporalShadowMonitor over (N, T, 5)."""
    scores = _score_phase4b_vectorized(runs, baseline.base)
    n_runs, seq_len, _ = runs.shape
    w = baseline.config.lookback
    u_rows = np.asarray(baseline.base.u_rows, dtype=np.float64)
    v_rows = np.asarray(baseline.base.v_rows, dtype=np.float64)
    inv_sqrt_du = np.asarray(baseline.base.inv_sqrt_cov_du, dtype=np.float64)
    inv_sqrt_dy = np.asarray(baseline.base.inv_sqrt_cov_dy, dtype=np.float64)
    clip_du = np.asarray(baseline.clip_bounds_du, dtype=np.float64)
    clip_dy = np.asarray(baseline.clip_bounds_dy, dtype=np.float64)
    train_cross_c = np.asarray(baseline.train_diff_cross_cov_clipped, dtype=np.float64)

    normals = np.asarray(baseline.base.facet_normals, dtype=np.float64)
    bounds = np.asarray(baseline.base.facet_bounds, dtype=np.float64)
    mean_u = np.asarray(baseline.base.mean_u, dtype=np.float64)
    inv_sqrt_u = np.asarray(baseline.base.inv_sqrt_cov_u, dtype=np.float64)

    u_all = runs @ u_rows.T
    y_all = runs @ v_rows.T
    gauge = np.max(np.abs(y_all @ normals.T) / bounds[None, None, :], axis=2)
    u_w = (u_all - mean_u[None, None, :]) @ inv_sqrt_u.T
    gauge_sq = gauge * gauge
    par_sq = np.sum(u_w * u_w, axis=2)

    def _rolling_mean_1d(arr: np.ndarray, win: int) -> np.ndarray:
        csum = np.cumsum(arr, axis=1)
        out = np.empty_like(arr)
        counts = np.minimum(np.arange(1, seq_len + 1), win)[None, :]
        out[:, :win] = csum[:, :win] / counts[:, :win]
        out[:, win:] = (csum[:, win:] - csum[:, :-win]) / float(win)
        return out

    perp_e = _rolling_mean_1d(gauge_sq, w)
    par_e = _rolling_mean_1d(par_sq, w)

    dx_step = np.diff(runs, axis=1)
    du_white = np.clip((dx_step @ u_rows.T) @ inv_sqrt_du.T, -clip_du, clip_du)
    dy_white = np.clip((dx_step @ v_rows.T) @ inv_sqrt_dy.T, -clip_dy, clip_dy)
    outer_uy_c = np.einsum("nti,ntj->ntij", du_white, dy_white)
    csum_uy_c = np.cumsum(outer_uy_c, axis=1)

    w_diff = w - 1
    couple_shift_c = np.zeros((n_runs, seq_len), dtype=np.float64)
    for t in range(1, seq_len):
        end_idx = t - 1
        start_idx = t - w_diff - 1
        if start_idx < 0:
            n_d = float(end_idx + 1)
            avg_uy_c = csum_uy_c[:, end_idx] / n_d
        else:
            n_d = float(w_diff)
            avg_uy_c = (csum_uy_c[:, end_idx] - csum_uy_c[:, start_idx]) / n_d
        diff_uy_c = avg_uy_c - train_cross_c[None, :, :]
        couple_shift_c[:, t] = np.sum(diff_uy_c * diff_uy_c, axis=(1, 2))

    z_perp = (perp_e - baseline.base.norm_perp[0]) / baseline.base.norm_perp[1]
    z_par = (par_e - baseline.base.norm_par[0]) / baseline.base.norm_par[1]
    z_couple_c = (
        couple_shift_c - baseline.norm_couple_clipped[0]
    ) / baseline.norm_couple_clipped[1]

    return {
        "kf_temporal_coupled_clipped": (z_perp + z_par + z_couple_c) / math.sqrt(3.0),
        "kf_temporal_coupled": scores["kf_temporal_coupled"],
        "kf_uncoupled_ablation": scores["kf_uncoupled_ablation"],
        "temporal_covariance_baseline": scores["temporal_covariance_baseline"],
    }


def _verify_phase4c_parity(
    sample_run: np.ndarray,
    baseline: ClippedTemporalShadowBaseline,
    vec_scores: Dict[str, np.ndarray],
) -> float:
    mon = ClippedTemporalShadowMonitor(baseline)
    obs_list = [mon.observe(sample_run[t].tolist()) for t in range(len(sample_run))]
    max_err = 0.0
    for t, obs in enumerate(obs_list):
        if t >= LOOKBACK - 1:
            max_err = max(
                max_err,
                abs(
                    obs.coupled_clipped_score
                    - float(vec_scores["kf_temporal_coupled_clipped"][0, t])
                ),
                abs(obs.coupled_score - float(vec_scores["kf_temporal_coupled"][0, t])),
                abs(
                    obs.uncoupled_score
                    - float(vec_scores["kf_uncoupled_ablation"][0, t])
                ),
                abs(
                    obs.temporal_cov_score
                    - float(vec_scores["temporal_covariance_baseline"][0, t])
                ),
            )
    return max_err


def _evaluate_comparator_verdict(
    det_diff: List[float],
    ct_diff: List[float],
    run_far_diff: List[float],
    fa_ep_diff: List[float],
) -> Dict[str, Any]:
    mean_det = float(np.mean(det_diff))
    mean_ct = float(np.mean(ct_diff))
    mean_rf = float(np.mean(run_far_diff))
    mean_fa = float(np.mean(fa_ep_diff))
    faster_seeds = sum(1 for v in ct_diff if v < 0.0)

    fa_comparable = (
        abs(mean_rf) <= COMPARABLE_RUN_FAR_TOL
        and abs(mean_fa) <= COMPARABLE_FA_EP_1K_TOL
    )
    non_inferior_det = mean_det >= NON_INFERIOR_DET_TOL
    meaningfully_faster = (
        mean_ct <= -MIN_TTFA_GAIN_STEPS and faster_seeds >= MIN_WINNING_SEEDS
    )

    if not fa_comparable:
        status = "INCONCLUSIVE_FA_TRADEOFF"
    elif non_inferior_det and meaningfully_faster:
        status = "WIN"
    else:
        status = "NEGATIVE"

    return {
        "verdict": status,
        "fa_comparable": fa_comparable,
        "non_inferior_detection": non_inferior_det,
        "faster_warning_achieved": meaningfully_faster,
        "faster_seeds_out_of_10": faster_seeds,
        "delta_detection_pp": {
            k: round(v * 100.0, 4) for k, v in _summary_stats(det_diff).items()
        },
        "delta_censored_ttfa_steps": _summary_stats(ct_diff),
        "delta_heldout_run_far_pp": {
            k: round(v * 100.0, 4) for k, v in _summary_stats(run_far_diff).items()
        },
        "delta_heldout_fa_episodes_per_1k": _summary_stats(fa_ep_diff),
    }


def run_phase4c_benchmark() -> Dict[str, Any]:
    methods = (
        "kf_temporal_coupled_clipped",
        "kf_temporal_coupled",
        "kf_uncoupled_ablation",
        "temporal_covariance_baseline",
    )
    per_seed_records: List[Dict[str, Any]] = []
    max_parity_err = 0.0

    for seed in PHASE4C_SEEDS:
        rng = np.random.default_rng(seed)
        mix = _random_orthonormal_5d(rng)

        train_runs = _generate_nominal_runs(rng, N_TRAIN_RUNS, SEQ_LEN, mix)
        cal_runs = _generate_nominal_runs(rng, N_CAL_RUNS, SEQ_LEN, mix)
        eval_nom_runs = _generate_nominal_runs(rng, N_EVAL_NOM_RUNS, SEQ_LEN, mix)

        cfg = ClippedTemporalShadowConfig(
            lookback=LOOKBACK, clip_quantile=CLIP_QUANTILE
        )
        baseline = ClippedTemporalShadowBaseline.fit_from_training_runs(
            train_runs.tolist(), config=cfg
        )

        # Calibrate static zonotope threshold too purely to generate adaptive evasion sequences
        cal_4b = _score_phase4b_vectorized(cal_runs, baseline.base)
        static_thr = _calibrate_run_budget_threshold(
            cal_4b["static_zonotope_5d"], budget=CAL_RUN_FA_BUDGET
        )

        cal_scores = _score_phase4c_vectorized(cal_runs, baseline)
        thresholds = {
            m: _calibrate_run_budget_threshold(cal_scores[m], budget=CAL_RUN_FA_BUDGET)
            for m in methods
        }

        eval_nom_scores = _score_phase4c_vectorized(eval_nom_runs, baseline)
        max_parity_err = max(
            max_parity_err,
            _verify_phase4c_parity(eval_nom_runs[0], baseline, eval_nom_scores),
        )

        cal_metrics = {m: _eval_nominal(cal_scores[m], thresholds[m]) for m in methods}
        nom_metrics = {
            m: _eval_nominal(eval_nom_scores[m], thresholds[m]) for m in methods
        }

        u_rows = np.asarray(baseline.base.u_rows, dtype=np.float64)
        v_rows = np.asarray(baseline.base.v_rows, dtype=np.float64)
        normals = np.asarray(baseline.base.facet_normals, dtype=np.float64)
        bounds = np.asarray(baseline.base.facet_bounds, dtype=np.float64)

        sc_metrics: Dict[str, Dict[str, Any]] = {}
        for sc in SCENARIOS:
            anom_runs, onsets = _generate_anomalous_runs(
                rng,
                sc,
                N_EVAL_ANOM_RUNS_PER_SCENARIO,
                SEQ_LEN,
                mix,
                u_rows,
                v_rows,
                normals,
                bounds,
                static_thr,
            )
            anom_scores = _score_phase4c_vectorized(anom_runs, baseline)
            sc_metrics[sc] = {
                m: _eval_anomalies(anom_scores[m], onsets, thresholds[m])
                for m in methods
            }

        per_seed_records.append(
            {
                "seed": seed,
                "clip_bounds_du": [round(v, 6) for v in baseline.clip_bounds_du],
                "clip_bounds_dy": [round(v, 6) for v in baseline.clip_bounds_dy],
                "thresholds": {m: round(thresholds[m], 6) for m in methods},
                "calibration_nominal": cal_metrics,
                "unseen_nominal": nom_metrics,
                "scenarios": sc_metrics,
            }
        )

    agg_nominal = {
        m: {
            "calibration_run_far": _summary_stats(
                [
                    rec["calibration_nominal"][m]["nominal_run_far"]
                    for rec in per_seed_records
                ]
            ),
            "calibration_fa_episodes_per_1k": _summary_stats(
                [
                    rec["calibration_nominal"][m]["fa_episodes_per_1k_steps"]
                    for rec in per_seed_records
                ]
            ),
            "nominal_run_far": _summary_stats(
                [
                    rec["unseen_nominal"][m]["nominal_run_far"]
                    for rec in per_seed_records
                ]
            ),
            "fa_episodes_per_1k_steps": _summary_stats(
                [
                    rec["unseen_nominal"][m]["fa_episodes_per_1k_steps"]
                    for rec in per_seed_records
                ]
            ),
            "fa_steps_per_1k_steps": _summary_stats(
                [
                    rec["unseen_nominal"][m]["fa_steps_per_1k_steps"]
                    for rec in per_seed_records
                ]
            ),
        }
        for m in methods
    }

    agg_scenarios: Dict[str, Dict[str, Any]] = {}
    for sc in SCENARIOS:
        agg_scenarios[sc] = {}
        for m in methods:
            runs_m = [rec["scenarios"][sc][m] for rec in per_seed_records]
            agg_scenarios[sc][m] = {
                "detection_rate": _summary_stats([r["detection_rate"] for r in runs_m]),
                "total_misses": int(sum(r["misses"] for r in runs_m)),
                "total_runs": int(sum(r["runs"] for r in runs_m)),
                "ttfa_mean_detected": _summary_stats(
                    [r["ttfa_mean_detected"] for r in runs_m]
                ),
                "censored_ttfa_mean": _summary_stats(
                    [r["censored_ttfa_mean"] for r in runs_m]
                ),
            }

    pooled_models: Dict[str, Any] = {}
    for m in methods:
        det_s = [
            float(
                np.mean([rec["scenarios"][sc][m]["detection_rate"] for sc in SCENARIOS])
            )
            for rec in per_seed_records
        ]
        ct_s = [
            float(
                np.mean(
                    [rec["scenarios"][sc][m]["censored_ttfa_mean"] for sc in SCENARIOS]
                )
            )
            for rec in per_seed_records
        ]
        pooled_models[m] = {
            "detection_rate": _summary_stats(det_s),
            "total_misses": int(
                sum(
                    rec["scenarios"][sc][m]["misses"]
                    for rec in per_seed_records
                    for sc in SCENARIOS
                )
            ),
            "total_runs": int(
                sum(
                    rec["scenarios"][sc][m]["runs"]
                    for rec in per_seed_records
                    for sc in SCENARIOS
                )
            ),
            "censored_ttfa_mean": _summary_stats(ct_s),
        }

    # Paired comparisons: clipped variant minus each baseline
    comparisons: Dict[str, Any] = {}
    clip_det = [
        float(
            np.mean(
                [
                    rec["scenarios"][sc]["kf_temporal_coupled_clipped"][
                        "detection_rate"
                    ]
                    for sc in SCENARIOS
                ]
            )
        )
        for rec in per_seed_records
    ]
    clip_ct = [
        float(
            np.mean(
                [
                    rec["scenarios"][sc]["kf_temporal_coupled_clipped"][
                        "censored_ttfa_mean"
                    ]
                    for sc in SCENARIOS
                ]
            )
        )
        for rec in per_seed_records
    ]
    clip_rf = [
        rec["unseen_nominal"]["kf_temporal_coupled_clipped"]["nominal_run_far"]
        for rec in per_seed_records
    ]
    clip_fa = [
        rec["unseen_nominal"]["kf_temporal_coupled_clipped"]["fa_episodes_per_1k_steps"]
        for rec in per_seed_records
    ]

    for comp in (
        "kf_temporal_coupled",
        "kf_uncoupled_ablation",
        "temporal_covariance_baseline",
    ):
        b_det = [
            float(
                np.mean(
                    [rec["scenarios"][sc][comp]["detection_rate"] for sc in SCENARIOS]
                )
            )
            for rec in per_seed_records
        ]
        b_ct = [
            float(
                np.mean(
                    [
                        rec["scenarios"][sc][comp]["censored_ttfa_mean"]
                        for sc in SCENARIOS
                    ]
                )
            )
            for rec in per_seed_records
        ]
        b_rf = [
            rec["unseen_nominal"][comp]["nominal_run_far"] for rec in per_seed_records
        ]
        b_fa = [
            rec["unseen_nominal"][comp]["fa_episodes_per_1k_steps"]
            for rec in per_seed_records
        ]
        comparisons[f"clipped_minus_{comp}"] = _evaluate_comparator_verdict(
            [c - b for c, b in zip(clip_det, b_det)],
            [c - b for c, b in zip(clip_ct, b_ct)],
            [c - b for c, b in zip(clip_rf, b_rf)],
            [c - b for c, b in zip(clip_fa, b_fa)],
        )

    v_uncoupled = comparisons["clipped_minus_kf_uncoupled_ablation"]["verdict"]
    v_tcov = comparisons["clipped_minus_temporal_covariance_baseline"]["verdict"]
    if v_uncoupled == "WIN" and v_tcov == "WIN":
        overall_verdict = "WIN"
    elif "INCONCLUSIVE_FA_TRADEOFF" in (v_uncoupled, v_tcov):
        overall_verdict = "INCONCLUSIVE_FA_TRADEOFF"
    else:
        overall_verdict = "NEGATIVE"

    return {
        "protocol": "phase4c-clipped-temporal-geometry-shadow/v1",
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "seeds": list(PHASE4C_SEEDS),
            "lookback": LOOKBACK,
            "seq_len": SEQ_LEN,
            "clip_quantile": CLIP_QUANTILE,
            "train_runs_per_seed": N_TRAIN_RUNS,
            "cal_runs_per_seed": N_CAL_RUNS,
            "eval_nominal_runs_per_seed": N_EVAL_NOM_RUNS,
            "eval_anomaly_runs_per_scenario_per_seed": N_EVAL_ANOM_RUNS_PER_SCENARIO,
            "calibration_run_fa_budget": CAL_RUN_FA_BUDGET,
            "tolerances": {
                "comparable_run_far_pp": COMPARABLE_RUN_FAR_TOL * 100.0,
                "comparable_fa_ep_1k": COMPARABLE_FA_EP_1K_TOL,
                "non_inferior_detection_pp": NON_INFERIOR_DET_TOL * 100.0,
                "min_ttfa_gain_steps": MIN_TTFA_GAIN_STEPS,
                "min_winning_seeds": MIN_WINNING_SEEDS,
            },
            "core_monitor_vector_max_abs_diff": max_parity_err,
            "advisory_only": True,
        },
        "overall_verdict": overall_verdict,
        "aggregated_unseen_nominal": agg_nominal,
        "aggregated_scenarios": agg_scenarios,
        "pooled_models": pooled_models,
        "paired_comparisons": comparisons,
        "per_seed": per_seed_records,
    }


def _write_csv(report: Dict[str, Any], path: Path) -> None:
    rows: List[Dict[str, Any]] = []
    for rec in report["per_seed"]:
        seed = rec["seed"]
        for sc, models in rec["scenarios"].items():
            for m, metrics in models.items():
                nom = rec["unseen_nominal"][m]
                rows.append(
                    {
                        "seed": seed,
                        "scenario": sc,
                        "model": m,
                        "detection_rate": round(metrics["detection_rate"], 6),
                        "misses": metrics["misses"],
                        "runs": metrics["runs"],
                        "ttfa_mean_detected": (
                            round(metrics["ttfa_mean_detected"], 4)
                            if not math.isnan(metrics["ttfa_mean_detected"])
                            else "nan"
                        ),
                        "censored_ttfa_mean": round(metrics["censored_ttfa_mean"], 4),
                        "unseen_nominal_run_far": round(nom["nominal_run_far"], 6),
                        "unseen_fa_episodes_per_1k_steps": round(
                            nom["fa_episodes_per_1k_steps"], 6
                        ),
                        "unseen_fa_steps_per_1k_steps": round(
                            nom["fa_steps_per_1k_steps"], 6
                        ),
                    }
                )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_phase4c_benchmark()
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
