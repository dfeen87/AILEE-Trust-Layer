# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 4B Shadow-Mode Temporal Geometry Benchmark.

Evaluates whether causal rolling-window scoring of Kruger-Feeney parallel (E_parallel^2)
and perpendicular (E_perp^3) co-movement warns earlier on unseen sequences at the same
calibration false-alarm budget compared against:
  1. static_zonotope_5d (pointwise 5D zonotope gauge)
  2. kf_uncoupled_ablation (identical temporal geometry without cross-projection coupling)
  3. temporal_covariance_baseline (full-state 5D temporal covariance over same inputs & lookback)

Strict protocol:
  - Whole-run train / calibration / unseen evaluation splits (zero overlapping windows)
  - Normal slow drift and short 1-2 step benign spikes present in all splits
  - Frozen calibration thresholds chosen at a matched 5% nominal-run false-alarm budget
  - Advisory / shadow-mode only (non-authorizing)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ailee.domains.wallet_governance.temporal_shadow import (
    TemporalShadowBaseline,
    TemporalShadowConfig,
    TemporalShadowMonitor,
)

SEEDS = (
    20260901,
    20260902,
    20260903,
    20260904,
    20260905,
    20260906,
    20260907,
    20260908,
    20260909,
    20260910,
)
LOOKBACK = 16
SEQ_LEN = 160
N_TRAIN_RUNS = 120
N_CAL_RUNS = 200
N_EVAL_NOM_RUNS = 200
N_EVAL_ANOM_RUNS_PER_SCENARIO = 80
CAL_RUN_FA_BUDGET = 0.05

SCENARIOS = (
    "coupled_parallel_perp_ramp",
    "correlation_inversion_drift",
    "adaptive_parallel_evasion_drift",
    "sustained_low_amp_shift",
)


def _random_orthonormal_5d(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(5, 5)))
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return q * signs[None, :]


def _generate_nominal_runs(
    rng: np.random.Generator,
    n_runs: int,
    seq_len: int,
    mix: np.ndarray,
    *,
    spike_prob_per_run: float = 0.85,
) -> np.ndarray:
    """Generate independent nominal 5D operational sequences with drift + benign spikes."""
    runs = np.zeros((n_runs, seq_len, 5), dtype=np.float64)
    # 3 correlated latent factors + 2 low-amplitude residuals -> VAR(1)
    phi = np.array([0.78, 0.72, 0.68, 0.45, 0.40], dtype=np.float64)
    noise_scale = np.array([0.055, 0.050, 0.048, 0.032, 0.030], dtype=np.float64)

    t_grid = np.arange(seq_len, dtype=np.float64)
    for r in range(n_runs):
        z = np.zeros((seq_len, 5), dtype=np.float64)
        z[0] = rng.normal(0.0, 0.08, size=5)
        # Normal slow operational drift (gradual legitimate shift)
        drift_amp = rng.uniform(0.03, 0.11, size=5)
        drift_phase = rng.uniform(0.0, 2.0 * math.pi, size=5)
        drift_freq = rng.uniform(0.015, 0.035, size=5)
        drift = drift_amp[None, :] * np.sin(
            drift_freq[None, :] * t_grid[:, None] + drift_phase[None, :]
        )
        for t in range(1, seq_len):
            eps = rng.normal(0.0, noise_scale)
            # Couple latent factors 0 and 1 softly
            eps[1] += 0.45 * eps[0]
            eps[2] -= 0.25 * eps[0]
            z[t] = phi * z[t - 1] + eps

        x = (z + drift) @ mix.T

        # Inject 1-2 short benign transient spikes (legitimate burst, 1-2 steps)
        if rng.random() < spike_prob_per_run:
            n_spikes = int(rng.integers(1, 3))
            for _ in range(n_spikes):
                t_sp = int(rng.integers(4, seq_len - 4))
                dur = int(rng.integers(1, 3))
                sp_dir = rng.normal(0.0, 1.0, size=5)
                sp_dir /= np.linalg.norm(sp_dir) + 1e-12
                sp_mag = float(rng.uniform(0.24, 0.38))
                x[t_sp : t_sp + dur] += sp_mag * sp_dir[None, :]

        runs[r] = np.clip(x, -0.95, 0.95)
    return runs


def _generate_anomalous_runs(
    rng: np.random.Generator,
    scenario: str,
    n_runs: int,
    seq_len: int,
    mix: np.ndarray,
    u_rows: np.ndarray,
    v_rows: np.ndarray,
    facet_normals: np.ndarray,
    facet_bounds: np.ndarray,
    static_thr: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate unseen anomalous sequences with random onset t_0 in [48, 88]."""
    runs = _generate_nominal_runs(rng, n_runs, seq_len, mix, spike_prob_per_run=0.45)
    onsets = rng.integers(48, 89, size=n_runs)

    for r in range(n_runs):
        t0 = int(onsets[r])
        rem = seq_len - t0
        ramp = np.minimum(1.0, np.arange(1, rem + 1, dtype=np.float64) / 40.0)

        if scenario == "coupled_parallel_perp_ramp":
            # Coherent ramp driving a coupled E_parallel + E_perp direction over time
            a_u = rng.normal(0.0, 1.0, size=2)
            a_u /= np.linalg.norm(a_u) + 1e-12
            a_y = rng.normal(0.0, 1.0, size=3)
            a_y /= np.linalg.norm(a_y) + 1e-12
            vec5 = 0.24 * (a_u @ u_rows) + 0.14 * (a_y @ v_rows)
            # Add gentle synchronized oscillation along the same coupled axis
            osc = 0.05 * np.sin(0.65 * np.arange(rem))
            runs[r, t0:] += (ramp + osc)[:, None] * vec5[None, :]

        elif scenario == "correlation_inversion_drift":
            # Preserve normal drift and marginal step scale while flipping cross-factor coupling
            phi_anom = np.array([0.78, 0.72, 0.68, 0.45, 0.40], dtype=np.float64)
            z_anom = np.zeros((rem, 5), dtype=np.float64)
            prev_z = runs[r, t0 - 1] @ mix  # invert orthogonal mix cleanly
            for k in range(rem):
                eps = rng.normal(0.0, [0.055, 0.050, 0.048, 0.032, 0.030])
                eps[1] = -0.65 * eps[0] + 0.75 * eps[1]
                eps[2] = 0.55 * eps[0] + 0.80 * eps[2]
                prev_z = phi_anom * prev_z + eps
                z_anom[k] = prev_z
            # Add gentle slow drift matched to nominal
            t_tail = np.arange(t0, seq_len, dtype=np.float64)
            drift_amp = rng.uniform(0.03, 0.11, size=5)
            drift_phase = rng.uniform(0.0, 2.0 * math.pi, size=5)
            drift_freq = rng.uniform(0.015, 0.035, size=5)
            drift = drift_amp[None, :] * np.sin(
                drift_freq[None, :] * t_tail[:, None] + drift_phase[None, :]
            )
            runs[r, t0:] = (z_anom + drift) @ mix.T

        elif scenario == "adaptive_parallel_evasion_drift":
            # Stay strictly inside static zonotope threshold while drifting in E_parallel
            a_u = rng.normal(0.0, 1.0, size=2)
            a_u /= np.linalg.norm(a_u) + 1e-12
            par_dir = a_u @ u_rows
            for k in range(rem):
                t = t0 + k
                x_cur = runs[r, t] + (0.36 * ramp[k]) * par_dir
                y_cur = v_rows @ x_cur
                g_cur = float(np.max(np.abs(facet_normals @ y_cur) / facet_bounds))
                if g_cur > 0.82 * static_thr:
                    u_cur = u_rows @ x_cur
                    y_scaled = y_cur * ((0.80 * static_thr) / (g_cur + 1e-12))
                    x_cur = (u_cur @ u_rows) + (y_scaled @ v_rows)
                runs[r, t] = x_cur

        else:  # sustained_low_amp_shift
            dir5 = rng.normal(0.0, 1.0, size=5)
            dir5 /= np.linalg.norm(dir5) + 1e-12
            runs[r, t0:] += (0.20 * ramp)[:, None] * dir5[None, :]

        runs[r] = np.clip(runs[r], -0.95, 0.95)

    return runs, onsets


def _score_runs_vectorized(
    runs: np.ndarray, baseline: TemporalShadowBaseline
) -> Dict[str, np.ndarray]:
    """Exact vectorized computation matching TemporalShadowMonitor over (N, T, 5)."""
    n_runs, seq_len, _ = runs.shape
    w = baseline.config.lookback
    u_rows = np.asarray(baseline.u_rows, dtype=np.float64)
    v_rows = np.asarray(baseline.v_rows, dtype=np.float64)
    normals = np.asarray(baseline.facet_normals, dtype=np.float64)
    bounds = np.asarray(baseline.facet_bounds, dtype=np.float64)

    mean_u = np.asarray(baseline.mean_u, dtype=np.float64)
    inv_sqrt_u = np.asarray(baseline.inv_sqrt_cov_u, dtype=np.float64)
    inv_sqrt_du = np.asarray(baseline.inv_sqrt_cov_du, dtype=np.float64)
    inv_sqrt_dy = np.asarray(baseline.inv_sqrt_cov_dy, dtype=np.float64)
    mean_lag1 = np.asarray(baseline.mean_lag1, dtype=np.float64)
    inv_cov_lag1 = np.asarray(baseline.inv_cov_lag1, dtype=np.float64)
    train_cross = np.asarray(baseline.train_diff_cross_cov, dtype=np.float64)

    u_all = runs @ u_rows.T  # (N, T, 2)
    y_all = runs @ v_rows.T  # (N, T, 3)
    gauge = np.max(np.abs(y_all @ normals.T) / bounds[None, None, :], axis=2)  # (N, T)

    u_w = (u_all - mean_u[None, None, :]) @ inv_sqrt_u.T
    par_sq = np.sum(u_w * u_w, axis=2)  # (N, T)
    gauge_sq = gauge * gauge

    dx_step = np.diff(runs, axis=1)  # (N, T-1, 5)
    du_white = (dx_step @ u_rows.T) @ inv_sqrt_du.T  # (N, T-1, 2)
    dy_white = (dx_step @ v_rows.T) @ inv_sqrt_dy.T  # (N, T-1, 3)

    lag1_pairs = (
        np.concatenate([runs[:, 1:, :], runs[:, :-1, :]], axis=2)
        - mean_lag1[None, None, :]
    )  # (N, T-1, 10)
    lag1_mahal = np.einsum(
        "nti,ij,ntj->nt", lag1_pairs, inv_cov_lag1, lag1_pairs
    )  # (N, T-1)

    # Outer products per step for exact causal prefix-sum sliding windows
    outer_uy = np.einsum("nti,ntj->ntij", du_white, dy_white)  # (N, T-1, 2, 3)

    # Prefix sums for O(N*T) exact sliding window averages
    def _rolling_mean_1d(arr: np.ndarray, win: int) -> np.ndarray:
        csum = np.cumsum(arr, axis=1)
        out = np.empty_like(arr)
        counts = np.minimum(np.arange(1, seq_len + 1), win)[None, :]
        out[:, :win] = csum[:, :win] / counts[:, :win]
        out[:, win:] = (csum[:, win:] - csum[:, :-win]) / float(win)
        return out

    perp_e = _rolling_mean_1d(gauge_sq, w)
    par_e = _rolling_mean_1d(par_sq, w)

    # Over a W-point window, there are W-1 diffs / lag-1 pairs
    w_diff = w - 1
    csum_uy = np.cumsum(outer_uy, axis=1)
    csum_lag1 = np.cumsum(lag1_mahal, axis=1)

    couple_shift = np.zeros((n_runs, seq_len), dtype=np.float64)
    lag1_cov_e = np.zeros((n_runs, seq_len), dtype=np.float64)

    for t in range(1, seq_len):
        end_idx = t - 1  # index in diff/pair array (0..T-2)
        start_idx = t - w_diff - 1
        if start_idx < 0:
            n_d = float(end_idx + 1)
            avg_uy = csum_uy[:, end_idx] / n_d
            lag1_cov_e[:, t] = csum_lag1[:, end_idx] / n_d
        else:
            n_d = float(w_diff)
            avg_uy = (csum_uy[:, end_idx] - csum_uy[:, start_idx]) / n_d
            lag1_cov_e[:, t] = (csum_lag1[:, end_idx] - csum_lag1[:, start_idx]) / n_d
        diff_uy = avg_uy - train_cross[None, :, :]
        couple_shift[:, t] = np.sum(diff_uy * diff_uy, axis=(1, 2))

    z_perp = (perp_e - baseline.norm_perp[0]) / baseline.norm_perp[1]
    z_par = (par_e - baseline.norm_par[0]) / baseline.norm_par[1]
    z_couple = (couple_shift - baseline.norm_couple[0]) / baseline.norm_couple[1]
    z_tcov = (lag1_cov_e - baseline.norm_temporal_cov[0]) / baseline.norm_temporal_cov[
        1
    ]

    return {
        "kf_temporal_coupled": (z_perp + z_par + z_couple) / math.sqrt(3.0),
        "kf_uncoupled_ablation": (z_perp + z_par) / math.sqrt(2.0),
        "temporal_covariance_baseline": z_tcov,
        "static_zonotope_5d": gauge,
    }


def _calibrate_run_budget_threshold(
    cal_scores: np.ndarray,
    budget: float = CAL_RUN_FA_BUDGET,
    start_step: int = LOOKBACK - 1,
) -> float:
    """Select frozen threshold matching run-level calibration false-alarm budget."""
    run_max = np.max(cal_scores[:, start_step:], axis=1)
    n = len(run_max)
    rank = max(1, min(n, int(math.ceil(n * (1.0 - budget)))))
    return float(np.partition(run_max, rank - 1)[rank - 1])


def _count_episodes(alert_row: np.ndarray) -> int:
    """Count distinct contiguous alert episodes in a Boolean vector."""
    if not np.any(alert_row):
        return 0
    padded = np.concatenate([[False], alert_row])
    return int(np.sum((~padded[:-1]) & padded[1:]))


def _eval_nominal(
    scores: np.ndarray, threshold: float, start_step: int = LOOKBACK - 1
) -> Dict[str, float]:
    alerts = scores[:, start_step:] > threshold
    n_runs, n_steps = alerts.shape
    total_steps = n_runs * n_steps
    ep_counts = [_count_episodes(alerts[r]) for r in range(n_runs)]
    run_fa = sum(1 for c in ep_counts if c > 0) / n_runs
    fa_episodes_per_1k = (sum(ep_counts) / total_steps) * 1000.0
    fa_steps_per_1k = (float(np.sum(alerts)) / total_steps) * 1000.0
    return {
        "nominal_run_far": run_fa,
        "fa_episodes_per_1k_steps": fa_episodes_per_1k,
        "fa_steps_per_1k_steps": fa_steps_per_1k,
    }


def _eval_anomalies(
    scores: np.ndarray,
    onsets: np.ndarray,
    threshold: float,
    start_step: int = LOOKBACK - 1,
) -> Dict[str, Any]:
    n_runs, seq_len = scores.shape
    alerts = scores > threshold
    detected = 0
    misses = 0
    pre_onset_fa = 0
    ttfas: List[int] = []
    censored_ttfas: List[int] = []

    for r in range(n_runs):
        t0 = int(onsets[r])
        if np.any(alerts[r, start_step:t0]):
            pre_onset_fa += 1
        post_idx = np.flatnonzero(alerts[r, t0:])
        horizon = seq_len - t0
        if len(post_idx) > 0:
            detected += 1
            ttfa = int(post_idx[0])
            ttfas.append(ttfa)
            censored_ttfas.append(ttfa)
        else:
            misses += 1
            censored_ttfas.append(horizon)

    return {
        "runs": n_runs,
        "detected": detected,
        "misses": misses,
        "detection_rate": detected / n_runs,
        "pre_onset_false_alert_runs": pre_onset_fa,
        "ttfa_mean_detected": float(np.mean(ttfas)) if ttfas else float("nan"),
        "ttfa_median_detected": float(np.median(ttfas)) if ttfas else float("nan"),
        "censored_ttfa_mean": float(np.mean(censored_ttfas)),
    }


def _verify_core_parity(
    sample_run: np.ndarray,
    baseline: TemporalShadowBaseline,
    vec_scores: Dict[str, np.ndarray],
) -> float:
    """Confirm pure-stdlib TemporalShadowMonitor matches vectorized NumPy scores."""
    mon = TemporalShadowMonitor(baseline)
    obs_list = [mon.observe(sample_run[t].tolist()) for t in range(len(sample_run))]
    max_err = 0.0
    for t, obs in enumerate(obs_list):
        if t >= LOOKBACK - 1:
            max_err = max(
                max_err,
                abs(obs.coupled_score - float(vec_scores["kf_temporal_coupled"][0, t])),
                abs(
                    obs.uncoupled_score
                    - float(vec_scores["kf_uncoupled_ablation"][0, t])
                ),
                abs(
                    obs.temporal_cov_score
                    - float(vec_scores["temporal_covariance_baseline"][0, t])
                ),
                abs(obs.zonotope_gauge - float(vec_scores["static_zonotope_5d"][0, t])),
            )
    return max_err


def _summary_stats(values: Sequence[float]) -> Dict[str, float]:
    clean = [float(v) for v in values if not math.isnan(float(v))]
    if not clean:
        return {
            "mean": float("nan"),
            "sd": float("nan"),
            "median": float("nan"),
            "iqr": float("nan"),
        }
    arr = np.asarray(clean, dtype=np.float64)
    q75, q25 = np.percentile(arr, [75, 25])
    return {
        "mean": round(float(np.mean(arr)), 4),
        "sd": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        "median": round(float(np.median(arr)), 4),
        "iqr": round(float(q75 - q25), 4),
    }


def run_benchmark() -> Dict[str, Any]:
    methods = (
        "kf_temporal_coupled",
        "kf_uncoupled_ablation",
        "temporal_covariance_baseline",
        "static_zonotope_5d",
    )
    per_seed_records: List[Dict[str, Any]] = []
    max_parity_err = 0.0

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        mix = _random_orthonormal_5d(rng)

        train_runs = _generate_nominal_runs(rng, N_TRAIN_RUNS, SEQ_LEN, mix)
        cal_runs = _generate_nominal_runs(rng, N_CAL_RUNS, SEQ_LEN, mix)
        eval_nom_runs = _generate_nominal_runs(rng, N_EVAL_NOM_RUNS, SEQ_LEN, mix)

        cfg = TemporalShadowConfig(lookback=LOOKBACK)
        baseline = TemporalShadowBaseline.fit_from_training_runs(
            train_runs.tolist(), config=cfg
        )

        cal_scores = _score_runs_vectorized(cal_runs, baseline)
        thresholds = {
            m: _calibrate_run_budget_threshold(cal_scores[m], budget=CAL_RUN_FA_BUDGET)
            for m in methods
        }

        eval_nom_scores = _score_runs_vectorized(eval_nom_runs, baseline)
        max_parity_err = max(
            max_parity_err,
            _verify_core_parity(eval_nom_runs[0], baseline, eval_nom_scores),
        )

        nom_metrics = {
            m: _eval_nominal(eval_nom_scores[m], thresholds[m]) for m in methods
        }
        cal_metrics = {m: _eval_nominal(cal_scores[m], thresholds[m]) for m in methods}

        u_rows = np.asarray(baseline.u_rows, dtype=np.float64)
        v_rows = np.asarray(baseline.v_rows, dtype=np.float64)
        normals = np.asarray(baseline.facet_normals, dtype=np.float64)
        bounds = np.asarray(baseline.facet_bounds, dtype=np.float64)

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
                thresholds["static_zonotope_5d"],
            )
            anom_scores = _score_runs_vectorized(anom_runs, baseline)
            sc_metrics[sc] = {
                m: _eval_anomalies(anom_scores[m], onsets, thresholds[m])
                for m in methods
            }

        per_seed_records.append(
            {
                "seed": seed,
                "thresholds": {m: round(thresholds[m], 6) for m in methods},
                "calibration_nominal": cal_metrics,
                "unseen_nominal": nom_metrics,
                "scenarios": sc_metrics,
            }
        )

    # Aggregate across seeds
    agg_nominal = {
        m: {
            k: _summary_stats([rec["unseen_nominal"][m][k] for rec in per_seed_records])
            for k in (
                "nominal_run_far",
                "fa_episodes_per_1k_steps",
                "fa_steps_per_1k_steps",
            )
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
                "pre_onset_fa_runs": int(
                    sum(r["pre_onset_false_alert_runs"] for r in runs_m)
                ),
            }

    # Pooled across all 4 anomaly scenarios per seed
    pooled_deltas: Dict[str, Any] = {}
    coupled_det_per_seed = [
        float(
            np.mean(
                [
                    rec["scenarios"][sc]["kf_temporal_coupled"]["detection_rate"]
                    for sc in SCENARIOS
                ]
            )
        )
        for rec in per_seed_records
    ]
    coupled_ct_per_seed = [
        float(
            np.mean(
                [
                    rec["scenarios"][sc]["kf_temporal_coupled"]["censored_ttfa_mean"]
                    for sc in SCENARIOS
                ]
            )
        )
        for rec in per_seed_records
    ]
    for baseline_name in (
        "kf_uncoupled_ablation",
        "temporal_covariance_baseline",
        "static_zonotope_5d",
    ):
        base_det = [
            float(
                np.mean(
                    [
                        rec["scenarios"][sc][baseline_name]["detection_rate"]
                        for sc in SCENARIOS
                    ]
                )
            )
            for rec in per_seed_records
        ]
        base_ct = [
            float(
                np.mean(
                    [
                        rec["scenarios"][sc][baseline_name]["censored_ttfa_mean"]
                        for sc in SCENARIOS
                    ]
                )
            )
            for rec in per_seed_records
        ]
        det_diff = [c - b for c, b in zip(coupled_det_per_seed, base_det)]
        ct_diff = [c - b for c, b in zip(coupled_ct_per_seed, base_ct)]
        fa_diff = [
            rec["unseen_nominal"]["kf_temporal_coupled"]["fa_episodes_per_1k_steps"]
            - rec["unseen_nominal"][baseline_name]["fa_episodes_per_1k_steps"]
            for rec in per_seed_records
        ]
        pooled_deltas[f"coupled_minus_{baseline_name}"] = {
            "delta_detection_rate": _summary_stats(det_diff),
            "delta_censored_ttfa_steps": _summary_stats(ct_diff),
            "delta_fa_episodes_per_1k": _summary_stats(fa_diff),
        }

    return {
        "protocol": "phase4b-temporal-geometry-shadow/v1",
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "seeds": list(SEEDS),
            "lookback": LOOKBACK,
            "seq_len": SEQ_LEN,
            "train_runs_per_seed": N_TRAIN_RUNS,
            "cal_runs_per_seed": N_CAL_RUNS,
            "eval_nominal_runs_per_seed": N_EVAL_NOM_RUNS,
            "eval_anomaly_runs_per_scenario_per_seed": N_EVAL_ANOM_RUNS_PER_SCENARIO,
            "calibration_run_fa_budget": CAL_RUN_FA_BUDGET,
            "core_monitor_vector_max_abs_diff": max_parity_err,
            "advisory_only": True,
        },
        "aggregated_unseen_nominal": agg_nominal,
        "aggregated_scenarios": agg_scenarios,
        "pooled_paired_deltas_across_seeds": pooled_deltas,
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
