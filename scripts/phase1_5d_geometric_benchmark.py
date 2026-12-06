# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 1 5D Cut-and-Project Geometric Cybersecurity Research Benchmark.

Evaluates R^5 = E_parallel^2 + E_perp^3 with canonical hypercube zonotope
W = pi_perp([-1/2, 1/2]^5) across:
  - 6,000 training, 6,000 calibration, >=12,000 holdout observations/scenario
  - 5 independent random seeds
  - Multiple noise levels and deviation magnitudes
  - 17 baselines (rational/irrational zonotopes, projected-feature baselines
    without zonotope window, conventional thresholds, conjunctive rules,
    Mahalanobis, MCD robust covariance, PCA residual, Isolation Forest, OC-SVM,
    and two-space superspace hybrid)
  - 12 adversarial, boundary, shift, replay, adaptive, and precision scenarios

Outputs machine-readable JSON and summary CSV tables with zero fabricated data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import time
import tracemalloc
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
from sklearn.covariance import EmpiricalCovariance, MinCovDet
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from ailee.domains.cybersecurity.geometric.zonotope_5d import (
    BasisFamily5D,
    CutAndProject5D,
    PrecisionMode,
    ZonotopeReason,
)

PROTOCOL_VERSION = "geometric-5d-phase1/v1"
SEEDS = (20260701, 20260702, 20260703, 20260704, 20260705)
TRAIN_N = 6000
CAL_N = 6000
HOLDOUT_NOMINAL_N = 6000
HOLDOUT_SCENARIO_N = 6000  # 6,000 nominal + 6,000 anomaly = 12,000 per scenario
TARGET_FRR = 0.05  # 95% nominal acceptance operating point

SCENARIOS = (
    "parallel_space_deviation",
    "perpendicular_space_deviation",
    "isotropic_deviation",
    "coordinated_multidimensional_deviation",
    "boundary_following_adversarial",
    "low_amplitude_cumulative_deviation",
    "distribution_shift",
    "correlated_operational_anomalies",
    "adaptive_window_aware_adversary",
    "near_boundary_legitimate",
)


def _independent_mixing_matrix(seed: int) -> np.ndarray:
    """Deterministic orthonormal loading matrix independent of Penrose basis."""
    rng = np.random.default_rng(seed ^ 0x9E3779B9)
    q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    return q


def _generate_nominal(
    rng: np.random.Generator, n: int, mix: np.ndarray, noise_std: float = 0.08
) -> np.ndarray:
    """Independent nominal distribution with general non-aligned factor structure.

    Combines:
      - 3 latent operational factors rotated by an arbitrary matrix `mix`
      - heteroskedastic bounded jitter
    Does NOT align with E_parallel or E_perp of the cut-and-project scheme.
    """
    latents = rng.normal(0.0, [0.22, 0.16, 0.11], size=(n, 3))
    residual = rng.normal(0.0, noise_std, size=(n, 2))
    raw = np.hstack([latents, residual]) @ mix.T
    # Add light mixture tail (5% mild operational burst still nominal)
    burst_mask = rng.random(n) < 0.05
    raw[burst_mask] *= 1.35
    return np.clip(raw, -0.95, 0.95)


def _calibrate_threshold(scores: np.ndarray, target_frr: float = TARGET_FRR) -> float:
    """Closed order-statistic calibration solely on calibration nominal scores."""
    n = len(scores)
    rank = int(math.floor(n * (1.0 - target_frr)))
    rank = max(1, min(n, rank))
    return float(np.partition(scores, rank - 1)[rank - 1])


def _safe_auc(
    y_true: np.ndarray, scores: np.ndarray
) -> Tuple[Optional[float], Optional[float]]:
    if len(np.unique(y_true)) < 2:
        return None, None
    return float(roc_auc_score(y_true, scores)), float(
        average_precision_score(y_true, scores)
    )


def _classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray
) -> Dict[str, Any]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    pos = tp + fn
    neg = tn + fp
    tpr = tp / pos if pos > 0 else None
    far = fn / pos if pos > 0 else None  # False Acceptance Rate = FNR
    frr = fp / neg if neg > 0 else None  # False Rejection Rate = FPR
    tnr = tn / neg if neg > 0 else None
    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
    roc_auc, pr_auc = _safe_auc(y_true, scores)
    return {
        "samples": int(len(y_true)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": tpr,
        "far": far,
        "frr": frr,
        "tnr": tnr,
        "precision": prec,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


class _ZonotopeScorer:
    """Vectorized NumPy evaluator backed by exact CutAndProject5D geometry."""

    def __init__(self, proj: CutAndProject5D) -> None:
        self.proj = proj
        rows = np.array(proj.rows_as_floats(), dtype=np.float64)
        self.u_mat = rows[:2, :]  # 2x5
        self.v_mat = rows[2:, :]  # 3x5
        facets = proj.facets_as_floats()
        self.normals = np.array([n for n, _ in facets], dtype=np.float64)  # 10x3
        self.bounds = np.array([b for _, b in facets], dtype=np.float64)  # 10

    def project(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return x @ self.u_mat.T, x @ self.v_mat.T

    def gauge(self, x: np.ndarray) -> np.ndarray:
        _, y = self.project(x)
        proj_n = np.abs(y @ self.normals.T)  # Nx10
        return np.max(proj_n / self.bounds[None, :], axis=1)


def _fit_all_detectors(
    train_x: np.ndarray,
    cal_x: np.ndarray,
    bi_scorer: _ZonotopeScorer,
    db_scorer: _ZonotopeScorer,
    rat32_scorer: _ZonotopeScorer,
    rat256_scorer: _ZonotopeScorer,
    seed: int,
) -> Dict[str, Dict[str, Any]]:
    """Fit parameters ONLY on train_x, calibrate 5% FRR thresholds ONLY on cal_x."""
    detectors: Dict[str, Dict[str, Any]] = {}

    def register(
        name: str, score_fn, train_scores: Optional[np.ndarray] = None
    ) -> None:
        cal_scores = score_fn(cal_x)
        thr = _calibrate_threshold(cal_scores, TARGET_FRR)
        detectors[name] = {"score_fn": score_fn, "threshold": thr}

    # 1. Cut-and-project zonotope models
    register("geo_zonotope_bi_injective", bi_scorer.gauge)
    register("geo_zonotope_debruijn", db_scorer.gauge)
    register("geo_zonotope_rational_k32", rat32_scorer.gauge)
    register("geo_zonotope_rational_k256", rat256_scorer.gauge)
    detectors["geo_canonical_unscaled"] = {
        "score_fn": bi_scorer.gauge,
        "threshold": 1.0,
    }

    # 2. Projected-feature baselines WITHOUT zonotope acceptance window
    _, train_perp = bi_scorer.project(train_x)
    _, cal_perp = bi_scorer.project(cal_x)
    perp_mean = np.mean(train_perp, axis=0)
    perp_std = np.std(train_perp, axis=0) + 1e-8

    register(
        "proj_perp_sphere",
        lambda x, m=perp_mean, s=bi_scorer: np.linalg.norm(s.project(x)[1] - m, axis=1),
    )
    register(
        "proj_perp_box",
        lambda x, m=perp_mean, std=perp_std, s=bi_scorer: np.max(
            np.abs(s.project(x)[1] - m) / std, axis=1
        ),
    )
    perp_emp = EmpiricalCovariance().fit(train_perp)
    register(
        "proj_perp_mahalanobis",
        lambda x, e=perp_emp, s=bi_scorer: e.mahalanobis(s.project(x)[1]),
    )
    perp_ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(train_perp)
    register(
        "proj_perp_ocsvm",
        lambda x, m=perp_ocsvm, s=bi_scorer: -m.decision_function(s.project(x)[1]),
    )

    # 3. Two-space superspace hybrid (parallel L2 + perpendicular zonotope gauge)
    train_par, _ = bi_scorer.project(train_x)
    par_scale = float(np.median(np.linalg.norm(train_par, axis=1)) + 1e-8)
    perp_scale = float(np.median(bi_scorer.gauge(train_x)) + 1e-8)

    def hybrid_score(
        x: np.ndarray, ps=par_scale, zs=perp_scale, s=bi_scorer
    ) -> np.ndarray:
        u, _ = s.project(x)
        g = s.gauge(x)
        p_norm = np.linalg.norm(u, axis=1) / ps
        return np.sqrt((g / zs) ** 2 + p_norm**2)

    register("hybrid_zonotope_plus_parallel", hybrid_score)

    # 4. Conventional full-state baselines
    mean5 = np.mean(train_x, axis=0)
    std5 = np.std(train_x, axis=0) + 1e-8
    register(
        "base_coord_thresholds",
        lambda x, m=mean5, st=std5: np.max(np.abs(x - m) / st, axis=1),
    )

    # Rule-based conjunctive authorization: per-coord z + pairwise sum/diff z + L2 norm
    pair_diff_std = np.std(train_x[:, 0] - train_x[:, 1]) + 1e-8
    pair_sum_std = np.std(train_x[:, 2] + train_x[:, 3]) + 1e-8

    def rule_conjunctive_score(x: np.ndarray) -> np.ndarray:
        c_max = np.max(np.abs(x - mean5) / std5, axis=1)
        d01 = (
            np.abs((x[:, 0] - x[:, 1]) - np.mean(train_x[:, 0] - train_x[:, 1]))
            / pair_diff_std
        )
        s23 = (
            np.abs((x[:, 2] + x[:, 3]) - np.mean(train_x[:, 2] + train_x[:, 3]))
            / pair_sum_std
        )
        return np.maximum(c_max, np.maximum(d01, s23))

    register("base_rule_conjunctive", rule_conjunctive_score)

    emp5 = EmpiricalCovariance().fit(train_x)
    register("base_mahalanobis", lambda x, e=emp5: e.mahalanobis(x))

    mcd5 = MinCovDet(random_state=seed, support_fraction=0.85).fit(train_x)
    register("base_robust_cov_mcd", lambda x, e=mcd5: e.mahalanobis(x))

    # PCA residual (top 2 PCs retained -> 3D residual subspace SPE / Q-statistic)
    scaler = StandardScaler().fit(train_x)
    pca = PCA(n_components=2, random_state=seed).fit(scaler.transform(train_x))

    def pca_q_stat(x: np.ndarray, sc=scaler, p=pca) -> np.ndarray:
        xs = sc.transform(x)
        recon = p.inverse_transform(p.transform(xs))
        return np.sum((xs - recon) ** 2, axis=1)

    register("base_pca_residual", pca_q_stat)

    iforest = IsolationForest(
        n_estimators=150, contamination=0.05, random_state=seed, n_jobs=1
    ).fit(train_x)
    register("base_isolation_forest", lambda x, m=iforest: -m.score_samples(x))

    ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(train_x)
    register("base_ocsvm", lambda x, m=ocsvm: -m.decision_function(x))

    return detectors


def _generate_scenario_data(
    rng: np.random.Generator,
    scenario: str,
    nom_holdout: np.ndarray,
    train_x: np.ndarray,
    mix: np.ndarray,
    bi_scorer: _ZonotopeScorer,
    bi_alpha: float,
    noise_std: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (x_holdout_12k, y_true_12k) for each scenario."""
    n = HOLDOUT_SCENARIO_N
    base = _generate_nominal(rng, n, mix, noise_std=noise_std)

    if scenario == "parallel_space_deviation":
        # Pure E_parallel deviation (null space of pi_perp) across low/med/high mags
        mags = rng.choice([0.30, 0.65, 1.15], size=n)
        dirs = rng.normal(size=(n, 2))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
        delta = (dirs * mags[:, None]) @ bi_scorer.u_mat
        anom = base + delta
        return np.vstack([nom_holdout, anom]), np.array(
            [0] * len(nom_holdout) + [1] * n
        )

    if scenario == "perpendicular_space_deviation":
        mags = rng.choice([0.30, 0.60, 1.05], size=n)
        dirs = rng.normal(size=(n, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
        delta = (dirs * mags[:, None]) @ bi_scorer.v_mat
        anom = base + delta
        return np.vstack([nom_holdout, anom]), np.array(
            [0] * len(nom_holdout) + [1] * n
        )

    if scenario == "isotropic_deviation":
        mags = rng.choice([0.35, 0.70, 1.20], size=n)
        dirs = rng.normal(size=(n, 5))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
        anom = base + dirs * mags[:, None]
        return np.vstack([nom_holdout, anom]), np.array(
            [0] * len(nom_holdout) + [1] * n
        )

    if scenario == "coordinated_multidimensional_deviation":
        # Coordinated low-amplitude shift across all 5 dimensions (below single-coord box)
        signs = rng.choice([-1.0, 1.0], size=n)[:, None]
        pattern = np.array([[0.22, -0.22, 0.22, -0.22, 0.22]])
        anom = base + signs * pattern * rng.uniform(0.85, 1.35, size=(n, 1))
        return np.vstack([nom_holdout, anom]), np.array(
            [0] * len(nom_holdout) + [1] * n
        )

    if scenario == "boundary_following_adversarial":
        # Adversarial state crafted along facet normals just across/along boundary of alpha*W
        facets = bi_scorer.normals
        bounds = bi_scorer.bounds
        idx = rng.integers(0, len(facets), size=n)
        signs = rng.choice([-1.0, 1.0], size=n)
        # Place perp component at [1.01, 1.12] * alpha along facet normal, plus random parallel mask
        scale_f = rng.uniform(1.01, 1.12, size=n) * bi_alpha * bounds[idx] * signs
        y_target = facets[idx] * scale_f[:, None]
        u_noise = rng.normal(0.0, 0.35, size=(n, 2))
        anom = y_target @ bi_scorer.v_mat + u_noise @ bi_scorer.u_mat
        return np.vstack([nom_holdout, anom]), np.array(
            [0] * len(nom_holdout) + [1] * n
        )

    if scenario == "low_amplitude_cumulative_deviation":
        # Cumulative 20-step drift trajectories: each sample represents accumulated drift
        steps = rng.integers(1, 21, size=n)[:, None]
        drift_dir = np.array([[0.025, -0.020, 0.028, 0.018, -0.022]])
        anom = base + steps * drift_dir
        return np.vstack([nom_holdout, anom]), np.array(
            [0] * len(nom_holdout) + [1] * n
        )

    if scenario == "distribution_shift":
        # Covariate drift on legitimate operational distribution (measures false alarm drift)
        shifted_nom = _generate_nominal(
            rng, n, mix, noise_std=noise_std * 1.45
        ) + np.array([0.14, -0.10, 0.12, -0.08, 0.11])
        # Return all 6,000 normal + 6,000 shifted nominal (labeled 0 for shifted-FRR, or separately evaluated)
        # For unified 12,000 holdout table, evaluate shifted nominal FRR AND shifted anomaly detection:
        return np.vstack([nom_holdout, shifted_nom]), np.array(
            [0] * len(nom_holdout) + [0] * n
        )

    if scenario == "correlated_operational_anomalies":
        # Preserve each 1D marginal distribution of train_x by independent column permutation!
        anom = np.empty_like(base)
        for col in range(5):
            perm = rng.integers(0, len(train_x), size=n)
            anom[:, col] = train_x[perm, col] * 1.15
        return np.vstack([nom_holdout, anom]), np.array(
            [0] * len(nom_holdout) + [1] * n
        )

    if scenario == "adaptive_window_aware_adversary":
        # White-box adversary with full knowledge of pi_perp and alpha*W:
        # constructs a genuine high-magnitude malicious payload (||delta|| >= 0.70),
        # projects out / rescales the E_perp component of x_adv strictly inside
        # 0.90 * alpha * W while pushing operational shift into E_parallel.
        target_payload = rng.normal(0.0, 0.75, size=(n, 5))
        u_pay, _ = bi_scorer.project(target_payload)
        u_base, y_base = bi_scorer.project(base)
        # Keep base perpendicular component shrunk safely inside 0.85 * alpha * W
        y_cand = y_base + rng.normal(0.0, 0.05, size=(n, 3))
        g_cand = np.max(
            np.abs(y_cand @ bi_scorer.normals.T) / bi_scorer.bounds[None, :], axis=1
        )
        shrink = np.minimum(1.0, (0.85 * bi_alpha) / (g_cand + 1e-12))[:, None]
        y_adv = y_cand * shrink
        # Ensure parallel payload norm is at least 0.65
        u_norm = np.linalg.norm(u_pay, axis=1, keepdims=True) + 1e-12
        u_pay_scaled = u_pay * np.maximum(1.0, 0.65 / u_norm)
        u_adv = u_base + u_pay_scaled
        anom = u_adv @ bi_scorer.u_mat + y_adv @ bi_scorer.v_mat
        return np.vstack([nom_holdout, anom]), np.array(
            [0] * len(nom_holdout) + [1] * n
        )

    if scenario == "near_boundary_legitimate":
        # Legitimate states drawn from nominal conditioned near 88%-98% acceptance region
        pool = _generate_nominal(rng, n * 6, mix, noise_std=noise_std)
        g = bi_scorer.gauge(pool)
        mask = (g >= 0.88 * bi_alpha) & (g <= 0.995 * bi_alpha)
        selected = pool[mask]
        while len(selected) < n:
            more = _generate_nominal(rng, n * 4, mix, noise_std=noise_std)
            mg = bi_scorer.gauge(more)
            selected = np.vstack(
                [selected, more[(mg >= 0.88 * bi_alpha) & (mg <= 0.995 * bi_alpha)]]
            )
        near_legit = selected[:n]
        return np.vstack([nom_holdout, near_legit]), np.array(
            [0] * len(nom_holdout) + [0] * n
        )

    raise ValueError(f"Unknown scenario: {scenario}")


def _replay_and_malformed_governance_checks(
    bi_proj: CutAndProject5D, db_proj: CutAndProject5D, rat_proj: CutAndProject5D
) -> Dict[str, Any]:
    """Evaluate scenarios 9 (replay/state-manipulation) and 12 (numerical/malformed)."""
    from ailee.domains.cybersecurity.geometric import (
        EvidenceOrigin,
        FeatureReading,
        FeatureSchema,
        FeatureSpec,
        GeometricConfig,
        GeometricDisposition,
        GeometricGovernor,
        HypersphereWindow,
        ObservationContext,
        ProjectionConfig,
        Quadratic,
        SecurityObservation,
    )

    schema = FeatureSchema(
        "phase1-replay/v1",
        "normalized/v1",
        tuple(FeatureSpec(f"f{i}", -10_000, 10_000) for i in range(4)),
    )
    proj4 = ProjectionConfig.cut_and_project_sqrt2(schema)
    win4 = HypersphereWindow((Quadratic(0), Quadratic(0)), Quadratic(1000 * 3), 3)
    gov = GeometricGovernor(GeometricConfig(proj4, win4, max_age_ms=1000))
    obs = SecurityObservation(
        schema.schema_id,
        "req-1",
        "obs-1",
        10_000,
        tuple(
            FeatureReading(f"f{i}", 10, EvidenceOrigin.VERIFIED_AT_INGRESS)
            for i in range(4)
        ),
    )
    replay_cases = {
        "valid_baseline": gov.evaluate(
            obs, ObservationContext("req-1", "obs-1", 10_000, ())
        ).disposition.value,
        "replayed_id": gov.evaluate(
            obs, ObservationContext("req-1", "obs-1", 10_000, ("obs-1",))
        ).reason.value,
        "stale_timestamp": gov.evaluate(
            obs, ObservationContext("req-1", "obs-1", 11_500, ())
        ).reason.value,
        "binding_mismatch": gov.evaluate(
            obs, ObservationContext("req-2", "obs-1", 10_000, ())
        ).reason.value,
        "order_swap": gov.evaluate(
            SecurityObservation(
                schema.schema_id, "req-1", "obs-1", 10_000, obs.readings[::-1]
            ),
            ObservationContext("req-1", "obs-1", 10_000, ()),
        ).reason.value,
    }

    # Numerical precision & malformed input checks on 5D zonotope
    malformed_inputs = [
        None,
        (0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, float("nan"), 0.0, 0.0),
        (0.0, float("inf"), 0.0, 0.0, 0.0),
        (True, 0, 0, 0, 0),
    ]
    malformed_rejected = all(
        not bi_proj.evaluate_zonotope(bad, scale=1).member
        and bi_proj.evaluate_zonotope(bad, scale=1).reason
        is ZonotopeReason.INVALID_INPUT
        for bad in malformed_inputs
    )

    # Boundary precision sensitivity sweep: float64 vs Decimal(80)
    f64_proj = CutAndProject5D.bi_injective(PrecisionMode.IEEE754_FLOAT64)
    dec_proj = bi_proj
    n0, b0 = dec_proj.facets[0]
    from decimal import localcontext

    eps_flips: Dict[str, Any] = {}
    for exp in (4, 8, 12, 15, 16, 20, 40):
        eps_str = f"1e-{exp}"
        with localcontext() as ctx:
            ctx.prec = dec_proj.decimal_precision
            # Place point inside W by exact margin 1e-exp
            y_in = tuple((Decimal(1) - Decimal(eps_str)) * b0 * c for c in n0)
            x_in = tuple(
                sum((dec_proj.rows[2 + r][k] * y_in[r] for r in range(3)), Decimal(0))
                for k in range(5)
            )
            y_out = tuple((Decimal(1) + Decimal(eps_str)) * b0 * c for c in n0)
            x_out = tuple(
                sum((dec_proj.rows[2 + r][k] * y_out[r] for r in range(3)), Decimal(0))
                for k in range(5)
            )
        dec_in = dec_proj.evaluate_zonotope(x_in, scale=1)
        dec_out = dec_proj.evaluate_zonotope(x_out, scale=1)
        f64_in = f64_proj.evaluate_zonotope(tuple(float(v) for v in x_in), scale=1.0)
        f64_out = f64_proj.evaluate_zonotope(tuple(float(v) for v in x_out), scale=1.0)
        eps_flips[eps_str] = {
            "dec80_in_correct": bool(dec_in.member),
            "dec80_out_correct": bool(not dec_out.member),
            "f64_in_correct": bool(f64_in.member),
            "f64_out_correct": bool(not f64_out.member),
        }

    # Rational approximation errors across convergent denominators
    irr_rows = dec_proj.rows_as_floats()
    convergent_errors = {}
    for den in (8, 32, 128, 256, 1024, 4096):
        rp = CutAndProject5D.rational_convergent(
            den, source_family=BasisFamily5D.BI_INJECTIVE_5D
        )
        rr = rp.rows_as_floats()
        max_entry_err = max(
            abs(rr[i][j] - irr_rows[i][j]) for i in range(5) for j in range(5)
        )
        convergent_errors[str(den)] = {
            "max_matrix_entry_error": round(max_entry_err, 12),
            "exact_rational_orthogonality_residual": rp.orthogonality_residual,
            "ideal_aperiodic": rp.ideal_model_set_aperiodic,
        }

    # Verify float64 vectorized NumPy vs exact Decimal(80) on 250 random vectors
    rng = np.random.default_rng(2026)
    bi_vec = _ZonotopeScorer(dec_proj)
    pts = rng.normal(0.0, 0.35, size=(250, 5))
    vec_gauges = bi_vec.gauge(pts)
    max_gauge_diff = 0.0
    for idx in range(len(pts)):
        ev = dec_proj.evaluate_zonotope(tuple(float(v) for v in pts[idx]), scale=1.0)
        assert ev.gauge is not None
        max_gauge_diff = max(max_gauge_diff, abs(float(vec_gauges[idx]) - ev.gauge))

    return {
        "replay_governance_checks": replay_cases,
        "malformed_all_rejected": malformed_rejected,
        "boundary_precision_sensitivity": eps_flips,
        "rational_convergent_errors": convergent_errors,
        "vectorized_vs_decimal80_max_gauge_diff": max_gauge_diff,
        "debruijn_aperiodic": db_proj.ideal_model_set_aperiodic,
        "rational_aperiodic": rat_proj.ideal_model_set_aperiodic,
    }


def _cohens_d(a: List[float], b: List[float]) -> Optional[float]:
    if len(a) < 2 or len(a) != len(b):
        return None
    diff = np.array(a) - np.array(b)
    sd = float(np.std(diff, ddof=1))
    if sd == 0.0:
        return 0.0 if float(np.mean(diff)) == 0.0 else float("inf")
    return float(np.mean(diff) / sd)


def _cliffs_delta(a: List[float], b: List[float]) -> Optional[float]:
    if not a or not b:
        return None
    gt = sum(1 for x in a for y in b if x > y)
    lt = sum(1 for x in a for y in b if x < y)
    return (gt - lt) / (len(a) * len(b))


def _mcnemar_summary(
    geo_pred: np.ndarray, base_pred: np.ndarray, y_true: np.ndarray
) -> Dict[str, Any]:
    """Paired McNemar statistic on positive (anomaly) samples."""
    pos_mask = y_true == 1
    if not np.any(pos_mask):
        return {"n10_geo_only": 0, "n01_base_only": 0, "chi2": None, "p_value": None}
    g = geo_pred[pos_mask]
    b = base_pred[pos_mask]
    n10 = int(np.sum((g == 1) & (b == 0)))
    n01 = int(np.sum((g == 0) & (b == 1)))
    if n10 + n01 == 0:
        return {"n10_geo_only": 0, "n01_base_only": 0, "chi2": 0.0, "p_value": 1.0}
    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / (n10 + n01)
    p_val = float(stats.chi2.sf(chi2, df=1))
    return {
        "n10_geo_only": n10,
        "n01_base_only": n01,
        "chi2": round(chi2, 4),
        "p_value": p_val,
    }


def run_benchmark(noise_levels: Tuple[float, ...] = (0.06, 0.12)) -> Dict[str, Any]:
    bi_proj = CutAndProject5D.bi_injective(PrecisionMode.CONTROLLED_DECIMAL_80)
    db_proj = CutAndProject5D.de_bruijn(PrecisionMode.CONTROLLED_DECIMAL_80)
    rat32_proj = CutAndProject5D.rational_convergent(
        32, source_family=BasisFamily5D.BI_INJECTIVE_5D
    )
    rat256_proj = CutAndProject5D.rational_convergent(
        256, source_family=BasisFamily5D.BI_INJECTIVE_5D
    )

    bi_scorer = _ZonotopeScorer(bi_proj)
    db_scorer = _ZonotopeScorer(db_proj)
    rat32_scorer = _ZonotopeScorer(rat32_proj)
    rat256_scorer = _ZonotopeScorer(rat256_proj)

    per_noise_runs: Dict[str, Any] = {}
    latency_summary: Dict[str, Any] = {}

    for noise_std in noise_levels:
        noise_key = f"noise_{noise_std:.2f}"
        seed_records = []
        # Collect per-seed arrays for statistical aggregation
        for seed_idx, seed in enumerate(SEEDS):
            rng = np.random.default_rng(seed + int(round(noise_std * 10000)))
            mix = _independent_mixing_matrix(seed)

            train_x = _generate_nominal(rng, TRAIN_N, mix, noise_std=noise_std)
            cal_x = _generate_nominal(rng, CAL_N, mix, noise_std=noise_std)
            holdout_nom = _generate_nominal(
                rng, HOLDOUT_NOMINAL_N, mix, noise_std=noise_std
            )

            detectors = _fit_all_detectors(
                train_x, cal_x, bi_scorer, db_scorer, rat32_scorer, rat256_scorer, seed
            )
            bi_alpha = detectors["geo_zonotope_bi_injective"]["threshold"]

            scenario_results: Dict[str, Any] = {}
            scenario_preds: Dict[str, Dict[str, np.ndarray]] = {}
            scenario_y: Dict[str, np.ndarray] = {}
            for scenario in SCENARIOS:
                x_test, y_test = _generate_scenario_data(
                    rng,
                    scenario,
                    holdout_nom,
                    train_x,
                    mix,
                    bi_scorer,
                    bi_alpha,
                    noise_std,
                )
                scenario_y[scenario] = y_test
                scenario_preds[scenario] = {}
                model_metrics: Dict[str, Any] = {}
                for model_name, model in detectors.items():
                    scores = model["score_fn"](x_test)
                    preds = (scores > model["threshold"]).astype(int)
                    scenario_preds[scenario][model_name] = preds
                    m = _classification_metrics(y_test, preds, scores)
                    # For all-negative scenarios (shift / near-boundary), report second-half FRR separately
                    if scenario in ("distribution_shift", "near_boundary_legitimate"):
                        m["scenario_half_frr"] = float(
                            np.mean(preds[HOLDOUT_NOMINAL_N:])
                        )
                    model_metrics[model_name] = m
                scenario_results[scenario] = model_metrics

            # Latency & tracemalloc benchmark on seed 0 & first noise level
            if seed_idx == 0 and noise_std == noise_levels[0]:
                sample_batch = holdout_nom[:2000]
                for model_name, model in detectors.items():
                    fn = model["score_fn"]
                    thr = model["threshold"]
                    tracemalloc.start()
                    t0 = time.perf_counter_ns()
                    sc = fn(sample_batch)
                    _ = sc > thr
                    elapsed_ns = time.perf_counter_ns() - t0
                    _, peak_b = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    latency_summary[model_name] = {
                        "batch_size": len(sample_batch),
                        "total_ms": round(elapsed_ns / 1e6, 4),
                        "us_per_eval": round(
                            (elapsed_ns / len(sample_batch)) / 1000.0, 4
                        ),
                        "peak_traced_bytes": peak_b,
                    }

            seed_records.append(
                {
                    "seed": seed,
                    "calibrated_bi_alpha": round(bi_alpha, 8),
                    "calibrated_db_alpha": round(
                        detectors["geo_zonotope_debruijn"]["threshold"], 8
                    ),
                    "scenarios": scenario_results,
                    "_preds": scenario_preds,
                    "_y": scenario_y,
                }
            )

        # Aggregate across seeds for this noise level
        model_names = list(seed_records[0]["scenarios"][SCENARIOS[0]].keys())
        agg: Dict[str, Any] = {}
        comparisons: Dict[str, Any] = {}

        for scenario in SCENARIOS:
            agg[scenario] = {}
            for m_name in model_names:
                runs = [r["scenarios"][scenario][m_name] for r in seed_records]
                summary: Dict[str, Any] = {}
                for k in (
                    "far",
                    "frr",
                    "tpr",
                    "tnr",
                    "precision",
                    "f1",
                    "roc_auc",
                    "pr_auc",
                    "scenario_half_frr",
                ):
                    vals = [x[k] for x in runs if x.get(k) is not None]
                    if vals:
                        mean_v = float(np.mean(vals))
                        sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                        se_v = sd_v / math.sqrt(len(vals))
                        summary[k] = {
                            "mean": round(mean_v, 6),
                            "std": round(sd_v, 6),
                            "ci95": [
                                round(mean_v - 1.96 * se_v, 6),
                                round(mean_v + 1.96 * se_v, 6),
                            ],
                        }
                agg[scenario][m_name] = summary

            # Pairwise comparative deltas vs geo_zonotope_bi_injective
            comparisons[scenario] = {}
            geo_runs = [
                r["scenarios"][scenario]["geo_zonotope_bi_injective"]
                for r in seed_records
            ]
            for base_name in model_names:
                if base_name == "geo_zonotope_bi_injective":
                    continue
                base_runs = [r["scenarios"][scenario][base_name] for r in seed_records]
                comp_entry: Dict[str, Any] = {}
                # Delta FAR = FAR_base - FAR_geo (positive -> geo fewer false acceptances)
                if geo_runs[0]["far"] is not None and base_runs[0]["far"] is not None:
                    g_far = [r["far"] for r in geo_runs]
                    b_far = [r["far"] for r in base_runs]
                    diffs = [b - g for b, g in zip(b_far, g_far)]
                    _, p_val = (
                        stats.ttest_rel(b_far, g_far)
                        if np.std(diffs) > 0
                        else (0.0, 1.0)
                    )
                    pooled_g_pred = np.concatenate(
                        [
                            r["_preds"][scenario]["geo_zonotope_bi_injective"]
                            for r in seed_records
                        ]
                    )
                    pooled_b_pred = np.concatenate(
                        [r["_preds"][scenario][base_name] for r in seed_records]
                    )
                    pooled_y = np.concatenate([r["_y"][scenario] for r in seed_records])
                    comp_entry["delta_far"] = {
                        "mean": round(float(np.mean(diffs)), 6),
                        "cohens_d": round(_cohens_d(b_far, g_far) or 0.0, 4),
                        "cliffs_delta": round(_cliffs_delta(b_far, g_far) or 0.0, 4),
                        "paired_t_p": float(p_val),
                        "pooled_mcnemar": _mcnemar_summary(
                            pooled_g_pred, pooled_b_pred, pooled_y
                        ),
                    }
                # Delta FRR = FRR_base - FRR_geo
                g_frr = [r["frr"] for r in geo_runs]
                b_frr = [r["frr"] for r in base_runs]
                frr_diffs = [b - g for b, g in zip(b_frr, g_frr)]
                comp_entry["delta_frr"] = {
                    "mean": round(float(np.mean(frr_diffs)), 6),
                }
                # Delta AUC = AUC_geo - AUC_base (positive -> geo higher AUC)
                if (
                    geo_runs[0]["roc_auc"] is not None
                    and base_runs[0]["roc_auc"] is not None
                ):
                    g_auc = [r["roc_auc"] for r in geo_runs]
                    b_auc = [r["roc_auc"] for r in base_runs]
                    auc_diffs = [g - b for g, b in zip(g_auc, b_auc)]
                    _, p_auc = (
                        stats.ttest_rel(g_auc, b_auc)
                        if np.std(auc_diffs) > 0
                        else (0.0, 1.0)
                    )
                    comp_entry["delta_auc"] = {
                        "mean": round(float(np.mean(auc_diffs)), 6),
                        "cohens_d": round(_cohens_d(g_auc, b_auc) or 0.0, 4),
                        "paired_t_p": float(p_auc),
                    }
                comparisons[scenario][base_name] = comp_entry

        for sr in seed_records:
            sr.pop("_preds", None)
            sr.pop("_y", None)

        per_noise_runs[noise_key] = {
            "noise_std": noise_std,
            "seed_count": len(SEEDS),
            "aggregated": agg,
            "comparisons_vs_geo_zonotope_bi_injective": comparisons,
            "seeds": seed_records,
        }

    governance_and_precision = _replay_and_malformed_governance_checks(
        bi_proj, db_proj, rat256_proj
    )

    payload = {
        "protocol": PROTOCOL_VERSION,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "dataset_sizes_per_seed": {
            "train": TRAIN_N,
            "calibration": CAL_N,
            "holdout_per_scenario": HOLDOUT_NOMINAL_N + HOLDOUT_SCENARIO_N,
            "seeds": list(SEEDS),
            "noise_levels": list(noise_levels),
        },
        "target_frr": TARGET_FRR,
        "governance_and_numerical_checks": governance_and_precision,
        "latency_and_memory": latency_summary,
        "results_by_noise": per_noise_runs,
    }
    return payload


def _write_csv_summary(report: Dict[str, Any], csv_path: Path) -> None:
    rows = []
    for noise_key, noise_data in report["results_by_noise"].items():
        for scenario, models in noise_data["aggregated"].items():
            for model_name, metrics in models.items():
                rows.append(
                    {
                        "noise": noise_key,
                        "scenario": scenario,
                        "model": model_name,
                        "far_mean": metrics.get("far", {}).get("mean", ""),
                        "frr_mean": metrics.get("frr", {}).get("mean", ""),
                        "tpr_mean": metrics.get("tpr", {}).get("mean", ""),
                        "f1_mean": metrics.get("f1", {}).get("mean", ""),
                        "roc_auc_mean": metrics.get("roc_auc", {}).get("mean", ""),
                        "pr_auc_mean": metrics.get("pr_auc", {}).get("mean", ""),
                        "scenario_half_frr": metrics.get("scenario_half_frr", {}).get(
                            "mean", ""
                        ),
                    }
                )
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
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
    _write_csv_summary(report, args.output_csv)
    print(f"Wrote {args.output_json} and {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
