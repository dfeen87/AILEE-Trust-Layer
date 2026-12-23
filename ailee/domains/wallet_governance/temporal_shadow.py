# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 4B experimental shadow-mode temporal geometry monitor.

Advisory telemetry ONLY:
  - Evaluates causal rolling-window summaries over verified 5D core state
    x_t = (c, q, i, p, t) using the bi-injective Kruger-Feeney decomposition
    R^5 = E_parallel^2 + E_perp^3 alongside matched ablations and full-state
    temporal covariance baselines.
  - Has NO execute/authorize method and CANNOT authorize transactions, block
    execution, clear containment, modify WalletLedgerState, or touch keys/nonces.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence, Tuple

from ..cybersecurity.geometric.zonotope_5d import CutAndProject5D, PrecisionMode
from .contracts import canonical_fingerprint

TEMPORAL_SHADOW_POLICY_ID = "ailee/wallet-temporal-shadow/experimental/v1"


def _is_finite_real(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require_vec5(x: Sequence[float]) -> Tuple[float, float, float, float, float]:
    if not isinstance(x, (tuple, list)) or len(x) != 5:
        raise ValueError("x_t must be a 5-element sequence")
    if not all(_is_finite_real(v) for v in x):
        raise ValueError("x_t entries must be finite int/float values")
    return (float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]))


def _mat_vec(
    mat: Tuple[Tuple[float, ...], ...], vec: Tuple[float, ...]
) -> Tuple[float, ...]:
    return tuple(sum(a * b for a, b in zip(row, vec)) for row in mat)


def _mat_mul(
    a: Tuple[Tuple[float, ...], ...], b: Tuple[Tuple[float, ...], ...]
) -> Tuple[Tuple[float, ...], ...]:
    cols_b = tuple(zip(*b))
    return tuple(
        tuple(sum(x * y for x, y in zip(row, col)) for col in cols_b) for row in a
    )


def _transpose(a: Tuple[Tuple[float, ...], ...]) -> Tuple[Tuple[float, ...], ...]:
    return tuple(tuple(row[j] for row in a) for j in range(len(a[0])))


def _invert_spd_matrix(
    mat: Tuple[Tuple[float, ...], ...], ridge: float = 1e-6
) -> Tuple[Tuple[float, ...], ...]:
    """Gauss-Jordan inverse for small symmetric positive-definite matrices."""
    n = len(mat)
    work = [
        [mat[i][j] + (ridge if i == j else 0.0) for j in range(n)]
        + [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(work[r][i]))
        if abs(work[pivot][i]) <= 1e-12:
            raise ValueError("singular covariance matrix")
        work[i], work[pivot] = work[pivot], work[i]
        div = work[i][i]
        work[i] = [v / div for v in work[i]]
        for j in range(n):
            if j != i and work[j][i] != 0.0:
                fac = work[j][i]
                work[j] = [a - fac * b for a, b in zip(work[j], work[i])]
    return tuple(tuple(row[n:]) for row in work)


def _sym_inv_sqrt(
    mat: Tuple[Tuple[float, ...], ...], ridge: float = 1e-6
) -> Tuple[Tuple[float, ...], ...]:
    """Compute symmetric inverse square root via Jacobi eigendecomposition for n<=5."""
    n = len(mat)
    a = [[mat[i][j] + (ridge if i == j else 0.0) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(40):
        # Find largest off-diagonal entry
        p, q, max_off = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(a[i][j])
                if val > max_off:
                    max_off = val
                    p, q = i, j
        if max_off <= 1e-13:
            break
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        tau = (aqq - app) / (2.0 * apq)
        t = (1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau))) * (
            1.0 if tau >= 0 else -1.0
        )
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = 0.0
        a[q][p] = 0.0
        for r in range(n):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = a[p][r] = c * arp - s * arq
                a[r][q] = a[q][r] = s * arp + c * arq
        for r in range(n):
            vrp, vrq = v[r][p], v[r][q]
            v[r][p] = c * vrp - s * vrq
            v[r][q] = s * vrp + c * vrq

    inv_sqrt_eigs = [1.0 / math.sqrt(max(1e-9, a[i][i])) for i in range(n)]
    res = [[0.0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            res[i][j] = sum(v[i][k] * inv_sqrt_eigs[k] * v[j][k] for k in range(n))
    return tuple(tuple(row) for row in res)


def _sample_cov(
    vectors: Sequence[Tuple[float, ...]], dim: int
) -> Tuple[Tuple[float, ...], Tuple[Tuple[float, ...], ...]]:
    n = len(vectors)
    if n < 2:
        raise ValueError("at least 2 samples required for covariance estimation")
    mean = tuple(sum(v[j] for v in vectors) / n for j in range(dim))
    cov = [[0.0 for _ in range(dim)] for _ in range(dim)]
    for v in vectors:
        centered = [v[j] - mean[j] for j in range(dim)]
        for i in range(dim):
            ci = centered[i]
            for j in range(i, dim):
                cov[i][j] += ci * centered[j]
    denom = float(n - 1)
    for i in range(dim):
        for j in range(i, dim):
            val = cov[i][j] / denom
            cov[i][j] = val
            cov[j][i] = val
    return mean, tuple(tuple(row) for row in cov)


def _mean_and_std(values: Sequence[float]) -> Tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 1.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / max(1, n - 1)
    return mean, max(1e-8, math.sqrt(var))


@dataclass(frozen=True)
class TemporalShadowConfig:
    """Configuration for causal Phase 4B shadow-mode temporal geometry scoring."""

    lookback: int = 16
    ridge: float = 1e-5
    coupled_threshold: float = float("inf")
    uncoupled_threshold: float = float("inf")
    temporal_cov_threshold: float = float("inf")
    static_zonotope_threshold: float = float("inf")
    experimental_only: bool = field(init=False, default=True)
    authorizing: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        if type(self.lookback) is not int or self.lookback < 2:
            raise ValueError("lookback must be an integer >= 2")
        if not _is_finite_real(self.ridge) or self.ridge <= 0.0:
            raise ValueError("ridge must be a positive finite float")


@dataclass(frozen=True)
class TemporalShadowBaseline:
    """Training-run-fitted statistics frozen prior to calibration & evaluation."""

    config: TemporalShadowConfig
    u_rows: Tuple[Tuple[float, ...], ...]  # 2x5 parallel basis
    v_rows: Tuple[Tuple[float, ...], ...]  # 3x5 perpendicular basis
    facet_normals: Tuple[Tuple[float, float, float], ...]
    facet_bounds: Tuple[float, ...]
    mean_x: Tuple[float, ...]
    inv_cov_x: Tuple[Tuple[float, ...], ...]
    mean_u: Tuple[float, ...]
    inv_sqrt_cov_u: Tuple[Tuple[float, ...], ...]
    mean_y: Tuple[float, ...]
    inv_sqrt_cov_y: Tuple[Tuple[float, ...], ...]
    inv_sqrt_cov_du: Tuple[Tuple[float, ...], ...]
    inv_sqrt_cov_dy: Tuple[Tuple[float, ...], ...]
    mean_lag1: Tuple[float, ...]
    inv_cov_lag1: Tuple[Tuple[float, ...], ...]
    train_diff_cross_cov: Tuple[Tuple[float, ...], ...]  # 2x3 nominal (du, dy) cov
    norm_perp: Tuple[float, float]
    norm_par: Tuple[float, float]
    norm_couple: Tuple[float, float]
    norm_temporal_cov: Tuple[float, float]
    baseline_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "baseline_id",
            canonical_fingerprint(
                "temporal-shadow-baseline/v1",
                {
                    "policy_id": TEMPORAL_SHADOW_POLICY_ID,
                    "lookback": self.config.lookback,
                    "mean_x": [round(v, 10) for v in self.mean_x],
                },
            ),
        )

    @classmethod
    def fit_from_training_runs(
        cls,
        training_runs: Sequence[Sequence[Sequence[float]]],
        config: Optional[TemporalShadowConfig] = None,
    ) -> TemporalShadowBaseline:
        """Fit baseline exclusively from whole training nominal runs."""
        cfg = config or TemporalShadowConfig()
        if not training_runs:
            raise ValueError("training_runs must be non-empty")

        proj = CutAndProject5D.bi_injective(PrecisionMode.IEEE754_FLOAT64)
        rows = proj.rows_as_floats()
        u_rows = rows[:2]
        v_rows = rows[2:]
        facets = proj.facets_as_floats()
        facet_normals = tuple(n for n, _ in facets)
        facet_bounds = tuple(b for _, b in facets)

        parsed_runs: List[List[Tuple[float, float, float, float, float]]] = []
        all_x: List[Tuple[float, float, float, float, float]] = []
        all_dx: List[Tuple[float, float, float, float, float]] = []
        all_lag1: List[Tuple[float, ...]] = []

        for run in training_runs:
            if len(run) < 2:
                raise ValueError("each training run must contain at least 2 steps")
            parsed_run = [_require_vec5(x) for x in run]
            parsed_runs.append(parsed_run)
            all_x.extend(parsed_run)
            for idx in range(1, len(parsed_run)):
                prev, cur = parsed_run[idx - 1], parsed_run[idx]
                all_dx.append(
                    (
                        cur[0] - prev[0],
                        cur[1] - prev[1],
                        cur[2] - prev[2],
                        cur[3] - prev[3],
                        cur[4] - prev[4],
                    )
                )
                all_lag1.append(cur + prev)

        if not any(len(r) >= cfg.lookback for r in parsed_runs):
            raise ValueError("at least one training run must have length >= lookback")

        mean_x, cov_x = _sample_cov(all_x, 5)
        inv_cov_x = _invert_spd_matrix(cov_x, ridge=cfg.ridge)
        _, cov_dx = _sample_cov(all_dx, 5)
        mean_lag1, cov_lag1 = _sample_cov(all_lag1, 10)
        inv_cov_lag1 = _invert_spd_matrix(cov_lag1, ridge=cfg.ridge)

        mean_u = _mat_vec(u_rows, mean_x)
        mean_y = _mat_vec(v_rows, mean_x)
        cov_u = _mat_mul(_mat_mul(u_rows, cov_x), _transpose(u_rows))
        cov_y = _mat_mul(_mat_mul(v_rows, cov_x), _transpose(v_rows))
        inv_sqrt_cov_u = _sym_inv_sqrt(cov_u, ridge=cfg.ridge)
        inv_sqrt_cov_y = _sym_inv_sqrt(cov_y, ridge=cfg.ridge)

        cov_du = _mat_mul(_mat_mul(u_rows, cov_dx), _transpose(u_rows))
        cov_dy = _mat_mul(_mat_mul(v_rows, cov_dx), _transpose(v_rows))
        inv_sqrt_cov_du = _sym_inv_sqrt(cov_du, ridge=cfg.ridge)
        inv_sqrt_cov_dy = _sym_inv_sqrt(cov_dy, ridge=cfg.ridge)

        # Estimate nominal step co-movement E[d_u * d_y^T] on training sequences
        cross_sum = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        for dx in all_dx:
            du = _mat_vec(inv_sqrt_cov_du, _mat_vec(u_rows, dx))
            dy = _mat_vec(inv_sqrt_cov_dy, _mat_vec(v_rows, dx))
            for i in range(2):
                for j in range(3):
                    cross_sum[i][j] += du[i] * dy[j]
        denom = float(len(all_dx))
        train_diff_cross_cov = tuple(
            tuple(cross_sum[i][j] / denom for j in range(3)) for i in range(2)
        )

        # Compute training feature distributions for frozen standardization
        provisional = cls(
            config=cfg,
            u_rows=u_rows,
            v_rows=v_rows,
            facet_normals=facet_normals,
            facet_bounds=facet_bounds,
            mean_x=mean_x,
            inv_cov_x=inv_cov_x,
            mean_u=mean_u,
            inv_sqrt_cov_u=inv_sqrt_cov_u,
            mean_y=mean_y,
            inv_sqrt_cov_y=inv_sqrt_cov_y,
            inv_sqrt_cov_du=inv_sqrt_cov_du,
            inv_sqrt_cov_dy=inv_sqrt_cov_dy,
            mean_lag1=mean_lag1,
            inv_cov_lag1=inv_cov_lag1,
            train_diff_cross_cov=train_diff_cross_cov,
            norm_perp=(0.0, 1.0),
            norm_par=(0.0, 1.0),
            norm_couple=(0.0, 1.0),
            norm_temporal_cov=(0.0, 1.0),
        )

        perp_vals: List[float] = []
        par_vals: List[float] = []
        couple_vals: List[float] = []
        tcov_vals: List[float] = []

        for run in parsed_runs:
            mon = TemporalShadowMonitor(provisional)
            for step, vec in enumerate(run):
                raw_stats = mon._raw_window_components(vec)
                if step >= cfg.lookback - 1:
                    perp_vals.append(raw_stats[1])
                    par_vals.append(raw_stats[2])
                    couple_vals.append(raw_stats[3])
                    tcov_vals.append(raw_stats[4])

        return cls(
            config=cfg,
            u_rows=u_rows,
            v_rows=v_rows,
            facet_normals=facet_normals,
            facet_bounds=facet_bounds,
            mean_x=mean_x,
            inv_cov_x=inv_cov_x,
            mean_u=mean_u,
            inv_sqrt_cov_u=inv_sqrt_cov_u,
            mean_y=mean_y,
            inv_sqrt_cov_y=inv_sqrt_cov_y,
            inv_sqrt_cov_du=inv_sqrt_cov_du,
            inv_sqrt_cov_dy=inv_sqrt_cov_dy,
            mean_lag1=mean_lag1,
            inv_cov_lag1=inv_cov_lag1,
            train_diff_cross_cov=train_diff_cross_cov,
            norm_perp=_mean_and_std(perp_vals),
            norm_par=_mean_and_std(par_vals),
            norm_couple=_mean_and_std(couple_vals),
            norm_temporal_cov=_mean_and_std(tcov_vals),
        )

    def with_thresholds(
        self,
        *,
        coupled_threshold: float,
        uncoupled_threshold: float,
        temporal_cov_threshold: float,
        static_zonotope_threshold: float,
    ) -> TemporalShadowBaseline:
        cfg = TemporalShadowConfig(
            lookback=self.config.lookback,
            ridge=self.config.ridge,
            coupled_threshold=coupled_threshold,
            uncoupled_threshold=uncoupled_threshold,
            temporal_cov_threshold=temporal_cov_threshold,
            static_zonotope_threshold=static_zonotope_threshold,
        )
        return TemporalShadowBaseline(
            config=cfg,
            u_rows=self.u_rows,
            v_rows=self.v_rows,
            facet_normals=self.facet_normals,
            facet_bounds=self.facet_bounds,
            mean_x=self.mean_x,
            inv_cov_x=self.inv_cov_x,
            mean_u=self.mean_u,
            inv_sqrt_cov_u=self.inv_sqrt_cov_u,
            mean_y=self.mean_y,
            inv_sqrt_cov_y=self.inv_sqrt_cov_y,
            inv_sqrt_cov_du=self.inv_sqrt_cov_du,
            inv_sqrt_cov_dy=self.inv_sqrt_cov_dy,
            mean_lag1=self.mean_lag1,
            inv_cov_lag1=self.inv_cov_lag1,
            train_diff_cross_cov=self.train_diff_cross_cov,
            norm_perp=self.norm_perp,
            norm_par=self.norm_par,
            norm_couple=self.norm_couple,
            norm_temporal_cov=self.norm_temporal_cov,
        )


@dataclass(frozen=True)
class TemporalShadowObservation:
    """Non-authorizing advisory shadow telemetry record."""

    step_index: int
    zonotope_gauge: float
    perp_window_energy: float
    parallel_window_energy: float
    coupling_shift: float
    coupled_score: float
    uncoupled_score: float
    temporal_cov_score: float
    coupled_alert: bool
    uncoupled_alert: bool
    temporal_cov_alert: bool
    static_zonotope_alert: bool
    advisory_only: bool = field(init=False, default=True)
    execution_authority: bool = field(init=False, default=False)
    audit_digest: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "audit_digest",
            canonical_fingerprint(
                "temporal-shadow-observation/v1",
                {
                    "step": self.step_index,
                    "coupled": round(self.coupled_score, 8),
                    "uncoupled": round(self.uncoupled_score, 8),
                    "temporal_cov": round(self.temporal_cov_score, 8),
                    "static_gauge": round(self.zonotope_gauge, 8),
                    "advisory_only": self.advisory_only,
                    "execution_authority": self.execution_authority,
                },
            ),
        )


class TemporalShadowMonitor:
    """Strictly causal shadow-mode temporal geometry telemetry observer."""

    def __init__(self, baseline: TemporalShadowBaseline) -> None:
        self.baseline = baseline
        w = baseline.config.lookback
        self._step: int = 0
        self._x_buf: Deque[Tuple[float, ...]] = deque(maxlen=w)
        self._du_white_buf: Deque[Tuple[float, ...]] = deque(maxlen=w - 1)
        self._dy_white_buf: Deque[Tuple[float, ...]] = deque(maxlen=w - 1)
        self._gauge_sq_buf: Deque[float] = deque(maxlen=w)
        self._par_norm_sq_buf: Deque[float] = deque(maxlen=w)
        self._lag1_mahal_buf: Deque[float] = deque(maxlen=w - 1)
        self.telemetry_log: List[TemporalShadowObservation] = []

    def _raw_window_components(
        self, vec: Tuple[float, float, float, float, float]
    ) -> Tuple[float, float, float, float, float]:
        b = self.baseline
        u_raw = _mat_vec(b.u_rows, vec)
        y_raw = _mat_vec(b.v_rows, vec)
        gauge = max(
            abs(n[0] * y_raw[0] + n[1] * y_raw[1] + n[2] * y_raw[2]) / bnd
            for n, bnd in zip(b.facet_normals, b.facet_bounds)
        )
        du_cent = tuple(u_raw[i] - b.mean_u[i] for i in range(2))
        u_w = _mat_vec(b.inv_sqrt_cov_u, du_cent)

        if self._x_buf:
            prev_x = self._x_buf[-1]
            dx_step = tuple(vec[i] - prev_x[i] for i in range(5))
            self._du_white_buf.append(
                _mat_vec(b.inv_sqrt_cov_du, _mat_vec(b.u_rows, dx_step))
            )
            self._dy_white_buf.append(
                _mat_vec(b.inv_sqrt_cov_dy, _mat_vec(b.v_rows, dx_step))
            )
            lag1_cent = tuple((vec + prev_x)[i] - b.mean_lag1[i] for i in range(10))
            inv_lag1 = _mat_vec(b.inv_cov_lag1, lag1_cent)
            self._lag1_mahal_buf.append(sum(a * c for a, c in zip(lag1_cent, inv_lag1)))

        self._x_buf.append(vec)
        self._gauge_sq_buf.append(gauge * gauge)
        self._par_norm_sq_buf.append(u_w[0] * u_w[0] + u_w[1] * u_w[1])

        w_len = len(self._gauge_sq_buf)
        perp_e = sum(self._gauge_sq_buf) / w_len
        par_e = sum(self._par_norm_sq_buf) / w_len

        # Cross-projection co-movement shift over causal window
        n_diffs = len(self._du_white_buf)
        if n_diffs >= 1:
            cross = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
            for du, dy in zip(self._du_white_buf, self._dy_white_buf):
                cross[0][0] += du[0] * dy[0]
                cross[0][1] += du[0] * dy[1]
                cross[0][2] += du[0] * dy[2]
                cross[1][0] += du[1] * dy[0]
                cross[1][1] += du[1] * dy[1]
                cross[1][2] += du[1] * dy[2]
            couple_shift = 0.0
            for i in range(2):
                for j in range(3):
                    diff_ij = (cross[i][j] / n_diffs) - b.train_diff_cross_cov[i][j]
                    couple_shift += diff_ij * diff_ij
            lag1_cov_e = sum(self._lag1_mahal_buf) / n_diffs
        else:
            couple_shift = 0.0
            lag1_cov_e = 0.0

        return gauge, perp_e, par_e, couple_shift, lag1_cov_e

    def observe(self, x_t: Sequence[float]) -> TemporalShadowObservation:
        """Observe one 5D step causally and record an advisory shadow entry."""
        vec = _require_vec5(x_t)
        gauge, perp_e, par_e, couple_shift, lag1_cov_e = self._raw_window_components(
            vec
        )
        b = self.baseline
        z_perp = (perp_e - b.norm_perp[0]) / b.norm_perp[1]
        z_par = (par_e - b.norm_par[0]) / b.norm_par[1]
        z_couple = (couple_shift - b.norm_couple[0]) / b.norm_couple[1]

        coupled_score = (z_perp + z_par + z_couple) / math.sqrt(3.0)
        uncoupled_score = (z_perp + z_par) / math.sqrt(2.0)
        temporal_cov_score = (
            lag1_cov_e - b.norm_temporal_cov[0]
        ) / b.norm_temporal_cov[1]

        cfg = b.config
        obs = TemporalShadowObservation(
            step_index=self._step,
            zonotope_gauge=gauge,
            perp_window_energy=perp_e,
            parallel_window_energy=par_e,
            coupling_shift=couple_shift,
            coupled_score=coupled_score,
            uncoupled_score=uncoupled_score,
            temporal_cov_score=temporal_cov_score,
            coupled_alert=coupled_score > cfg.coupled_threshold,
            uncoupled_alert=uncoupled_score > cfg.uncoupled_threshold,
            temporal_cov_alert=temporal_cov_score > cfg.temporal_cov_threshold,
            static_zonotope_alert=gauge > cfg.static_zonotope_threshold,
        )
        self._step += 1
        self.telemetry_log.append(obs)
        return obs
