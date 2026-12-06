# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 4C experimental spike-resistant shadow-mode temporal geometry monitor.

Advisory telemetry ONLY (separated from Phase 4B baseline module):
  - Implements ONE single variant: clipping whitened projected step differences
    (du_s, dy_s) to training-fitted quantile bounds before computing the
    cross-projection coupling shift.
  - Preserves the exact bi-injective 5D Kruger-Feeney construction, uncoupled
    ablation, original coupled score, and 10D lag-1 temporal covariance baseline.
  - Cannot authorize or block transactions, clear containment, modify
    WalletLedgerState, or inspect keys/nonces.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence, Tuple

from .contracts import canonical_fingerprint
from .temporal_shadow import (
    TemporalShadowBaseline,
    TemporalShadowConfig,
    TemporalShadowMonitor,
    _is_finite_real,
    _mat_vec,
    _mean_and_std,
    _require_vec5,
)

PHASE4C_POLICY_ID = "ailee/wallet-temporal-shadow-phase4c/experimental/v1"


def _linear_quantile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("values must be non-empty")
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return max(1e-8, s[lo] * (1.0 - frac) + s[hi] * frac)


def _clip_vec(vec: Tuple[float, ...], bounds: Tuple[float, ...]) -> Tuple[float, ...]:
    return tuple(max(-b, min(b, v)) for v, b in zip(vec, bounds))


@dataclass(frozen=True)
class ClippedTemporalShadowConfig:
    """Frozen configuration for the Phase 4C clipped-step coupled variant."""

    lookback: int = 16
    ridge: float = 1e-5
    clip_quantile: float = 0.99
    coupled_clipped_threshold: float = float("inf")
    coupled_threshold: float = float("inf")
    uncoupled_threshold: float = float("inf")
    temporal_cov_threshold: float = float("inf")
    experimental_only: bool = field(init=False, default=True)
    authorizing: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        if type(self.lookback) is not int or self.lookback < 2:
            raise ValueError("lookback must be an integer >= 2")
        if not _is_finite_real(self.ridge) or self.ridge <= 0.0:
            raise ValueError("ridge must be a positive finite float")
        if not _is_finite_real(self.clip_quantile) or not (
            0.5 <= self.clip_quantile < 1.0
        ):
            raise ValueError("clip_quantile must lie in [0.5, 1.0)")


@dataclass(frozen=True)
class ClippedTemporalShadowBaseline:
    """Training-run-only baseline with frozen step-difference clip bounds."""

    config: ClippedTemporalShadowConfig
    base: TemporalShadowBaseline
    clip_bounds_du: Tuple[float, float]
    clip_bounds_dy: Tuple[float, float, float]
    train_diff_cross_cov_clipped: Tuple[Tuple[float, ...], ...]
    norm_couple_clipped: Tuple[float, float]
    baseline_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "baseline_id",
            canonical_fingerprint(
                "clipped-temporal-shadow-baseline/v1",
                {
                    "policy_id": PHASE4C_POLICY_ID,
                    "base_id": self.base.baseline_id,
                    "clip_quantile": self.config.clip_quantile,
                    "clip_bounds_du": [round(v, 8) for v in self.clip_bounds_du],
                    "clip_bounds_dy": [round(v, 8) for v in self.clip_bounds_dy],
                },
            ),
        )

    @classmethod
    def fit_from_training_runs(
        cls,
        training_runs: Sequence[Sequence[Sequence[float]]],
        config: Optional[ClippedTemporalShadowConfig] = None,
    ) -> ClippedTemporalShadowBaseline:
        """Fit both base statistics and step-clipping bounds from training runs only."""
        cfg = config or ClippedTemporalShadowConfig()
        base_cfg = TemporalShadowConfig(
            lookback=cfg.lookback,
            ridge=cfg.ridge,
            coupled_threshold=cfg.coupled_threshold,
            uncoupled_threshold=cfg.uncoupled_threshold,
            temporal_cov_threshold=cfg.temporal_cov_threshold,
        )
        base = TemporalShadowBaseline.fit_from_training_runs(training_runs, base_cfg)

        du_abs: Tuple[List[float], List[float]] = ([], [])
        dy_abs: Tuple[List[float], List[float], List[float]] = ([], [], [])
        parsed_runs: List[List[Tuple[float, float, float, float, float]]] = []
        raw_du_runs: List[List[Tuple[float, ...]]] = []
        raw_dy_runs: List[List[Tuple[float, ...]]] = []

        for run in training_runs:
            parsed = [_require_vec5(x) for x in run]
            parsed_runs.append(parsed)
            du_seq: List[Tuple[float, ...]] = []
            dy_seq: List[Tuple[float, ...]] = []
            for idx in range(1, len(parsed)):
                prev, cur = parsed[idx - 1], parsed[idx]
                dx = tuple(cur[k] - prev[k] for k in range(5))
                du = _mat_vec(base.inv_sqrt_cov_du, _mat_vec(base.u_rows, dx))
                dy = _mat_vec(base.inv_sqrt_cov_dy, _mat_vec(base.v_rows, dx))
                du_seq.append(du)
                dy_seq.append(dy)
                du_abs[0].append(abs(du[0]))
                du_abs[1].append(abs(du[1]))
                dy_abs[0].append(abs(dy[0]))
                dy_abs[1].append(abs(dy[1]))
                dy_abs[2].append(abs(dy[2]))
            raw_du_runs.append(du_seq)
            raw_dy_runs.append(dy_seq)

        clip_bounds_du = (
            _linear_quantile(du_abs[0], cfg.clip_quantile),
            _linear_quantile(du_abs[1], cfg.clip_quantile),
        )
        clip_bounds_dy = (
            _linear_quantile(dy_abs[0], cfg.clip_quantile),
            _linear_quantile(dy_abs[1], cfg.clip_quantile),
            _linear_quantile(dy_abs[2], cfg.clip_quantile),
        )

        # Compute training nominal cross-covariance on clipped step differences
        cross_sum = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        n_diffs_total = 0
        for du_seq, dy_seq in zip(raw_du_runs, raw_dy_runs):
            for du, dy in zip(du_seq, dy_seq):
                du_c = _clip_vec(du, clip_bounds_du)
                dy_c = _clip_vec(dy, clip_bounds_dy)
                n_diffs_total += 1
                for i in range(2):
                    for j in range(3):
                        cross_sum[i][j] += du_c[i] * dy_c[j]
        train_cross_clipped = tuple(
            tuple(cross_sum[i][j] / max(1, n_diffs_total) for j in range(3))
            for i in range(2)
        )

        provisional = cls(
            config=cfg,
            base=base,
            clip_bounds_du=clip_bounds_du,
            clip_bounds_dy=clip_bounds_dy,
            train_diff_cross_cov_clipped=train_cross_clipped,
            norm_couple_clipped=(0.0, 1.0),
        )

        clipped_couple_vals: List[float] = []
        for parsed in parsed_runs:
            mon = ClippedTemporalShadowMonitor(provisional)
            for step, vec in enumerate(parsed):
                c_val = mon._step_clipped_couple_shift(vec)
                if step >= cfg.lookback - 1:
                    clipped_couple_vals.append(c_val)

        return cls(
            config=cfg,
            base=base,
            clip_bounds_du=clip_bounds_du,
            clip_bounds_dy=clip_bounds_dy,
            train_diff_cross_cov_clipped=train_cross_clipped,
            norm_couple_clipped=_mean_and_std(clipped_couple_vals),
        )

    def with_thresholds(
        self,
        *,
        coupled_clipped_threshold: float,
        coupled_threshold: float,
        uncoupled_threshold: float,
        temporal_cov_threshold: float,
    ) -> ClippedTemporalShadowBaseline:
        cfg = ClippedTemporalShadowConfig(
            lookback=self.config.lookback,
            ridge=self.config.ridge,
            clip_quantile=self.config.clip_quantile,
            coupled_clipped_threshold=coupled_clipped_threshold,
            coupled_threshold=coupled_threshold,
            uncoupled_threshold=uncoupled_threshold,
            temporal_cov_threshold=temporal_cov_threshold,
        )
        updated_base = self.base.with_thresholds(
            coupled_threshold=coupled_threshold,
            uncoupled_threshold=uncoupled_threshold,
            temporal_cov_threshold=temporal_cov_threshold,
            static_zonotope_threshold=float("inf"),
        )
        return ClippedTemporalShadowBaseline(
            config=cfg,
            base=updated_base,
            clip_bounds_du=self.clip_bounds_du,
            clip_bounds_dy=self.clip_bounds_dy,
            train_diff_cross_cov_clipped=self.train_diff_cross_cov_clipped,
            norm_couple_clipped=self.norm_couple_clipped,
        )


@dataclass(frozen=True)
class ClippedTemporalShadowObservation:
    """Advisory shadow observation comparing clipped and unclipped coupled scores."""

    step_index: int
    coupled_clipped_score: float
    coupled_score: float
    uncoupled_score: float
    temporal_cov_score: float
    coupling_shift_clipped: float
    coupled_clipped_alert: bool
    coupled_alert: bool
    uncoupled_alert: bool
    temporal_cov_alert: bool
    advisory_only: bool = field(init=False, default=True)
    execution_authority: bool = field(init=False, default=False)
    audit_digest: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "audit_digest",
            canonical_fingerprint(
                "clipped-temporal-shadow-observation/v1",
                {
                    "step": self.step_index,
                    "coupled_clipped": round(self.coupled_clipped_score, 8),
                    "coupled": round(self.coupled_score, 8),
                    "uncoupled": round(self.uncoupled_score, 8),
                    "temporal_cov": round(self.temporal_cov_score, 8),
                    "advisory_only": self.advisory_only,
                    "execution_authority": self.execution_authority,
                },
            ),
        )


class ClippedTemporalShadowMonitor:
    """Causal advisory monitor for the Phase 4C clipped-step coupled variant."""

    def __init__(self, baseline: ClippedTemporalShadowBaseline) -> None:
        self.baseline = baseline
        self._base_mon = TemporalShadowMonitor(baseline.base)
        w = baseline.config.lookback
        self._prev_vec: Optional[Tuple[float, float, float, float, float]] = None
        self._du_clip_buf: Deque[Tuple[float, ...]] = deque(maxlen=w - 1)
        self._dy_clip_buf: Deque[Tuple[float, ...]] = deque(maxlen=w - 1)
        self.telemetry_log: List[ClippedTemporalShadowObservation] = []

    def _step_clipped_couple_shift(
        self, vec: Tuple[float, float, float, float, float]
    ) -> float:
        b = self.baseline
        if self._prev_vec is not None:
            dx = tuple(vec[i] - self._prev_vec[i] for i in range(5))
            du = _mat_vec(b.base.inv_sqrt_cov_du, _mat_vec(b.base.u_rows, dx))
            dy = _mat_vec(b.base.inv_sqrt_cov_dy, _mat_vec(b.base.v_rows, dx))
            self._du_clip_buf.append(_clip_vec(du, b.clip_bounds_du))
            self._dy_clip_buf.append(_clip_vec(dy, b.clip_bounds_dy))
        self._prev_vec = vec

        n_diffs = len(self._du_clip_buf)
        if n_diffs < 1:
            return 0.0
        cross = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        for du_c, dy_c in zip(self._du_clip_buf, self._dy_clip_buf):
            cross[0][0] += du_c[0] * dy_c[0]
            cross[0][1] += du_c[0] * dy_c[1]
            cross[0][2] += du_c[0] * dy_c[2]
            cross[1][0] += du_c[1] * dy_c[0]
            cross[1][1] += du_c[1] * dy_c[1]
            cross[1][2] += du_c[1] * dy_c[2]
        shift = 0.0
        for i in range(2):
            for j in range(3):
                diff_ij = (cross[i][j] / n_diffs) - b.train_diff_cross_cov_clipped[i][j]
                shift += diff_ij * diff_ij
        return shift

    def observe(self, x_t: Sequence[float]) -> ClippedTemporalShadowObservation:
        vec = _require_vec5(x_t)
        base_obs = self._base_mon.observe(vec)
        couple_clipped = self._step_clipped_couple_shift(vec)
        b = self.baseline
        z_perp = (base_obs.perp_window_energy - b.base.norm_perp[0]) / b.base.norm_perp[
            1
        ]
        z_par = (
            base_obs.parallel_window_energy - b.base.norm_par[0]
        ) / b.base.norm_par[1]
        z_couple_c = (
            couple_clipped - b.norm_couple_clipped[0]
        ) / b.norm_couple_clipped[1]
        coupled_clipped_score = (z_perp + z_par + z_couple_c) / math.sqrt(3.0)

        cfg = b.config
        obs = ClippedTemporalShadowObservation(
            step_index=base_obs.step_index,
            coupled_clipped_score=coupled_clipped_score,
            coupled_score=base_obs.coupled_score,
            uncoupled_score=base_obs.uncoupled_score,
            temporal_cov_score=base_obs.temporal_cov_score,
            coupling_shift_clipped=couple_clipped,
            coupled_clipped_alert=(
                coupled_clipped_score > cfg.coupled_clipped_threshold
            ),
            coupled_alert=base_obs.coupled_alert,
            uncoupled_alert=base_obs.uncoupled_alert,
            temporal_cov_alert=base_obs.temporal_cov_alert,
        )
        self.telemetry_log.append(obs)
        return obs
