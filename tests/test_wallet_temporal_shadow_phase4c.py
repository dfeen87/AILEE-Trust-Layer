# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 4C tests for spike-resistant clipped-step shadow temporal geometry."""

from __future__ import annotations

import math
import random

import pytest

from ailee.domains.wallet_governance import (
    ClippedTemporalShadowBaseline,
    ClippedTemporalShadowConfig,
    ClippedTemporalShadowMonitor,
)


def _training_runs(seed: int = 20261111, n_runs: int = 12, seq_len: int = 40) -> list:
    rng = random.Random(seed)
    runs = []
    for _ in range(n_runs):
        state = [0.0] * 5
        seq = []
        for _t in range(seq_len):
            eps = [rng.gauss(0.0, 0.05) for _ in range(5)]
            eps[1] += 0.4 * eps[0]
            state = [max(-0.9, min(0.9, 0.7 * s + e)) for s, e in zip(state, eps)]
            seq.append(tuple(state))
        runs.append(seq)
    return runs


def test_phase4c_clipped_monitor_causality_non_authority_and_spike_bounding():
    runs = _training_runs()
    cfg = ClippedTemporalShadowConfig(lookback=8, clip_quantile=0.99)
    assert cfg.experimental_only is True and cfg.authorizing is False
    base = ClippedTemporalShadowBaseline.fit_from_training_runs(runs, cfg)

    mon = ClippedTemporalShadowMonitor(base)
    assert not hasattr(mon, "authorize")
    assert not hasattr(mon, "execute")
    assert not hasattr(mon, "clear_with_authority")

    # Causality check: future step cannot alter past observations
    prefix = runs[0][:12]
    mon_a = ClippedTemporalShadowMonitor(base)
    mon_b = ClippedTemporalShadowMonitor(base)
    obs_a = [mon_a.observe(x) for x in prefix + runs[1][12:20]]
    obs_b = [
        mon_b.observe(x)
        for x in prefix + [(0.9, -0.9, 0.9, -0.9, 0.9) for _ in range(8)]
    ]
    for t in range(len(prefix)):
        assert obs_a[t].coupled_clipped_score == obs_b[t].coupled_clipped_score
        assert obs_a[t].coupled_score == obs_b[t].coupled_score
        assert obs_a[t].audit_digest == obs_b[t].audit_digest

    # Verify step-difference clipping bounds coupling response on a huge 1-step spike
    mon_norm = ClippedTemporalShadowMonitor(base)
    for x in runs[0][:10]:
        mon_norm.observe(x)
    spike_obs = mon_norm.observe((0.95, -0.95, 0.95, -0.95, 0.95))
    assert spike_obs.advisory_only is True
    assert spike_obs.execution_authority is False

    # Clipped coupling shift is strictly bounded by max possible outer product of bounds
    max_entry = sum(
        (b_u * b_y + abs(base.train_diff_cross_cov_clipped[i][j])) ** 2
        for i, b_u in enumerate(base.clip_bounds_du)
        for j, b_y in enumerate(base.clip_bounds_dy)
    )
    assert spike_obs.coupling_shift_clipped <= max_entry + 1e-9

    with pytest.raises(ValueError):
        ClippedTemporalShadowConfig(clip_quantile=1.0)
    with pytest.raises(ValueError):
        ClippedTemporalShadowConfig(clip_quantile=0.4)


def test_phase4c_vectorized_parity_when_numpy_available():
    np = pytest.importorskip("numpy")
    from scripts.phase4c_clipped_temporal_benchmark import _score_phase4c_vectorized

    runs = _training_runs(n_runs=6, seq_len=32)
    base = ClippedTemporalShadowBaseline.fit_from_training_runs(
        runs, ClippedTemporalShadowConfig(lookback=16, clip_quantile=0.99)
    )
    arr = np.asarray([runs[0]], dtype=np.float64)
    vec = _score_phase4c_vectorized(arr, base)
    mon = ClippedTemporalShadowMonitor(base)
    for t in range(len(runs[0])):
        obs = mon.observe(runs[0][t])
        assert math.isclose(
            obs.coupled_clipped_score,
            float(vec["kf_temporal_coupled_clipped"][0, t]),
            abs_tol=1e-10,
        )
        assert math.isclose(
            obs.coupled_score,
            float(vec["kf_temporal_coupled"][0, t]),
            abs_tol=1e-10,
        )
        assert math.isclose(
            obs.uncoupled_score,
            float(vec["kf_uncoupled_ablation"][0, t]),
            abs_tol=1e-10,
        )
        assert math.isclose(
            obs.temporal_cov_score,
            float(vec["temporal_covariance_baseline"][0, t]),
            abs_tol=1e-10,
        )
