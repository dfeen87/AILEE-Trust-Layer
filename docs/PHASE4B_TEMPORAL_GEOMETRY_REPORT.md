# Phase 4B — Shadow-Mode Temporal Geometry Evaluation Report

**Branch:** `research/phase4b-temporal-geometry`  
**Module:** `ailee/domains/wallet_governance/temporal_shadow.py` (`TemporalShadowMonitor`, `TemporalShadowBaseline`, `TemporalShadowConfig`, `TemporalShadowObservation`)  
**Benchmark & Archives:** `scripts/phase4b_temporal_geometry_benchmark.py`, `benchmarks/phase4b_temporal_results.json`, `benchmarks/phase4b_temporal_summary.csv`  
**Classification:** **Experimental, offline, advisory shadow-mode telemetry ONLY.** Cannot authorize or block transactions, clear containment, modify `WalletLedgerState`, or inspect keys/seeds/nonces.

---

## 1. Research Question & Experimental Design

**Question:** Over causal sequences of 5D wallet operational vectors $x_t = (c_t, q_t, i_t, p_t, t_t)$, does scoring how the Krüger–Feeney parallel ($u_t \in E_\parallel^2$) and perpendicular ($y_t \in E_\perp^3$) projections move together over time provide earlier warning at the same false-alarm rate?

### 1.1 Matched Causal Models (Identical 5D Inputs & Lookback $W = 16$)
Using `CutAndProject5D.bi_injective` (`R^5 = E_parallel^2 + E_perp^3`) with zero added dimensions or precision escalation:
1. **`kf_temporal_coupled`:** Causal rolling window $\mathcal{W}_t$ standardized exclusively from training-run moments:
   - Windowed perpendicular zonotope energy $\frac{1}{|\mathcal{W}_t|} \sum_{s \in \mathcal{W}_t} \mu_W(y_s)^2$,
   - Windowed whitened parallel energy $\frac{1}{|\mathcal{W}_t|} \sum_{s \in \mathcal{W}_t} \|\tilde{u}_s\|_2^2$,
   - Cross-projection step co-movement shift $\bigl\|\widehat{\mathrm{Cov}}_{\mathcal{W}_t}(\Delta \tilde{u}, \Delta \tilde{y}) - \widehat{\mathrm{Cov}}_{\text{train}}(\Delta \tilde{u}, \Delta \tilde{y})\bigr\|_F^2$.
2. **`kf_uncoupled_ablation`:** Identical score with the cross-projection coupling term removed (windowed perpendicular + parallel energy only).
3. **`temporal_covariance_baseline`:** Rolling-window mean of 10D lag-1 temporal Mahalanobis energy over $(x_s, x_{s-1})$ fitted on training runs using the exact same 5D inputs and lookback $W$.
4. **`static_zonotope_5d`:** Pointwise 5D zonotope gauge $\mu_W(y_t)$.

### 1.2 Leakage-Free Whole-Run Protocol & Confounders
- **Whole-run splits (zero overlapping windows):** Per seed (10 seeds: `20260901`–`20260910`), `120` nominal training runs, `200` separate nominal calibration runs, `200` unseen nominal evaluation runs, and `80` unseen anomalous runs per scenario × 4 scenarios (`320` anomalous runs/seed; `SEQ_LEN = 160`, evaluated from `t >= 15`).
- **Normal drift & benign spikes:** Training, calibration, and unseen nominal runs all include slow sinusoidal operational drift (`amp ∈ [0.03, 0.11]`) and 1–2 short benign transient spikes (`1–2` steps, `mag ∈ [0.24, 0.38]`, probability `0.85` per nominal run).
- **Matched frozen calibration budget:** For each seed, thresholds are frozen from the separate calibration runs at the `5%` nominal-run false-alarm budget (`CAL_RUN_FA_BUDGET = 0.05` on per-run max scores) before evaluating any unseen sequence.
- **Exact parity:** Pure-stdlib `TemporalShadowMonitor` matches vectorized NumPy evaluation within `1.80e-14` max absolute difference.

### 1.3 Reproduction Command
```sh
python -m scripts.phase4b_temporal_geometry_benchmark \
  --output-json benchmarks/phase4b_temporal_results.json \
  --output-csv benchmarks/phase4b_temporal_summary.csv
```

---

## 2. Empirical Results (`benchmarks/phase4b_temporal_results.json`, 10 Seeds)

### 2.1 Achieved False Alarms on Unseen Nominal Runs (With Normal Drift + Benign Spikes)
Values are 10-seed means ± SD (`FA Ep / 1k` = distinct contiguous alert episodes per 1,000 evaluated nominal steps).

| Model | Unseen Run FAR (Mean ± SD) | Unseen FA Ep / 1k Steps (Mean ± SD) | Unseen FA Steps / 1k |
| --- | ---: | ---: | ---: |
| `kf_temporal_coupled` | 4.80% ± 0.95% | 0.3621 ± 0.0675 | 2.7517 |
| `kf_uncoupled_ablation` | 5.25% ± 2.10% | 0.4103 ± 0.1806 | 2.4586 |
| `temporal_covariance_baseline` | 5.60% ± 1.58% | 0.4517 ± 0.1412 | 2.8000 |
| `static_zonotope_5d` | 4.70% ± 2.12% | 0.3310 ± 0.1578 | 0.4000 |

### 2.2 Unseen Anomaly Scenarios (800 Runs per Scenario Pooled Across 10 Seeds)
`TTFA (Detected)` = mean steps from onset $t_0$ to first alert on detected runs; `Censored TTFA` = mean across all runs treating missed runs as horizon $T - t_0$.

| Scenario | Model | Detection Rate (Mean ± SD) | Misses / 800 | TTFA Detected (Mean ± SD) | Censored TTFA (Mean ± SD) |
| --- | --- | ---: | ---: | ---: | ---: |
| `adaptive_parallel_evasion_drift` | `kf_temporal_coupled` | 93.87% ± 3.41% | 49 | 40.92 ± 2.47 | 43.75 ± 3.55 |
|  | **`kf_uncoupled_ablation`** | **99.75% ± 0.53%** | **2** | **32.20 ± 2.44** | **32.32 ± 2.45** |
|  | `temporal_covariance_baseline` | 93.62% ± 4.19% | 51 | 41.33 ± 2.59 | 44.28 ± 4.01 |
|  | `static_zonotope_5d` | 0.00% ± 0.00% | 800 | n/a | 92.55 ± 1.11 |
| `coupled_parallel_perp_ramp` | `kf_temporal_coupled` | 67.12% ± 9.34% | 263 | 50.05 ± 2.90 | 63.36 ± 4.94 |
|  | **`kf_uncoupled_ablation`** | **94.00% ± 3.72%** | **48** | **40.52 ± 2.57** | **43.42 ± 2.83** |
|  | `temporal_covariance_baseline` | 70.50% ± 4.57% | 236 | 49.45 ± 2.78 | 61.53 ± 3.48 |
|  | `static_zonotope_5d` | 6.25% ± 3.86% | 750 | 57.15 ± 14.89 | 89.51 ± 2.23 |
| `sustained_low_amp_shift` | `kf_temporal_coupled` | 23.62% ± 8.81% | 611 | 59.71 ± 3.97 | 83.99 ± 2.41 |
|  | **`kf_uncoupled_ablation`** | **60.88% ± 8.25%** | **313** | **52.82 ± 4.03** | **67.10 ± 4.28** |
|  | `temporal_covariance_baseline` | 30.50% ± 7.27% | 556 | 56.28 ± 3.48 | 80.83 ± 2.37 |
|  | `static_zonotope_5d` | 7.00% ± 5.93% | 744 | 57.92 ± 15.89 | 89.55 ± 2.35 |
| `correlation_inversion_drift` | `kf_temporal_coupled` | 0.63% ± 0.88% | 795 | 30.50 ± 18.16 | 90.35 ± 1.66 |
|  | `kf_uncoupled_ablation` | 7.25% ± 4.56% | 742 | 45.60 ± 19.42 | 87.65 ± 2.28 |
|  | `temporal_covariance_baseline` | 1.63% ± 1.19% | 787 | 28.62 ± 27.27 | 89.81 ± 1.46 |
|  | `static_zonotope_5d` | 2.00% ± 3.45% | 784 | 39.43 ± 7.40 | 89.77 ± 2.07 |

### 2.3 Paired Cross-Seed Deltas (Pooled Across All 4 Scenarios, `N = 10` Seeds)
Negative $\Delta \text{Detection}$ and positive $\Delta \text{Censored TTFA}$ indicate `kf_temporal_coupled` performed **worse / slower** than the comparator.

| Comparison | $\Delta$ Detection (Mean ± SD) | Median (IQR) | $\Delta$ Censored TTFA (Mean ± SD) | Median (IQR) | $\Delta$ FA Ep/1k (Mean ± SD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `coupled - kf_uncoupled_ablation` | **-19.16% ± 4.73%** | -19.22% (7.34%) | **+12.74 ± 2.93 steps** | +12.28 (4.12) | -0.048 ± 0.199 |
| `coupled - temporal_covariance_baseline` | **-2.75% ± 3.96%** | -2.19% (5.39%) | **+1.25 ± 2.02 steps** | +1.30 (2.84) | -0.090 ± 0.154 |
| `coupled - static_zonotope_5d` | +42.50% ± 4.73% | +42.34% (8.13%) | -19.98 ± 2.61 steps | -19.94 (3.42) | +0.031 ± 0.169 |

### 2.4 Per-Seed Summary (Pooled Across 320 Anomaly Runs & 200 Unseen Nominal Runs per Seed)
| Seed | `kf_coupled` Det (Miss, cTTFA, FA/1k) | `kf_uncoupled` Det (Miss, cTTFA, FA/1k) | `temporal_cov` Det (Miss, cTTFA, FA/1k) | `static_zono` Det (Miss, cTTFA, FA/1k) |
| --- | --- | --- | --- | --- |
| `20260901` | 41.88% (186, 71.52, 0.276) | **67.19%** (105, 54.75, 0.448) | 43.12% (182, 71.16, 0.414) | 5.94% (301, 88.97, 0.483) |
| `20260902` | 41.25% (188, 72.82, 0.310) | **63.75%** (116, 58.07, 0.517) | 47.19% (169, 69.76, 0.379) | 3.44% (309, 89.91, 0.103) |
| `20260903` | 41.25% (188, 73.31, 0.414) | **66.87%** (106, 56.68, 0.655) | 50.62% (158, 68.36, 0.379) | 2.50% (312, 91.03, 0.379) |
| `20260904` | 40.62% (190, 72.75, 0.379) | **62.19%** (121, 59.77, 0.483) | 47.81% (167, 69.88, 0.621) | 2.19% (313, 90.96, 0.483) |
| `20260905` | 48.12% (166, 69.49, 0.379) | **65.00%** (112, 58.58, 0.448) | 48.13% (166, 71.21, 0.448) | 7.81% (295, 88.72, 0.586) |
| `20260906` | 54.69% (145, 64.03, 0.310) | **68.44%** (101, 53.25, 0.655) | 55.00% (144, 62.96, 0.690) | 6.25% (300, 89.69, 0.379) |
| `20260907` | 48.75% (164, 69.84, 0.345) | **62.19%** (121, 60.75, 0.138) | 51.87% (154, 68.30, 0.552) | 1.88% (314, 91.33, 0.138) |
| `20260908` | 50.00% (160, 68.86, 0.345) | **64.69%** (113, 59.96, 0.207) | 50.00% (160, 69.67, 0.345) | 4.06% (307, 90.20, 0.241) |
| `20260909` | 49.37% (162, 70.15, 0.345) | **65.31%** (111, 58.56, 0.241) | 45.62% (174, 70.64, 0.207) | 1.25% (316, 91.15, 0.241) |
| `20260910` | 47.19% (169, 70.85, 0.517) | **69.06%** (99, 55.85, 0.310) | 51.25% (156, 69.21, 0.483) | 2.81% (311, 91.50, 0.276) |

---

## 3. Verdict & Engineering Disposition

**Negative result preserved; score kept strictly out of the execution path:**
1. **Cross-projection coupling hurt performance on 10/10 seeds:** Removing cross-projection coupling (`kf_uncoupled_ablation`) improved event detection by `+19.16% ± 4.73%` and lowered censored time-to-first-alert by `12.74 ± 2.93` steps relative to `kf_temporal_coupled` at matched calibration budget. Step-difference cross-covariance (`Delta u * Delta y^T`) amplifies variance from short 1–2 step benign spikes during calibration, raising the frozen threshold and delaying sustained-anomaly detection.
2. **No consistent advantage over temporal covariance:** `kf_temporal_coupled` also trailed `temporal_covariance_baseline` (`-2.75% ± 3.96%` detection, `+1.25 ± 2.02` steps censored TTFA).
3. **Why temporal models beat `static_zonotope_5d`:** Rolling temporal averaging dilutes 1–2 step benign spikes and includes $E_\parallel^2$ state energy—an effect already captured by `kf_uncoupled_ablation` (and rolling state covariance) without cross-projection coupling.
4. **Disposition:** `TemporalShadowMonitor` remains **strictly advisory research telemetry** with zero say over transaction authorization, containment release, or key/nonce generation.
