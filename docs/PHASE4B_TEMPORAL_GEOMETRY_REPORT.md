# Phase 4B — Shadow-Mode Temporal Geometry Evaluation Report

- **Branch:** `research/phase4b-temporal-geometry`
- **Module:** [`ailee/domains/wallet_governance/temporal_shadow.py`](../ailee/domains/wallet_governance/temporal_shadow.py) (`TemporalShadowMonitor`, `TemporalShadowBaseline`, `TemporalShadowConfig`, `TemporalShadowObservation`)
- **Benchmark & Archives:** [`scripts/phase4b_temporal_geometry_benchmark.py`](../scripts/phase4b_temporal_geometry_benchmark.py), [`benchmarks/phase4b_temporal_results.json`](../benchmarks/phase4b_temporal_results.json), [`benchmarks/phase4b_temporal_summary.csv`](../benchmarks/phase4b_temporal_summary.csv)
- **Classification:** **Experimental, offline, advisory shadow-mode telemetry ONLY.** Cannot authorize or block transactions, clear containment, modify `WalletLedgerState`, or inspect keys/seeds/nonces.

---

## 1. Verdict Summary (Negative Result)

**Adding temporal cross-projection coupling (`kf_temporal_coupled`) did NOT improve warning speed or event detection over either its uncoupled ablation (`kf_uncoupled_ablation`) or the temporal covariance baseline (`temporal_covariance_baseline`):**
- Across all **10/10 seeds**, removing cross-projection coupling (`kf_uncoupled_ablation`) yielded higher pooled detection (`65.47%` vs. `46.31%`, a difference of **`-19.16 pp`** / `-29.3%` relative) and faster censored time to first alert (`57.62` vs. `70.36` steps, **`+12.74` steps slower** for `kf_temporal_coupled`).
- Compared with `temporal_covariance_baseline` (`10D` lag-1 `(x_t, x_{t-1})` rolling Mahalanobis), `kf_temporal_coupled` trailed by **`-2.75 pp`** in pooled detection (`46.31%` vs. `49.06%`, `-5.6%` relative) and **`+1.25` steps** in censored time to first alert (`70.36` vs. `69.11` steps).
- **Disposition:** Keep temporal geometry strictly as **non-authorizing research telemetry** with zero say over execution.

---

## 2. Research Question, Splits, & Metric Definitions

**Question:** Over causal sequences of 5D wallet operational vectors $x_t = (c_t, q_t, i_t, p_t, t_t)$, does scoring how the Krüger–Feeney parallel ($u_t \in E_\parallel^2$) and perpendicular ($y_t \in E_\perp^3$) projections move together over time warn earlier at a shared calibration false-alarm target?

### 2.1 Matched Causal Models (Identical 5D Inputs & Lookback $W = 16$)
Using `CutAndProject5D.bi_injective` (`R^5 = E_parallel^2 + E_perp^3`) with zero added dimensions or precision escalation:
1. **`kf_temporal_coupled`:** Causal rolling window $\mathcal{W}_t$ standardized exclusively from training-run moments:
   - Windowed perpendicular zonotope energy $\frac{1}{|\mathcal{W}_t|} \sum_{s \in \mathcal{W}_t} \mu_W(y_s)^2$,
   - Windowed whitened parallel energy $\frac{1}{|\mathcal{W}_t|} \sum_{s \in \mathcal{W}_t} \|\tilde{u}_s\|_2^2$,
   - Cross-projection step co-movement shift $\bigl\|\widehat{\mathrm{Cov}}_{\mathcal{W}_t}(\Delta \tilde{u}, \Delta \tilde{y}) - \widehat{\mathrm{Cov}}_{\text{train}}(\Delta \tilde{u}, \Delta \tilde{y})\bigr\|_F^2$.
2. **`kf_uncoupled_ablation`:** Identical score with the cross-projection coupling term removed (windowed perpendicular + parallel energy only).
3. **`temporal_covariance_baseline`:** Rolling-window mean of 10D lag-1 temporal Mahalanobis energy over $(x_s, x_{s-1})$ fitted on training runs using the exact same 5D inputs and lookback $W$.
4. **`static_zonotope_5d`:** Pointwise 5D zonotope gauge $\mu_W(y_t)$.

### 2.2 Leakage-Free Whole-Run Splits & Calibration Target vs. Held-Out Realized Rates
- **Whole-run splits (zero overlapping windows):** Per seed (10 seeds: `20260901`–`20260910`), `120` nominal training runs, `200` separate nominal calibration runs, `200` unseen nominal evaluation runs, and `80` unseen anomalous runs per scenario × 4 scenarios (`320` anomalous runs/seed; `SEQ_LEN = 160`, evaluated over steps `t ∈ [15, 159]`).
- **Normal drift & benign spikes:** Training, calibration, and unseen nominal runs all include slow sinusoidal operational drift (`amp ∈ [0.03, 0.11]`) and 1–2 short benign transient spikes (`1–2` steps, `mag ∈ [0.24, 0.38]`, probability `0.85` per nominal run).
- **Important distinction on false alarms:** All four methods shared a **5% calibration run-level false-alarm target** (`CAL_RUN_FA_BUDGET = 0.05` on per-run max scores over calibration runs, where every method realized `5.00% ± 0.00%` run FAR), **not** an identical realized false-alarm rate on held-out runs. Both **run-level false alarms** and **false-alert episodes per 1,000 evaluated nominal steps** (plus step-level rates separately) are reported below ([`phase4b_temporal_results.json`](../benchmarks/phase4b_temporal_results.json)).
- **How missed events are handled in timing metrics (latency in steps from onset $t_0$):**
  - `TTFA Detected (steps)`: steps from anomaly onset $t_0$ to first post-onset alert, computed **only over detected anomalous runs** (excludes missed events; seeds with `0` detections in a scenario yield `nan` in [`phase4b_temporal_summary.csv`](../benchmarks/phase4b_temporal_summary.csv)). Pooled event-weighted CSV means across detected events are `46.59` (`kf_temporal_coupled`), `40.39` (`kf_uncoupled_ablation`), `46.45` (`temporal_covariance_baseline`), and `54.96` steps (`static_zonotope_5d`).
  - `Censored TTFA (steps)`: assigns every missed anomalous run its full remaining post-onset horizon $T - t_0$ (`72` to `112` steps for $t_0 \in [48, 88]$, average `~90` steps) so misses penalize timing directly.
- **Exact parity:** Pure-stdlib `TemporalShadowMonitor` matches vectorized NumPy evaluation within `1.80e-14` max absolute difference.

### 2.3 Reproduction Command
```sh
python -m scripts.phase4b_temporal_geometry_benchmark \
  --output-json benchmarks/phase4b_temporal_results.json \
  --output-csv benchmarks/phase4b_temporal_summary.csv
```

---

## 3. Empirical Results ([`benchmarks/phase4b_temporal_results.json`](../benchmarks/phase4b_temporal_results.json) & [`benchmarks/phase4b_temporal_summary.csv`](../benchmarks/phase4b_temporal_summary.csv), 10 Seeds)

### 3.1 Calibration Target vs. Realized False Alarms on Held-Out Nominal Runs
Values are 10-seed means ± SD (`Run FAR` = fraction of nominal runs with $\ge 1$ alert; `FA Ep / 1k` = distinct contiguous alert episodes per 1,000 evaluated nominal steps; `FA Steps / 1k` = total alerted steps per 1,000 evaluated nominal steps).

| Model | Cal Run FAR (Target 5%) | Cal FA Ep / 1k Steps | Held-Out Run FAR (Mean ± SD) | Held-Out FA Ep / 1k Steps (Mean ± SD) | Held-Out FA Steps / 1k |
| --- | ---: | ---: | ---: | ---: | ---: |
| `kf_temporal_coupled` | 5.00% | 0.4069 | 4.80% ± 0.95% | 0.3621 ± 0.0675 | 2.7517 |
| `kf_uncoupled_ablation` | 5.00% | 0.4138 | 5.25% ± 2.10% | 0.4103 ± 0.1806 | 2.4586 |
| `temporal_covariance_baseline` | 5.00% | 0.3966 | 5.60% ± 1.58% | 0.4517 ± 0.1412 | 2.8000 |
| `static_zonotope_5d` | 5.00% | 0.3483 | 4.70% ± 2.12% | 0.3310 ± 0.1578 | 0.4000 |

### 3.2 Pooled Anomaly Detection & Latency (3,200 Anomalous Runs Across 10 Seeds; steps from onset $t_0$)

| Model | Detected / Total | Misses / Total | Pooled Detection Rate (Mean ± SD) | Censored TTFA (steps, Mean ± SD) |
| --- | ---: | ---: | ---: | ---: |
| `kf_temporal_coupled` | 1,482 / 3,200 | 1,718 / 3,200 | 46.31% ± 4.79% | 70.36 ± 2.70 |
| **`kf_uncoupled_ablation`** | **2,095 / 3,200** | **1,105 / 3,200** | **65.47% ± 2.40%** | **57.62 ± 2.43** |
| `temporal_covariance_baseline` | 1,570 / 3,200 | 1,630 / 3,200 | 49.06% ± 3.40% | 69.11 ± 2.39 |
| `static_zonotope_5d` | 122 / 3,200 | 3,078 / 3,200 | 3.81% ± 2.17% | 90.35 ± 1.00 |

### 3.3 Unseen Anomaly Scenarios (800 Runs per Scenario Pooled Across 10 Seeds; latency in steps)

| Scenario | Model | Detection Rate (Mean ± SD) | Misses / 800 | TTFA Detected (steps, Mean ± SD) | Censored TTFA (steps, Mean ± SD) |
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

### 3.4 Paired Cross-Seed Differences (Summary Across 10 Seeds; [`phase4b_temporal_results.json`](../benchmarks/phase4b_temporal_results.json))
All detection differences are **percentage-point (`pp`)** differences (`coupled - comparator`), not relative percentage changes. Negative $\Delta$ Detection (`pp`) and positive $\Delta$ Censored TTFA (`steps`) indicate `kf_temporal_coupled` performed worse / warned later.

| Comparison (`coupled - baseline`) | $\Delta$ Detection (pp, Mean ± SD) | Median (IQR) | $\Delta$ Censored TTFA (steps, Mean ± SD) | Median (IQR, steps) | $\Delta$ FA Ep/1k (Mean ± SD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `coupled - kf_uncoupled_ablation` | **-19.16 ± 4.73 pp** | -19.22 pp (7.34 pp) | **+12.74 ± 2.93 steps** | +12.28 (4.12) | -0.048 ± 0.199 |
| `coupled - temporal_covariance_baseline` | **-2.75 ± 3.96 pp** | -2.19 pp (5.39 pp) | **+1.25 ± 2.02 steps** | +1.30 (2.84) | -0.090 ± 0.154 |
| `coupled - static_zonotope_5d` | +42.50 ± 4.73 pp | +42.34 pp (8.13 pp) | -19.98 ± 2.61 steps | -19.94 (3.42) | +0.031 ± 0.169 |

### 3.5 Per-Seed Paired Differences (`kf_temporal_coupled` Minus Comparators)
| Seed | `coupled` Det (Miss, cTTFA, RunFAR, FA/1k) | vs `kf_uncoupled` ($\Delta$Det, $\Delta$cTTFA, $\Delta$FA/1k) | vs `temporal_cov` ($\Delta$Det, $\Delta$cTTFA, $\Delta$FA/1k) | vs `static_zono` ($\Delta$Det, $\Delta$cTTFA, $\Delta$FA/1k) |
| --- | --- | --- | --- | --- |
| `20260901` | 41.88% (186, 71.52, 4.0%, 0.276) | -25.31 pp, +16.77, -0.172 | -1.25 pp, +0.37, -0.138 | +35.94 pp, -17.45, -0.207 |
| `20260902` | 41.25% (188, 72.82, 3.5%, 0.310) | -22.50 pp, +14.75, -0.207 | -5.94 pp, +3.06, -0.069 | +37.81 pp, -17.09, +0.207 |
| `20260903` | 41.25% (188, 73.31, 5.0%, 0.414) | -25.62 pp, +16.62, -0.241 | -9.38 pp, +4.95, +0.034 | +38.75 pp, -17.72, +0.034 |
| `20260904` | 40.62% (190, 72.75, 4.5%, 0.379) | -21.56 pp, +12.98, -0.103 | -7.19 pp, +2.87, -0.241 | +38.44 pp, -18.22, -0.103 |
| `20260905` | 48.12% (166, 69.49, 5.5%, 0.379) | -16.87 pp, +10.90, -0.069 | -0.00 pp, -1.72, -0.069 | +40.31 pp, -19.24, -0.207 |
| `20260906` | 54.69% (145, 64.03, 4.5%, 0.310) | -13.75 pp, +10.78, -0.345 | -0.31 pp, +1.07, -0.379 | +48.44 pp, -25.65, -0.069 |
| `20260907` | 48.75% (164, 69.84, 5.0%, 0.345) | -13.44 pp, +9.09, +0.207 | -3.12 pp, +1.54, -0.207 | +46.88 pp, -21.49, +0.207 |
| `20260908` | 50.00% (160, 68.86, 4.5%, 0.345) | -14.69 pp, +8.90, +0.138 | +0.00 pp, -0.81, +0.000 | +45.94 pp, -21.34, +0.103 |
| `20260909` | 49.37% (162, 70.15, 4.5%, 0.345) | -15.94 pp, +11.59, +0.103 | +3.75 pp, -0.49, +0.138 | +48.12 pp, -21.00, +0.103 |
| `20260910` | 47.19% (169, 70.85, 7.0%, 0.517) | -21.87 pp, +14.99, +0.207 | -4.06 pp, +1.64, +0.034 | +44.38 pp, -20.65, +0.241 |

---

## 4. Interpretation & Hypothesis for Phase 4C

1. **Negative result in Phase 4B ([`phase4b_temporal_results.json`](../benchmarks/phase4b_temporal_results.json)):** `kf_temporal_coupled` degraded event detection by `-19.16 ± 4.73 pp` and delayed censored TTFA by `+12.74 ± 2.93` steps relative to `kf_uncoupled_ablation`, and also trailed `temporal_covariance_baseline` (`-2.75 ± 3.96 pp` detection, `+1.25 ± 2.02` steps censored TTFA).
2. **Benign-spike variance hypothesis (not yet proven in Phase 4B):** A plausible explanation for why `kf_temporal_coupled` trailed `kf_uncoupled_ablation` is that unclipped step-difference outer products ($\Delta \tilde{u}_s \Delta \tilde{y}_s^\top$) respond quadratically to brief 1–2 step benign spikes in calibration runs, inflating the frozen calibration threshold and masking sustained ramps. Phase 4B did not isolate this mechanism; **Phase 4C** ([`PHASE4C_CLIPPED_TEMPORAL_REPORT.md`](PHASE4C_CLIPPED_TEMPORAL_REPORT.md)) evaluates on fresh seeds whether clipping training-bounded step differences before computing the coupled score reduces that deficit (without isolating benign spikes as a demonstrated sole cause).
3. **Engineering boundary:** `TemporalShadowMonitor` remains strictly non-authorizing research telemetry with zero access to execution authorization, containment release, or keys/nonces.
