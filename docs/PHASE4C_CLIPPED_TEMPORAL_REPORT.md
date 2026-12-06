# Phase 4C — Spike-Resistant Clipped-Step Coupled Geometry Report

**Branch:** `research/phase4b-temporal-geometry` (separate artifact track from Phase 4B)  
**Module:** `ailee/domains/wallet_governance/temporal_shadow_phase4c.py` (`ClippedTemporalShadowMonitor`, `ClippedTemporalShadowBaseline`, `ClippedTemporalShadowConfig`, `ClippedTemporalShadowObservation`)  
**Benchmark & Archives:** `scripts/phase4c_clipped_temporal_benchmark.py`, `benchmarks/phase4c_clipped_results.json`, `benchmarks/phase4c_clipped_summary.csv`  
**Classification:** **Experimental, offline, advisory shadow-mode telemetry ONLY.** Zero changes to production execution, containment policy, cryptography, keys, or nonces.

---

## 1. Question, Frozen Variant, & Verdict

**Question:** Can limiting the influence of brief benign spikes—by clipping projected step differences ($\Delta \tilde{u}_s, \Delta \tilde{y}_s$) using bounds fitted exclusively on training data—help the coupled Krüger–Feeney score warn earlier without more false alarms or missed events?

### Verdict: **NEGATIVE (No Repeatable Benefit Over Uncoupled Ablation; Stop Here)**
1. **Hypothesis supported relative to unclipped coupling:** Clipping step differences at training 99th-percentile bounds improved `kf_temporal_coupled_clipped` over Phase 4B's unclipped `kf_temporal_coupled` (`+6.38 ± 4.11 pp` pooled detection, `1,469` vs. `1,673` misses out of `3,200`, `-3.33 ± 2.37` steps censored TTFA, faster on `9/10` seeds) and over `temporal_covariance_baseline` (`+3.66 ± 4.69 pp` detection, `-2.34 ± 2.66` steps censored TTFA, faster on `9/10` seeds) within comparable held-out false alarms.
2. **Failed the decisive ablation test on 10/10 seeds:** Even with spike clipping, `kf_temporal_coupled_clipped` **still trailed `kf_uncoupled_ablation` on every single seed (`0/10` faster seeds)**—achieving **`-12.28 ± 7.42 pp` lower pooled detection** (`54.09%` vs. `66.37%`; `1,469` vs. `1,076` misses) and **`+9.55 ± 4.04` steps slower censored TTFA** (`66.26` vs. `56.71` steps) at comparable held-out false alarms (`-0.15 ± 3.32 pp` run FAR, `-0.0103` FA episodes / 1k steps).
3. **Disposition:** Per the pre-registered stopping rule, we stop with one variant (zero quantile sweeps or dimension additions) and leave all temporal geometry strictly non-authorizing and out of the execution path.

---

## 2. Pre-Registered Configuration & Tolerances (Frozen Before Evaluation)

- **Fresh seeds (10, disjoint from Phase 4B):** `20261001`, `20261002`, `20261003`, `20261004`, `20261005`, `20261006`, `20261007`, `20261008`, `20261009`, `20261010`.
- **Whole-run splits & identical inputs:** `120` train / `200` cal / `200` held-out nominal (with slow drift + 1–2 step benign spikes) / `80` held-out anomaly per scenario × 4 scenarios (`320` anomaly runs/seed); `LOOKBACK = 16`, `SEQ_LEN = 160`, evaluated steps `t ∈ [15, 159]`.
- **Single frozen variant (`kf_temporal_coupled_clipped`):** Clips each whitened projected step coordinate $|\Delta \tilde{u}_{s,i}|$ and $|\Delta \tilde{y}_{s,j}|$ to `clip_quantile = 0.99` fitted strictly on training runs before computing `couple_shift_clipped`, combined identically with `z_perp` and `z_par`.
- **Calibration target vs. held-out rates:** All methods shared a `5.00%` calibration run-level false-alarm target (`CAL_RUN_FA_BUDGET = 0.05`); thresholds were frozen before viewing held-out sequences.
- **Missed-event handling:** `TTFA Detected` averages post-onset alert latency over detected runs only; `Censored TTFA` assigns missed runs the full post-onset horizon $T - t_0$ (`72`–`112` steps).
- **Pre-registered comparison tolerances vs. each comparator:**
  - **Comparable held-out FA tolerance:** $|\Delta \text{Run FAR}| \le 2.0\text{ pp}$ (`0.02`) **and** $|\Delta \text{FA Ep / 1k}| \le 0.15$. Differences beyond tolerance would be marked `INCONCLUSIVE_FA_TRADEOFF` without retuning.
  - **Non-inferior detection:** $\Delta \text{Detection} \ge -1.0\text{ pp}$ (`-0.01`).
  - **Win criterion:** Comparable FA + non-inferior detection + mean censored TTFA faster by $\ge 2.0$ steps **and** faster on $\ge 8/10$ seeds against **both** `kf_uncoupled_ablation` and `temporal_covariance_baseline`.
- **Exact parity:** Pure-stdlib `ClippedTemporalShadowMonitor` matches vectorized NumPy evaluation within `1.20e-14` max absolute difference.

### Reproduction Command
```sh
python -m scripts.phase4c_clipped_temporal_benchmark \
  --output-json benchmarks/phase4c_clipped_results.json \
  --output-csv benchmarks/phase4c_clipped_summary.csv
```

---

## 3. Empirical Results (`benchmarks/phase4c_clipped_results.json`, 10 Fresh Seeds)

### 3.1 Calibration Target vs. Held-Out Realized False Alarms
| Model | Cal Run FAR (Target 5%) | Held-Out Run FAR (Mean ± SD) | Held-Out FA Ep / 1k Steps (Mean ± SD) |
| --- | ---: | ---: | ---: |
| `kf_temporal_coupled_clipped` | 5.00% | 5.00% ± 2.22% | 0.4138 ± 0.2037 |
| `kf_temporal_coupled` | 5.00% | 5.20% ± 1.53% | 0.4172 ± 0.1588 |
| `kf_uncoupled_ablation` | 5.00% | 5.15% ± 2.40% | 0.4241 ± 0.1978 |
| `temporal_covariance_baseline` | 5.00% | 4.80% ± 2.03% | 0.3690 ± 0.1658 |

### 3.2 Pooled Anomaly Detection & Timing (3,200 Anomalous Runs Across 10 Fresh Seeds)
| Model | Pooled Detection Rate (Mean ± SD) | Total Misses / 3,200 | Censored TTFA (Mean ± SD) |
| --- | ---: | ---: | ---: |
| `kf_temporal_coupled_clipped` | 54.09% ± 6.36% | 1,469 | 66.26 ± 3.82 |
| `kf_temporal_coupled` | 47.72% ± 5.55% | 1,673 | 69.59 ± 3.05 |
| **`kf_uncoupled_ablation`** | **66.37% ± 3.51%** | **1,076** | **56.71 ± 2.34** |
| `temporal_covariance_baseline` | 50.44% ± 3.35% | 1,586 | 68.60 ± 1.76 |

### 3.3 Scenario Breakdown (800 Runs per Scenario)
| Scenario | Model | Detection (Mean ± SD) | Misses / 800 | TTFA Detected (Mean ± SD) | Censored TTFA (Mean ± SD) |
| --- | --- | ---: | ---: | ---: | ---: |
| `adaptive_parallel_evasion_drift` | `kf_temporal_coupled_clipped` | 97.75% ± 4.12% | 18 | 38.48 ± 2.73 | 39.44 ± 3.95 |
|  | `kf_temporal_coupled` | 96.88% ± 3.96% | 25 | 40.30 ± 2.24 | 41.63 ± 3.49 |
|  | **`kf_uncoupled_ablation`** | **99.88% ± 0.40%** | **1** | **31.20 ± 1.93** | **31.27 ± 1.96** |
|  | `temporal_covariance_baseline` | 96.50% ± 2.93% | 28 | 41.12 ± 1.90 | 42.72 ± 2.31 |
| `coupled_parallel_perp_ramp` | `kf_temporal_coupled_clipped` | 77.50% ± 10.29% | 180 | 48.50 ± 2.21 | 57.55 ± 5.70 |
|  | `kf_temporal_coupled` | 69.50% ± 11.31% | 244 | 50.22 ± 2.14 | 62.29 ± 5.56 |
|  | **`kf_uncoupled_ablation`** | **95.12% ± 4.23%** | **39** | **39.54 ± 2.05** | **41.87 ± 3.26** |
|  | `temporal_covariance_baseline` | 72.13% ± 7.48% | 223 | 49.48 ± 2.16 | 60.76 ± 3.30 |
| `sustained_low_amp_shift` | `kf_temporal_coupled_clipped` | 32.00% ± 10.38% | 544 | 56.55 ± 5.67 | 79.98 ± 4.73 |
|  | `kf_temporal_coupled` | 23.75% ± 9.39% | 610 | 55.41 ± 6.37 | 82.82 ± 3.87 |
|  | **`kf_uncoupled_ablation`** | **64.50% ± 10.43%** | **284** | **50.47 ± 4.29** | **64.54 ± 5.48** |
|  | `temporal_covariance_baseline` | 31.75% ± 6.72% | 546 | 54.95 ± 5.18 | 79.62 ± 3.62 |
| `correlation_inversion_drift` | `kf_temporal_coupled_clipped` | 9.13% ± 9.75% | 727 | 51.26 ± 11.92 | 88.07 ± 5.80 |
|  | `kf_temporal_coupled` | 0.75% ± 1.05% | 794 | 34.75 ± 6.55 | 91.63 ± 2.12 |
|  | `kf_uncoupled_ablation` | 6.00% ± 3.53% | 752 | 42.10 ± 11.94 | 89.16 ± 2.48 |
|  | `temporal_covariance_baseline` | 1.38% ± 1.09% | 789 | 39.50 ± 30.68 | 91.30 ± 1.96 |

### 3.4 Pre-Registered Paired Comparisons (`kf_temporal_coupled_clipped` Minus Baseline)
All detection differences are **percentage-point (`pp`)** changes.

| Comparator | Verdict | Faster Seeds | $\Delta$ Detection (pp, Mean ± SD) | $\Delta$ cTTFA (Mean ± SD) | $\Delta$ Held-Out Run FAR (pp) | $\Delta$ FA Ep/1k |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `kf_temporal_coupled` (unclipped) | `WIN` | 9 / 10 | +6.38 ± 4.11 pp | -3.33 ± 2.37 | -0.20 ± 2.67 pp | -0.0034 ± 0.2668 |
| `kf_uncoupled_ablation` | **`NEGATIVE`** | **0 / 10** | **-12.28 ± 7.42 pp** | **+9.55 ± 4.04** | -0.15 ± 3.32 pp | -0.0103 ± 0.2631 |
| `temporal_covariance_baseline` | `WIN` | 9 / 10 | +3.66 ± 4.69 pp | -2.34 ± 2.66 | +0.20 ± 1.89 pp | +0.0448 ± 0.1351 |

### 3.5 Per-Seed Paired Differences (`kf_temporal_coupled_clipped` Minus Comparators)
| Seed | `clipped` Det (Miss, cTTFA, RunFAR, FA/1k) | vs `coupled` ($\Delta$Det, $\Delta$cTTFA, $\Delta$FA/1k) | vs `kf_uncoupled` ($\Delta$Det, $\Delta$cTTFA, $\Delta$FA/1k) | vs `temporal_cov` ($\Delta$Det, $\Delta$cTTFA, $\Delta$FA/1k) |
| --- | --- | --- | --- | --- |
| `20261001` | 41.56% (187, 74.25, 2.0%, 0.172) | +3.12 pp, -1.46, -0.172 | -29.06 pp, +18.27, -0.241 | -5.62 pp, +3.02, +0.000 |
| `20261002` | 59.06% (131, 62.68, 6.5%, 0.621) | +6.25 pp, -4.92, +0.276 | -9.38 pp, +8.11, +0.069 | +3.12 pp, -3.27, -0.069 |
| `20261003` | 57.81% (135, 63.61, 6.5%, 0.517) | +6.88 pp, -4.44, +0.207 | -11.88 pp, +9.58, -0.103 | +6.56 pp, -4.88, +0.069 |
| `20261004` | 51.88% (154, 67.56, 4.5%, 0.345) | +11.56 pp, -5.83, +0.069 | -12.81 pp, +10.31, -0.034 | +4.69 pp, -2.31, +0.069 |
| `20261005` | 64.69% (113, 60.00, 9.5%, 0.828) | +13.13 pp, -7.04, +0.483 | -0.62 pp, +3.52, +0.276 | +12.81 pp, -6.72, +0.276 |
| `20261006` | 55.00% (144, 66.55, 3.5%, 0.310) | +8.75 pp, -3.69, -0.138 | -13.44 pp, +11.14, -0.138 | +5.00 pp, -1.75, -0.138 |
| `20261007` | 47.50% (168, 68.84, 5.0%, 0.379) | +2.81 pp, -1.32, -0.069 | -15.31 pp, +9.88, +0.000 | +0.94 pp, -0.98, +0.103 |
| `20261008` | 55.00% (144, 66.37, 4.0%, 0.310) | -0.62 pp, +0.95, -0.448 | -4.69 pp, +4.25, +0.207 | +2.19 pp, -1.71, -0.069 |
| `20261009` | 55.94% (141, 66.21, 2.5%, 0.172) | +5.31 pp, -2.43, -0.103 | -13.44 pp, +10.11, -0.517 | +1.56 pp, -0.71, -0.034 |
| `20261010` | 52.50% (152, 66.52, 6.0%, 0.483) | +6.56 pp, -3.14, -0.138 | -12.19 pp, +10.38, +0.379 | +5.31 pp, -4.08, +0.241 |

---

## 4. What Remains Unproven & Final Conclusion

- **What Phase 4C established:** Training-bounded step clipping confirmed that benign spikes were degrading the unclipped coupled score (`+6.38 ± 4.11 pp` gain over unclipped coupling), **but** even after clipping, keeping cross-projection coupling (`kf_temporal_coupled_clipped`) still performs strictly worse than removing cross-projection coupling (`kf_uncoupled_ablation`: `0/10` faster seeds, `-12.28 ± 7.42 pp` detection, `+9.55 ± 4.04` steps slower censored TTFA).
- **What remains unproven:** Synthetic sequences do not replace real wallet telemetry, and other functional forms (e.g., learned nonlinear predictors or different window horizons) were intentionally not swept once the pre-registered Phase 4C ablation returned `NEGATIVE`.
- **Disposition:** Keep Phase 4B and Phase 4C strictly as non-authorizing shadow-mode research telemetry with no control over wallet execution, containment, or cryptographic keys/nonces.
