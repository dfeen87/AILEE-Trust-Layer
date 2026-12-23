# Deliverable B — Phase 1 Computational Research Report: 5D Cut-and-Project Benchmarks, Baselines & Falsification Findings

- **Protocol:** `geometric-5d-phase1/v1`
- **Script:** [`scripts/phase1_5d_geometric_benchmark.py`](../scripts/phase1_5d_geometric_benchmark.py)
- **Machine-Readable Archives:** [`benchmarks/phase1_5d_results.json`](../benchmarks/phase1_5d_results.json), [`benchmarks/phase1_5d_summary.csv`](../benchmarks/phase1_5d_summary.csv)
- **Environment:** Python `3.13.13`, NumPy `2.5.1`, macOS arm64

---

## 1. Experimental Protocol & Reproducibility

Every statistic in this report originates directly from executing `scripts/phase1_5d_geometric_benchmark.py`:

- **Splits per seed:** `6,000` training observations (nominal), `6,000` calibration observations (nominal, single-pass 5% FRR quantile selection), and `12,000` holdout observations per category (`6,000` held-out nominal + `6,000` scenario-specific observations).
- **Benchmark categories (`10` total = `8` anomaly-labeled scenarios + `2` nominal-only categories):** Only **8 scenarios contain labeled anomalies** (`6,000` nominal + `6,000` labeled anomalous observations per seed, i.e., `30,000` anomalous samples per scenario pooled across `5` seeds; tracked by `far`, `tpr`, `f1`, `roc_auc`, `pr_auc`, and anomaly-sample `pooled_mcnemar` in [`benchmarks/phase1_5d_results.json`](../benchmarks/phase1_5d_results.json)): `parallel_space_deviation`, `perpendicular_space_deviation`, `isotropic_deviation`, `coordinated_multidimensional_deviation`, `boundary_following_adversarial`, `low_amplitude_cumulative_deviation`, `correlated_operational_anomalies`, and `adaptive_window_aware_adversary`. The remaining **2 categories** — `distribution_shift` and `near_boundary_legitimate` — are **nominal-only** (`12,000` nominal samples per seed with `y_true == 0` throughout and `far = None` in [`benchmarks/phase1_5d_summary.csv`](../benchmarks/phase1_5d_summary.csv)); they inform false-alarm / false-rejection analysis (`frr` and `scenario_half_frr`), **not** anomaly detection or miss rates.
- **Random seeds (5):** `20260701`, `20260702`, `20260703`, `20260704`, `20260705`.
- **Noise levels (2):** $\sigma \in \{0.06, 0.12\}$.
- **Independent Data Generator:** Nominal states follow a 3-factor + 2-residual model rotated by a per-seed random orthogonal matrix `mix` independent of the Penrose/cut-and-project basis, with a 5% mild operational burst tail (`1.35x`).
- **Reproduction command:**
  ```sh
  python -m scripts.phase1_5d_geometric_benchmark \
    --output-json benchmarks/phase1_5d_results.json \
    --output-csv benchmarks/phase1_5d_summary.csv
  ```

---

## 2. Pooled 5-Seed Holdout Results (`noise = 0.06`, Matched ~4.6–5.1% FRR)

### 2.1 Detection Performance across Adversarial & Shift Scenarios
Values are 5-seed means (`FAR` = False Acceptance Rate = $\text{FN}/P$, lower is better; `FRR` = False Rejection Rate = $\text{FP}/N$; `ROC` = ROC-AUC; `PR` = PR-AUC).

#### Scenario 1: Parallel-Space Deviations (`parallel_space_deviation`, along `bi_injective` $E_\parallel^2$)
| Model | FAR | FRR | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: |
| `geo_zonotope_bi_injective` | 95.23% | 4.81% | 0.5000 | 0.5003 |
| `geo_zonotope_rational_k256` | 95.23% | 4.81% | 0.5000 | 0.5003 |
| `proj_perp_sphere` (projected, no zonotope) | 95.23% | 4.96% | 0.4996 | 0.4993 |
| `proj_perp_mahalanobis` | 94.99% | 4.98% | 0.4998 | 0.5000 |
| `hybrid_zonotope_plus_parallel` | 23.26% | 5.02% | 0.9369 | 0.9479 |
| `base_coord_thresholds` | 25.16% | 5.03% | 0.9292 | 0.9426 |
| `base_mahalanobis` | **11.79%** | 4.80% | **0.9683** | **0.9750** |
| `base_robust_cov_mcd` | 11.82% | 4.81% | 0.9682 | 0.9750 |
| `base_pca_residual` | 20.71% | 5.08% | 0.9406 | 0.9523 |
| `base_isolation_forest` | 24.88% | 5.14% | 0.9390 | 0.9468 |
| `base_ocsvm` | 12.88% | 4.77% | 0.9662 | 0.9730 |

*(Note: `geo_zonotope_debruijn` scored `52.15%` FAR solely because `parallel_space_deviation` targeted `bi_injective`'s $E_\parallel^2$, whose rotated $u_0'$ overlaps `de_bruijn`'s $v_2 \in E_\perp^3$. Against its own $E_\parallel^2$, `de_bruijn` also exhibits `~95%` FAR.)*

#### Scenario 2: Perpendicular-Space Deviations (`perpendicular_space_deviation`)
| Model | FAR | FRR | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: |
| `geo_zonotope_bi_injective` | 25.64% | 4.81% | 0.9354 | 0.9456 |
| `geo_zonotope_rational_k32` | 25.62% | 4.82% | 0.9355 | 0.9457 |
| `geo_zonotope_rational_k256` | 25.64% | 4.81% | 0.9354 | 0.9456 |
| `geo_zonotope_debruijn` | 30.55% | 4.99% | 0.9120 | 0.9277 |
| `geo_canonical_unscaled` ($\alpha=1$) | 66.94% | 0.02% | 0.9354 | 0.9456 |
| `proj_perp_sphere` | 25.24% | 4.96% | 0.9361 | 0.9463 |
| `proj_perp_box` | 19.30% | 4.91% | 0.9485 | 0.9586 |
| `proj_perp_mahalanobis` | 12.01% | 4.98% | 0.9663 | 0.9742 |
| `base_mahalanobis` | **10.63%** | 4.80% | **0.9709** | **0.9775** |
| `base_robust_cov_mcd` | 10.64% | 4.81% | 0.9710 | 0.9775 |
| `base_ocsvm` | 11.82% | 4.77% | 0.9686 | 0.9749 |

#### Scenario 3–6: Isotropic, Coordinated Multidimensional, Cumulative Drift & Correlation Anomalies (`noise = 0.06`)
| Model | Isotropic FAR (AUC) | Coordinated FAR (AUC) | Cumulative Drift FAR (AUC) | Corr. Anomaly FAR (AUC) |
| --- | ---: | ---: | ---: | ---: |
| `geo_zonotope_bi_injective` | 34.60% (0.8982) | 28.21% (0.9481) | 35.90% (0.8821) | 91.93% (0.5921) |
| `geo_zonotope_rational_k256` | 34.59% (0.8982) | 28.21% (0.9481) | 35.90% (0.8821) | 91.93% (0.5921) |
| `proj_perp_sphere` | 34.05% (0.8987) | 23.22% (0.9537) | 33.44% (0.8866) | 91.67% (0.5945) |
| `proj_perp_mahalanobis` | 19.42% (0.9366) | 7.99% (0.9819) | 19.89% (0.9239) | 73.50% (0.6813) |
| `base_coord_thresholds` | 18.00% (0.9558) | 18.08% (0.9650) | 31.66% (0.8910) | 87.35% (0.6516) |
| `base_rule_conjunctive` | 16.66% (0.9584) | 15.08% (0.9700) | 27.53% (0.9026) | 83.54% (0.6666) |
| `base_mahalanobis` | **6.87% (0.9830)** | **4.57% (0.9900)** | **19.46% (0.9277)** | **52.05% (0.8102)** |
| `base_robust_cov_mcd` | 6.90% (0.9830) | **4.54% (0.9901)** | 19.47% (0.9277) | 52.14% (0.8100) |
| `base_pca_residual` | 13.50% (0.9641) | 23.47% (0.9409) | 24.17% (0.9144) | 62.43% (0.7979) |
| `base_isolation_forest` | 21.41% (0.9561) | 14.42% (0.9722) | 29.68% (0.8996) | 88.82% (0.6843) |
| `base_ocsvm` | 7.72% (0.9813) | 5.69% (0.9871) | 20.72% (0.9272) | 55.75% (0.8121) |

#### Scenario 7: Adaptive White-Box Window-Aware Adversary (`adaptive_window_aware_adversary`)
| Model | `noise=0.06` FAR (ROC) | `noise=0.12` FAR (ROC) |
| --- | ---: | ---: |
| `geo_zonotope_bi_injective` | **100.00%** (0.5327) | **100.00%** (0.5260) |
| `geo_zonotope_rational_k256` | **100.00%** (0.5327) | **100.00%** (0.5260) |
| `proj_perp_sphere` / `mahalanobis` | 99.90% / 94.23% | 99.89% / 97.75% |
| `hybrid_zonotope_plus_parallel` | **2.01%** (0.9956) | **2.33%** (0.9952) |
| `base_mahalanobis` | **0.35%** (0.9992) | **1.70%** (0.9962) |
| `base_ocsvm` | **0.40%** (0.9989) | **1.77%** (0.9959) |

#### Category 8–10: Boundary-Following (Anomaly-Labeled) vs. Distribution Shift & Near-Boundary Legitimate (Nominal-Only) (`noise = 0.06`, [`phase1_5d_results.json`](../benchmarks/phase1_5d_results.json) / [`phase1_5d_summary.csv`](../benchmarks/phase1_5d_summary.csv))
- **`boundary_following_adversarial` (anomaly-labeled scenario 8 of 8):** Because the synthetic probe explicitly placed points at `[1.01, 1.12] * bi_alpha` along `bi_scorer` facet normals, `geo_zonotope_bi_injective` achieved `0.00%` FAR by construction (`debruijn` got `46.91%`), yet **`base_mahalanobis` still achieved a higher continuous ROC-AUC (`0.9953` vs `0.9666`)**.
- **`distribution_shift` (nominal-only category 1 of 2; second-half nominal covariate shift `scenario_half_frr`, `far = None`):** This category contains zero labeled anomalies (`y_true = 0`) and informs false-alarm / false-rejection behavior rather than anomaly detection or miss rates. `geo_zonotope_bi_injective` rose to `17.69%` shifted `scenario_half_frr` (`11.25%` full-holdout `frr`; `23.02%` half-FRR at `noise=0.12`) compared to `base_mahalanobis` at `53.36%` (`29.08%` full-holdout `frr`; `33.50%` half-FRR at `noise=0.12`). Lower shift sensitivity reflects the same 2D null-space insensitivity and unwhitened geometry that degraded anomaly recall above.
- **`near_boundary_legitimate` (nominal-only category 2 of 2; second-half `scenario_half_frr`, `far = None`):** Also nominal-only (`y_true = 0`; informs false rejection, not miss rates). Conditioned inside `[0.88, 0.995] * bi_alpha`, `bi_injective` had `0.00%` `scenario_half_frr` by construction (`2.41%` full-holdout `frr`), while `debruijn` had `19.06%` `scenario_half_frr` at `noise = 0.06` (`12.02%` full-holdout `frr`; `21.05%` `scenario_half_frr` at `noise = 0.12`) and `base_mahalanobis` had `13.99%` `scenario_half_frr` at `noise = 0.06` (`9.40%` full-holdout `frr`; `16.75%` at `noise = 0.12`).

---

## 3. Comparative Statistical Deltas & Effect Sizes (`noise = 0.06`)

Positive $\Delta\text{FAR} = \text{FAR}_{\text{base}} - \text{FAR}_{\text{geo}}$ and positive $\Delta\text{AUC} = \text{AUC}_{\text{geo}} - \text{AUC}_{\text{base}}$ favor `geo_zonotope_bi_injective`.

| Scenario | Comparison vs `geo_zonotope_bi_injective` | $\Delta\text{FAR}$ | Cohen's $d$ | Paired $t$ $p$ | $\Delta\text{AUC}$ | McNemar $(n_{10}, n_{01})$ |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `perpendicular_space` | vs `geo_zonotope_rational_k256` | +0.0000 | 0.00 | 1.00 | +0.0000 | `(0, 0)`, $p=1.0$ |
| `perpendicular_space` | vs `proj_perp_sphere` | -0.0040 | -0.20 | 0.684 | -0.0007 | `(501, 622)`, $p=3.4\times 10^{-4}$ |
| `perpendicular_space` | vs `proj_perp_mahalanobis` | **-0.1363** | -2.41 | 0.0058 | -0.0310 | `(262, 4351)`, $p<10^{-300}$ |
| `perpendicular_space` | vs `base_mahalanobis` | **-0.1501** | -3.58 | 0.0013 | -0.0355 | `(332, 4835)`, $p<10^{-300}$ |
| `isotropic` | vs `base_mahalanobis` | **-0.2773** | -4.12 | $7.7\times 10^{-4}$ | -0.0848 | `(168, 8486)`, $p<10^{-300}$ |
| `coordinated` | vs `base_mahalanobis` | **-0.2363** | -2.13 | 0.0089 | -0.0420 | `(106, 7196)`, $p<10^{-300}$ |
| `parallel_space` | vs `base_mahalanobis` | **-0.8344** | -13.38 | $7.4\times 10^{-6}$ | -0.4682 | `(54, 25086)`, $p<10^{-300}$ |
| `adaptive_window` | vs `base_mahalanobis` | **-0.9965** | -257.0 | $5.5\times 10^{-11}$ | -0.4664 | `(0, 29896)`, $p<10^{-300}$ |

---

## 4. Numerical Precision, Governance Integrity & Compute Cost ([`phase1_5d_results.json`](../benchmarks/phase1_5d_results.json))

1. **Rational vs. Irrational Agreement (8 Anomaly-Labeled Scenarios Only):** Paired McNemar disagreement counts (`_mcnemar_summary` in [`scripts/phase1_5d_geometric_benchmark.py`](../scripts/phase1_5d_geometric_benchmark.py)) were computed strictly over positive anomalous samples (`y_true == 1`, `30,000` labeled anomalies per scenario across `5` seeds) in the **8 anomaly-labeled scenarios**, **not** across all `10` benchmark categories:
   - At `noise = 0.06`: `geo_zonotope_bi_injective` and `geo_zonotope_rational_k256` (`max_matrix_entry_error = 2.98e-5`) had **zero anomalous-sample classification disagreements in 7/8 anomaly-labeled scenarios** and **`1` disagreement in `isotropic_deviation`** (`pooled_mcnemar`: `n10_geo_only = 0`, `n01_base_only = 1`, `p = 1.0`).
   - At `noise = 0.12`: across the same **8 anomaly-labeled scenarios**, they had **zero anomalous-sample disagreements in 6/8 scenarios** and **`1` disagreement each** in `correlated_operational_anomalies` (`n10_geo_only = 1`, `n01_base_only = 0`, `p = 1.0`) and `low_amplitude_cumulative_deviation` (`n10_geo_only = 0`, `n01_base_only = 1`, `p = 1.0`).
   - The remaining **2 categories** (`distribution_shift` and `near_boundary_legitimate`) are **nominal-only** (`y_true == 0` throughout; `far = None`, `pooled_mcnemar` omitted); they inform **false-alarm / false-rejection analysis** (`delta_frr.mean = 0.0` at both noise levels in [`benchmarks/phase1_5d_results.json`](../benchmarks/phase1_5d_results.json)), **not** anomaly detection or miss rates (`FAR`). Sample-level paired disagreement counts `(n10, n01)` were **not** computed on negative (`y_true == 0`) samples, so individual-sample classification agreement is **not** verified or implied for those two nominal-only categories or outside the reported 8-scenario anomalous-sample comparison.
2. **Precision Sensitivity:** At facet boundary distances `1e-20` and `1e-40`, `CONTROLLED_DECIMAL_80` classified all inside/outside points accurately, whereas `IEEE754_FLOAT64` failed outside-boundary classification (`f64_out_correct = False`). Vectorized NumPy matched `Decimal(80)` gauges within `4.44e-16`.
3. **Replay & Malformed Governance Checks:** `GeometricGovernor` and `CutAndProject5D` rejected 100% of replayed IDs (`REPLAYED_EVIDENCE`), stale timestamps (`STALE_EVIDENCE`), request/context binding mismatches (`BINDING_MISMATCH`), swapped feature order (`FEATURE_ORDER_MISMATCH`), NaN/Inf/bool/wrong-dim vectors (`INVALID_INPUT`).
4. **Latency & Allocation (`batch=2000`, local host):** `geo_zonotope_bi_injective` ran at **0.1135 µs/eval** (peak `467,136` bytes), ~2.9× faster than `base_mahalanobis` (`0.3329 µs/eval`), ~72× faster than `base_ocsvm` (`8.1987 µs/eval`), and ~93× faster than `base_isolation_forest` (`10.6059 µs/eval`).

---

## 5. Scientific Verdict for Phase 1

**Negative result preserved; underlying causes identified:**
1. On independent non-aligned operational workloads, replacing full-state covariance/ML baselines with a 5D $\to$ 3D cut-and-project zonotope window **does not improve detection performance**; it consistently trails `base_mahalanobis`, `base_robust_cov_mcd`, `base_ocsvm`, and even `proj_perp_mahalanobis` on the same 3D perpendicular coordinates.
2. **Two structural causes explain this gap:**
   - **Dimensional null-space loss ($\ker \pi_\perp = E_\parallel^2$):** Any anomaly aligned with $E_\parallel^2$ or crafted by a window-aware adversary achieves up to 100% evasion against $\pi_\perp$-only geometry.
   - **Lack of empirical covariance whitening:** Unscaled canonical zonotope geometry treats all perpendicular directions symmetrically according to the 5-cube geometry rather than the operational feature covariance $\Sigma$.
3. **Positive engineering insight guiding Phase 2:** When paired with full-state constraints (`hybrid_zonotope_plus_parallel`, deterministic replay/binding gates, and fail-closed containment), geometric admissibility adds fast (`~0.1 µs/eval`) polyhedral envelope shaping and exact algebraic boundary semantics—**never as a replacement for cryptography, covariance/rule validation, or containment, but as Layer 3 within a strict deny-overrides governance stack**.
