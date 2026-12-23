# Geometric cybersecurity governance — independent validation

## Frozen follow-up protocol

The original Phase I study recorded weaker detection of common-mode changes in
perpendicular space. This follow-up asks whether adding the already recorded
parallel coordinates recovers information at a comparable nominal false-positive
rate. It also checks whether any observed gain can be explained by an ordinary
ambient quadratic form. This is an offline score experiment. The original
held-out archive, the existing security governor and execution policy remain
independent of this study.

This protocol is fixed before evaluating the new seed streams. Use the v1
generator, four-feature ordering, synthetic labels and nominal budget from the
[Phase I specification](CYBERSECURITY_GEOMETRIC.md). Use fresh root seeds
20261011, 20261017, 20261023, 20261029 and 20261104. For each seed reserve
2,048 observations each for fit, validation and held-out nominal measurement,
384 for each of the six original non-nominal cohorts, and 512 for independently
labeled shifted nominal measurement. Keep the same domain-separated seed
offsets. Reuse the same samples and class information for every method.
Fresh seeds test sampling variation within this generator. They provide no
evidence about transport to other generators or operational telemetry.

### Candidate and controls

At the original synthetic zero center, let P and Q be squared Euclidean
energies of the parallel and perpendicular coordinate numerators. A common
normalization factor cancels. Using fit samples only, set U = sum(P) and
V = sum(Q). Reject zero U or V. Use the exact combined score Q U + P V.
Up to a common positive factor this is Q divided by its nominal mean plus
P divided by its nominal mean. There are no searched weights. Fit a single
inclusive score boundary with the v1 round-half-up 95% order statistic.
Keep the original fit tolerance of 25 basis points and independent validation
tolerance of 250 basis points. A failing model is reported without refitting.
This additional constraint on parallel coordinates changes the experiment
from the classical internal-window model set.

Evaluate the combined score separately for the rational and exact √2 bases.
Controls are the original perpendicular-only spheres in both bases and
the original regularized four-feature covariance method. For each combined
model, independently expand its score in the original feature coordinates.
For paired rows (c,h), (−h,c) and inputs (a,b), the summand is

    (U h² + V c²) a² + 2 (V − U) c h a b + (U c² + V h²) b².

The expanded control uses all four original features, the same fit-only
statistics and bound, and no projected test coordinates. Verify exact score
equality on fit, validation, held-out and shifted data. The expansion is a
mechanistic equivalence check rather than an independently fitted detector.
The independently fitted covariance control remains the primary external
comparator. Evaluate fresh, schema-valid, synthetic observations of existing
informational requests and confirm the fixed native policy outcome. Measure
score behavior separately from the end-to-end authority and integrity checks
of the original benchmark.

### Endpoints and interpretation

Report counts, TPR, FPR, F1, common-mode TPR and shifted nominal FPR for each
model, per seed and pooled. Compare each combined candidate with its own
perpendicular-only sphere and with covariance on identical rows. Report
paired overall and coordinated TPR differences at the original maximum
absolute held-out FPR gap of 150 basis points. A comparison without nominal
or positive observations, incomplete pairs or complete seed coverage cannot
establish a pooled matched effect. Provide a paired uncertainty interval from
Bonferroni-adjusted Wilson intervals on the two discordant proportions,
including when zero discordance is observed. These approximate conditional
intervals do not account for generator choice or across-endpoint multiplicity.

A recovery claim requires a positive pooled matched overall effect and higher
common-mode TPR versus the corresponding perpendicular sphere. Beating
covariance requires a positive matched TPR difference whose interval excludes
zero. Report shifted nominal false alarms under every outcome. Equal ambient
and projected scores attribute a combined-score gain to including both spaces
and weighting their energies. They cannot establish a distinct benefit of
aperiodicity. Preserve null results, negative results, validation failures
and arithmetic mismatches. Do not tune on these samples or move a threshold
after seeing an outcome.

## Review findings and changes

| Finding | Hardening | Regression evidence |
| --- | --- | --- |
| Renaming and reordering a whole split could conceal that its measurements had been copied. | Compare sorted tick vectors with multiplicity across fit, validation and held-out splits. | Whole copies now produce `SPLIT_OVERLAP`. Individual repeated observations remain admissible. |
| Editing split metadata could preserve an artifact ID. An edited candidate boundary could still look structurally plausible. | Bind the full split reports, verify the quantile's closed tie group and provide `verify_sources` for independent reconstruction. | Metadata edits change the ID. A changed boundary fails replay. Rational held-out evaluation rejects an irrational bound. |
| Request ID and evaluation millisecond alone could correlate the wrong observation and native decision. | A positive counterfactual requires an independently captured pin over the exact framed observation and the decision's correlation fields. | Different targets, tiers, microseconds and readings prevent a positive comparison. Inconsistent native ALLOW records are ineligible. |
| Unequal prediction streams could truncate silently. An absent reference population could appear matched. | Validate paired lengths, Boolean predictions and both reference populations. | Invalid sequences raise a validation error. Missing denominators yield an undefined matched effect. |

Trusted ingress must authenticate the telemetry and retain the pin separately.
The pin covers the compared fields. Publisher evidence, mandates and identity
remain under the native domain. A whole-split check cannot establish that a
partly copied, mislabeled or correlated dataset was independently collected.

## Held-out results

The preregistration commit was `89c4760924c1938e0c5c32289161ffca5d23b476`.
All 25 model/seed calibrations passed. Each method evaluated 10,240 nominal
and 11,520 non-nominal observations, plus 2,560 shifted nominal cases. Of
the positives, 1,920 were common-mode cases. All 20 per-seed and four pooled
primary comparisons met the registered maximum 1.5-point nominal FPR gap.

| Method | TP | FP | TPR | Nominal FPR | Common-mode TPR | Shifted nominal FPR | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Perpendicular sphere, rational | 10,299 | 555 | 89.40% | 5.42% | 36.82% | 20.39% | 92.06% |
| Perpendicular sphere, exact √2 | 10,299 | 555 | 89.40% | 5.42% | 36.82% | 20.39% | 92.06% |
| Both spaces, rational | 10,612 | 570 | 92.12% | 5.57% | 52.92% | 36.29% | 93.49% |
| Both spaces, exact √2 | 10,612 | 570 | 92.12% | 5.57% | 52.92% | 36.29% | 93.49% |
| Full-state covariance | 10,746 | 543 | 93.28% | 5.30% | 59.69% | 33.40% | 94.23% |

| Both-space comparison | Overall TPR difference, pp (approximate 95% interval) | Coordinated TPR difference, pp (approximate 95% interval) |
| --- | ---: | ---: |
| Versus its perpendicular-only sphere | +2.72 [+2.20, +3.23] | +7.97 [+6.47, +9.45] |
| Versus covariance | −1.16 [−1.66, −0.66] | −3.49 [−4.96, −2.01] |

Both-space scoring recovered 313 more positives net than the perpendicular
sphere. Common-mode sensitivity rose by 16.09 percentage points, and shifted
nominal false alarms rose by 15.90 points. Covariance detected 134 more
positives than the combined score and produced 27 fewer nominal false alarms.
The exact both-space TPR ranged from 92.01% to 92.36% by seed. Covariance
ranged from 93.01% to 93.49%.

The rational and exact √2 variants agreed on every one of the 21,760
behavioral classifications, for each scoring rule. Both-space scores
matched their ordinary ambient quadratic expansions on all **89,600 exact
comparisons**, including fit, validation, held-out and shifted data. The
algebraic identity explains the equivalence. The finite comparisons validate
the implementation. The ideal irrational model set retains its mathematical
distinction. These measurements attribute the gain to retaining and weighting
both spaces and provide no evidence of an incremental aperiodic advantage.

The [validation archive](../tests/fixtures/cybersecurity/geometric_phase1_validation.json)
includes fitted parameters, fingerprints, per-seed metrics, rates and paired
intervals. Its functional digest is
`sha256:a9149305a7d2d7ac20bc1e00f0e36bb8425504d3fd72696d0fb63077ecb8c775`.
The intervals apply the Wilson score calculation to the two discordant
fractions. [NIST statistical handbook](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)

## Reproduction and compatibility

From the repository root, choose new paths for generated output.

```sh
python -m pytest -q --disable-warnings tests
PYTHONHASHSEED=0 python -m scripts.cybersecurity_geometric_benchmark --verify-original --output /tmp/geometric-checked.json
PYTHONHASHSEED=0 python -m scripts.cybersecurity_geometric_validation --output /tmp/geometric-validation.json
PYTHONHASHSEED=173 python3.13 -m scripts.cybersecurity_geometric_validation --output /tmp/geometric-validation-313.json
cmp /tmp/geometric-validation.json /tmp/geometric-validation-313.json
```

A run of the original PR tree at `f9517ed4d3b1b5975720c78c786ec34346ffe9d8`
reproduced the complete original functional archive. During that run we
collected the [ordered behavioral flag references](../tests/fixtures/cybersecurity/geometric_phase1_original_flags.json)
by hashing the list of (case ID, Boolean flag) pairs returned for each method
and seed using domain `benchmark-behavior-flags/v1`. The hardened
`--verify-original` run matched all 104,448 original method/case predictions
and the original calibrated parameters, shifted rates and matched effects.
It also recorded 116,976 decision replays and 12,288 stress evaluations with
zero mismatches. Its functional digest is
`sha256:5ff03e722b18d0f319c32fd94e59bc1a8299e52a54e1a4291a1c090fa4c7dd2c`.

The complete local suite passed 1,361 tests with one native-platform skip and
142 warnings. Hardened original-seed functional JSON matched across CPython
3.12.16 and 3.13.5, and the fresh-seed archives matched byte for byte.
On the final timed Linux run the exact perpendicular sphere had a median of
90.80 µs, p95 of 140.57 µs and throughput of 9,983 evaluations/s. The original
archived median was 79.91 µs. The new native and covariance medians were
24.95 and 57.78 µs. These are medians of per-seed statistics. Timing includes
binding verification and excludes independent capture of the original pin.
Host variation limits attribution of the timing difference. The new combined
score was measured as an offline ablation, without an end-to-end latency claim.

**Recommendation.** Retain the observer and calibration hardening. Keep the
joint score experimental. It recovers sensitivity at the cost of more false
alarms under shift, and full-state covariance remains stronger overall.
An independently specified workload with a different correlation structure
and an ambient-equivalent control is a useful next test. Operational
effectiveness, authenticated telemetry and adaptive behavior remain unverified.
