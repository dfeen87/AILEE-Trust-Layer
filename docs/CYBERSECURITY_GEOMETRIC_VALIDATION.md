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
