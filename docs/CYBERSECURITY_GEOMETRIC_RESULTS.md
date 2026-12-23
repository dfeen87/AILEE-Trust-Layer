# Geometric Cybersecurity Governance — Phase I engineering and research results

This report records the original three-seed experiment at
`f9517ed4d3b1b5975720c78c786ec34346ffe9d8`. For the subsequent review,
cross-revision replay and five-seed experiment retaining parallel coordinates,
see the [independent validation report](CYBERSECURITY_GEOMETRIC_VALIDATION.md).

**Verdict: implementation and fixed synthetic evaluation complete; refine as
research only. Do not advance this construction to operational enforcement.**

The exact irrational model is mathematically distinct from the rational
reference. The benchmark demonstrates a useful perpendicular-space constraint
relative to simple full-state box and sphere controls on this particular
synthetic workload. It does **not** demonstrate a distinct detection advantage
attributable to aperiodicity, nor superiority to a strong covariance-aware
baseline. Preserve both positive and negative observations.

## 1. Scope and evidence identity

- Baseline: `main` at `c3bb40a5807760e8d094ed5b001f7fb2042daee7`.
- Local protocol, implementation and threat-model commit fixed before full
  evaluation: `456ca735df989e10fa17de0b0097b22269e60ccd`
  (`geometric-cybersecurity-phase1/v1`). The published GitHub protocol commit
  `ce2b17c7fd48919cb4c9f3c0e891c721ce0ea290` has the exact same Git tree
  `eacb3f3a88b705fcf45f9a0f70010422139e1833`; it was published after local
  verification. No benchmark implementation or protocol was changed after
  the pre-evaluation commit.
- [Mathematical derivation, contracts and predeclared protocol](CYBERSECURITY_GEOMETRIC.md).
- [Machine-readable complete results](../tests/fixtures/cybersecurity/geometric_phase1_results.json).
- Functional digest:
  `sha256:b1a781ce6ec289fe9a14c1bb5358e46886749cb8cfd63ca24a61bd26b7734b98`.

The research is inspired by Marcel Krüger and Don Michael Feeney Jr.,
*Cryptanalysis of Aperiodic Cut-and-Project Window Maps as Candidate One-Way
Functions*, May 2026. No source manuscript or accompanying cryptanalytic
implementation is included. No cryptographic hardness or quantum-resistance
claim is made. All evaluated telemetry-like values are synthetic; no host or
network action, real data, financial asset or external target is involved.

## 2. Comparative findings

The fixed protocol completed on all three seeds. Each method evaluated
13,056 behavioral samples (6,144 nominal, 6,912 labeled non-nominal), plus
1,536 shifted nominal observations, nine native-policy and 21 integrity/
containment cases. The 21 fit/validation artifacts (seven comparators × three
seeds) all passed predeclared nominal acceptance tolerances. All pooled C-vs-B/D
comparisons meet the 1.5-percentage-point held-out FPR matching tolerance;
34 of 36 individual seed comparisons meet it. The two unmatched comparisons
are the rational and irrational **box** versus full-state sphere on seed
20260601; their matched deltas are explicitly null in the archive. No
cutoff was adjusted after inspecting held-out results.

### Pooled held-out detection (percent)

TPR is recall. A positive is a labeled non-nominal synthetic observation; a
flag is a non-pass, not prevention of an actual attack. Baseline A has no
behavioral telemetry interface and is included for scope/context, not a
matched behavioral competitor.

| Method | TPR / recall | FPR | TNR | FNR | Precision | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A: existing (outside telemetry scope) | 0.00 | 0.00 | 100.00 | 100.00 | undefined | 0.00 |
| B: full-state box | 71.04 | 4.88 | 95.12 | 28.96 | 94.24 | 81.01 |
| B: full-state sphere | 54.95 | 5.32 | 94.68 | 45.05 | 92.07 | 68.82 |
| C: rational box | 88.60 | 4.70 | 95.30 | 11.40 | 95.49 | 91.92 |
| C: rational sphere | 89.21 | 5.19 | 94.81 | 10.79 | 95.08 | 92.05 |
| C: exact √2 box | 88.60 | 4.69 | 95.31 | 11.40 | 95.51 | 91.92 |
| C: exact √2 sphere | 89.21 | 5.19 | 94.81 | 10.79 | 95.08 | 92.05 |
| D: covariance-aware | **92.48** | 4.95 | 95.05 | **7.52** | 95.46 | **93.94** |

| Method | TP | FP | TN | FN | TPR Wilson 95% | FPR Wilson 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 0 | 6144 | 6912 | 0.00–0.06% | 0.00–0.06% |
| B box | 4910 | 300 | 5844 | 2002 | 69.96–72.09% | 4.37–5.45% |
| B sphere | 3798 | 327 | 5817 | 3114 | 53.77–56.12% | 4.79–5.91% |
| C rational box | 6124 | 289 | 5855 | 788 | 87.83–89.33% | 4.20–5.26% |
| C rational sphere | 6166 | 319 | 5825 | 746 | 88.45–89.92% | 4.66–5.78% |
| C √2 box | 6124 | 288 | 5856 | 788 | 87.83–89.33% | 4.19–5.24% |
| C √2 sphere | 6166 | 319 | 5825 | 746 | 88.45–89.92% | 4.66–5.78% |
| D covariance | 6392 | 304 | 5840 | 520 | 91.83–93.08% | 4.43–5.52% |

### Matched ΔS and coordinated behavior

ΔS is the difference in held-out TPR at the predeclared approximately matched
FPR operating point. Units are percentage points. The intervals below are
paired normal-approximation 95% intervals on labeled non-nominal samples,
conditional on the synthetic experiment. Both rational comparators have
the same non-nominal predictions as their exact √2 equivalents in aggregate.

| Geometric method | vs B full box | vs B full sphere | vs D covariance |
| --- | ---: | ---: | ---: |
| Exact √2 box | +17.56 [16.42, 18.71] | +33.65 [32.31, 34.99] | −3.88 [−4.41, −3.34] |
| Exact √2 sphere | +18.17 [17.03, 19.31] | +34.26 [32.93, 35.59] | −3.27 [−3.81, −2.73] |

The stronger covariance baseline is decisive in this experiment. For the
2,304 coordinated cases alone, the exact sphere gains 24.78 pp over the
full box and 32.47 pp over the full sphere, but **loses 9.64 pp** against
covariance (paired approximate 95% interval −11.21 to −8.06 pp). The exact
box loses 11.46 pp against covariance on the coordinated cases.

| Independent fixed cohort (1152 positives each) | B full box | B full sphere | C √2 box | C √2 sphere | D covariance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Individual resource deviation | 84.29% | 65.54% | 99.74% | 99.74% | 100.00% |
| Mixed coordinated deviations | 35.59% | 17.01% | 99.48% | 99.91% | 100.00% |
| Common-mode coordinated deviations | 50.43% | 53.65% | 32.47% | 35.68% | 54.86% |
| Simulated privilege deviation | 86.37% | 64.24% | 100.00% | 100.00% | 100.00% |
| Simulated file activity | 84.90% | 64.50% | 99.91% | 99.91% | 100.00% |
| Simulated network activity | 84.64% | 64.76% | 100.00% | 100.00% | 100.00% |

**Interpretation:** Perpendicular geometry is responsive to the correlated
synthetic workload's discordant deviations. The advantage is not general:
common-mode deviations are under-detected by the projected configurations,
and a full-state covariance-aware detector recognizes the correlation
structure more effectively overall. The covariance comparison prevents
attributing conventional multivariate discrimination to aperiodicity.
These labels are neither observed intrusions nor real privilege, file or
network events. No deployment-grade security effectiveness follows.

## 3. Mathematical fidelity and rational approximation

Both bases are retained in the audit. The exact √2 construction uses
integer coefficient pairs and positive normalization metadata; no floating
approximation of √2 or √3 is used in its comparisons or calibration. The
analytic orthogonal decomposition and ideal model-set nonperiodicity argument
are given in the specification. The nearby rational reference is not an
aperiodic construction. In both reduced references the *continuous* ambient
dimension is 4, internal rank is 2 and continuous nullity is 2; only the
irrational internal map is injective on the exact integer-tick lattice.
This injectivity does not make a membership decision a full-state test.

The rational unit coefficients differ from the exact irrational normalized
coefficients by at most approximately `1.1551e-5`; the per-pair normalized
coordinate error bound for this schema is `1.9718e-5` (zero offset). The
largest observed nominal coordinate difference across seeds is `6.6638e-6`.
Across all 13,056 behavioral samples the rational versus exact box
predictions disagree **once** (on a nominal sample); the sphere predictions
never disagree. The irrational lattice's ideal mathematical structure is
therefore preserved, not numerically fabricated, yet this finite experiment
provides no measured incremental detection advantage from it. The result
does not prove the absence of any possible future advantage in a different,
independently motivated research construction.

## 4. Calibration, distribution and stability

All seven non-native comparators fit to the same predeclared 95% nominal
acceptance target; 21/21 fit/validation artifacts pass. Fit acceptance
ranges from 95.020% to 95.068% (closed-bound ties account for the difference);
validation ranges from 93.994% to 96.387%. One selection pass per artifact,
no tuning or retry against any held-out data. The exact √2 sphere's radius
is 0.089989–0.093055 normalized units over the three seeds; the box half-width
is 0.083278–0.085520. Seed ranges:

| Method | Held-out TPR range | Held-out FPR range | Shifted nominal FPR (pooled) |
| --- | ---: | ---: | ---: |
| B full box | 69.40–72.53% | 4.83–4.93% | 35.42% |
| B full sphere | 52.60–57.81% | 4.59–6.20% | 38.61% |
| C exact box | 88.28–89.19% | 4.25–5.08% | 17.84% |
| C exact sphere | 89.06–89.45% | 4.93–5.32% | 18.82% |
| D covariance | 91.84–93.06% | 4.15–5.71% | 30.92% |

The shifted cohort is independently labeled **nominal**: all additional
constraints experience substantially increased FPR under this workload
shift. The reduced geometry is less sensitive to this particular shift,
consistent with its weaker response to common-mode non-nominal cases; this
is not blanket robustness. In the stronger fixed validation-drift check,
the fit-only sphere candidate remains identical and validation fails in all
nine tested projection/seed combinations. Shifted validation acceptance is
0.44–0.63% for the full sphere and 17.48–19.87% for both projected spheres.
All nine explicitly non-nominal split submissions are rejected; no automatic
configuration change occurs. This does not test undetectably mislabeled
or adversarially curated nominal data.

The descriptive uncalibrated sphere ablation (same 0.1 radius for all
dimensions) accepts 14.01–17.68% of nominal samples in full state and
97.17–97.51% in internal space. The very different acceptance regimes show
why uncalibrated comparisons would be misleading. All primary comparisons
use independent fit-only calibrated cutoffs.

## 5. Isolation, integrity and reproducibility

All 72 native-policy outcomes across eight methods and three seeds match
the fixed reference. All 147 additional-integrity/containment outcomes across
the seven research/conventional controls and three seeds match. Baseline A
has no interface for these additional observations, and its results are not
pooled into a geometry-specific gain. These conformance cases exercise
malformed/incomplete evidence, feature ordering, stale/known duplicate
observations, reported-origin review and independent containment. Native
governor denies and reviews remain independent; no new authorization path
is enabled. Abstract boundary fixtures accept exact zero margin and reject
negative margin without a tolerance.

The functional archive records **116,976** full decision/audit replay
comparisons with zero mismatches, and **12,288** repeated stress evaluations
with zero mismatches in one full benchmark run. A separate full run under
`PYTHONHASHSEED=19` on CPython 3.12.16 reproduced the complete functional
JSON exactly. Another full functional run under `PYTHONHASHSEED=173` on
CPython 3.13.5 also reproduced it exactly. All share the same functional
digest above; timing is excluded from that digest. This is reproducibility
evidence for those runtimes, not formal verification of every Python version.

Adaptive evasion rate is explicitly `NOT_EVALUATED` (null). The study
analyzes continuous projection information loss and uses independently
specified distribution contrasts and mathematical boundary checks, not an
adaptive or targeted bypass search. Actual operational telemetry, durable
replay state, independent authenticating ingress, unseen adversarial workload
adaptation, and unmarked calibration contamination remain unverified.

## 6. Computational overhead (measured, local host)

CPython 3.12.16, Linux x86_64 (`Linux-6.18.64`, glibc 2.41). Each timing run
evaluates 4,874 cases per model/seed. The table below shows the median across
three seeds of each reported per-seed statistic (not a percentile pooled
across all samples). End-to-end includes the existing governor and the
benchmark's respective reporting/audit path; A includes its snapshot digest
for replay. The covariance control is a compact reference audit rather than
the full geometric coordinate record. Memory is Python `tracemalloc` peak
over the separate 512-repeat workload, including bounded existing history;
it is not process RSS. Actual measurements for all seeds are in the archive.

| Method | Median µs | p95 µs | p99 µs | Eval/s | CPU ms per run | Peak traced bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A existing | 24.61 | 31.93 | 64.93 | 37468 | 130.1 | 128978 |
| B full box | 84.34 | 109.69 | 171.92 | 11197 | 435.0 | 132720 |
| B full sphere | 78.70 | 105.74 | 169.58 | 11581 | 420.8 | 133134 |
| C rational box | 81.86 | 121.87 | 209.65 | 11152 | 436.9 | 133244 |
| C rational sphere | 78.60 | 105.98 | 174.35 | 11879 | 410.3 | 133334 |
| C exact √2 box | 82.51 | 107.28 | 158.95 | 11446 | 425.6 | 133354 |
| C exact √2 sphere | 79.91 | 101.21 | 124.17 | 11947 | 407.7 | 133442 |
| D covariance | 48.07 | 68.60 | 112.80 | 19249 | 253.2 | 129990 |

The exact sphere's median latency overhead is approximately 3.25× A and its
median per-seed traced allocation increase is 4,552 bytes. CPU time is about
3.13× the baseline median. The covariance control is both more accurate on
these cohorts and faster in this harness. The exact algebraic representation
has similar measured cost to the rational reference; no general resource or
production latency guarantee is established.

## 7. Engineering verification and compatibility

Files added:

- Six requested modules under `ailee/domains/cybersecurity/geometric/`.
- `tests/test_cybersecurity_geometric.py` and
  `tests/test_cybersecurity_geometric_benchmark.py`.
- `scripts/cybersecurity_geometric_benchmark.py` and the archived JSON.
- Mathematical/threat/invariant specification and this results report.

Only documentation links were added to the existing README and Cybersecurity
Domain documentation. No existing code, action wrapper, provenance checker,
Local Computing adapter, public API, existing test, dependency list, release
version or operational policy was changed. The observer uses the actual
existing typed cybersecurity decision and audit enums; the benchmark calls
the unmodified governor directly. The math engine's immutable, validated
evidence conventions are reused, but its Δv floating-point engine and the
generic stateful replay buffer are intentionally not repurposed for exact
geometry. G1–G13 in the specification are implemented and exercised by
contract tests, including exact algebraic reference comparison, generated
property checks, boundary, configuration/input limits, split integrity,
authority/containment truth table, deterministic replay and guards against
execution or native adapter/network/process calls. These finite tests are
not a formal proof of all runtime behavior.

Executed local verification (existing repository dev/test dependencies, no
new runtime dependency):

| Command/check | Actual result |
| --- | --- |
| `python -m pytest -q tests` before changes | 1257 passed, 1 skipped, 142 warnings |
| Focused existing cybersecurity + math engine before changes | 88 passed |
| Focused new geometric/benchmark + existing cybersecurity/math after changes | 183 passed (95 new, 88 existing) |
| `python -m pytest -q --disable-warnings tests` after changes | **1352 passed**, 1 skipped, 142 warnings |
| `python -m compileall -q ailee tests scripts/cybersecurity_geometric_benchmark.py` | success |
| Black check (`--target-version py39`) on all nine added Python files | success |
| Python 3.9 grammar parse on all nine added Python files | success; not a Python 3.9 runtime test |
| `uv build --wheel` and clean wheel install/import from outside the repository | success; version remains `10.3.0`, exact irrational projection smoke passed without third-party runtime dependencies |
| `PYTHONHASHSEED=0 python -m scripts.cybersecurity_geometric_benchmark --output tests/fixtures/cybersecurity/geometric_phase1_results.json` | COMPLETE, exit 0 |
| `PYTHONHASHSEED=19 python -m scripts.cybersecurity_geometric_benchmark --no-timing --output /tmp/geometric_phase1_replay.json` | COMPLETE, exact functional equality, exit 0 |
| `PYTHONHASHSEED=173 python3.13 -m scripts.cybersecurity_geometric_benchmark --no-timing --output /tmp/geometric_phase1_py313.json` | COMPLETE, exact functional equality, exit 0 |

The replay output filenames in the table illustrate new temporary output
paths; only the first timed archive is committed. The existing local full-suite
skip (the Windows/macOS native Local Computing integration test on a Linux
host) and warning counts are unchanged. CI's Python 3.9–3.11 matrix and native
Rust/TypeScript/C++ jobs were not executed locally; the local run establishes
Python 3.12 regression evidence plus the functional Python 3.13 replay, not
CI results or native platform coverage.

## 8. Recommendation and remaining risk

**Refine the research, reject operational advancement of this version.**
The predeclared distinct-aperiodic-advantage criterion is not satisfied.
The exact irrational construction is a valid mathematical reference and a
useful non-authorizing research module, but the near-rational experiment
essentially reproduces its behavioral findings, and the strong covariance
baseline outperforms it at matched FPR. Projection-related blind spots and
workload sensitivity remain material, in addition to overhead and the
unverified threat categories.

A later independent study would need a new, frozen workload specification,
authentic and representative observations, clear reasons for geometry beyond
standard covariance, an explicit comparison of full-state information and
retained parallel context, independently maintained hard security controls,
replicated calibration/drift analysis, bounded availability budgets and
independent verification. Do not tune this construction against the archived
held-out data or assume that its ideal aperiodicity implies security. Keep
the geometric finding experimental and the original AILEE authority path
unchanged. No release promotion or automatic activation is recommended.
