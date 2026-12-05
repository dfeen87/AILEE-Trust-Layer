# Geometric Cybersecurity Governance — Phase I research specification

**Status:** Experimental, opt-in, offline and non-authorizing. No release version
change. **Design down. Prove up.**

## 1. Research question and attribution

Marcel Krüger and Don Michael Feeney Jr., *Cryptanalysis of Aperiodic Cut-and-Project
Window Maps as Candidate One-Way Functions* (draft, May 2026), investigate a toy
map combining a modular linear image with an acceptance-window predicate:

`f(x) = (Ax mod q, χW(π⊥(x + γ)))`.

The authors' calibrated experiment reports no demonstrated incremental
resistance to the tested lattice-reduction recovery methods. That negative
result is preserved. This implementation adapts **only** the superspace
decomposition, geometric conditioning and acceptance-rate calibration idea.
It implements neither the modular map nor a one-way function, signature,
encryption primitive, or quantum-security mechanism. The manuscript and any
associated research source code are not redistributed here.

The new hypothesis is whether the distinct geometry of a perpendicular-space
window can usefully constrain synthetic operational observations, beyond
matched full-state deterministic and statistical controls. In particular,
does retaining an irrational cut-and-project construction matter empirically,
as opposed to a nearby rational rotation? The outcome is not assumed.

## 2. Mathematical fidelity

### Ambient state and exact decomposition

Let `x(t)` be an ordered vector of normalized observations, represented by
integer ticks (one tick = 1/10,000 normalized units). Its ambient space is
`R^N`; the ideal lattice is `L = (1/10,000) Z^N`. Real operational samples are
bounded lattice points, not a sampling of an infinite physical quasicrystal.
The fixed offset `γ` is expressed in the same ticks and bound into the
projection configuration. No runtime adaptation or quantization is performed.

The implementation explicitly stores both bases of `R^N = E∥ ⊕ E⊥`. Let `R`
be the square matrix whose rows are the parallel then perpendicular bases,
with common positive squared row norm `s`. Exact validation requires
`R Rᵀ = s I`. Thus the rows are independent and the decomposition orthogonal;
the normalized coordinate matrix is `R / √s`. The projection returns both
coordinate systems, with the normalizing factor stored separately:

`u = R∥(x + γ) / √s`, `z = R⊥(x + γ) / √s`, `G(x,t) = χW(z)`.

Coordinates in the code are numerators in feature ticks; physical normalized
coordinates divide additionally by 10,000. `ProjectionResult` stores both
numerator vectors and `s`. A matrix-vector evaluation does not itself prove a
cut-and-project construction or operational security.

### Configuration R — rational reference

`ProjectionConfig.rational` accepts explicit immutable integral row matrices
with a common positive integer denominator `d` and `s = d²`. The identity
reference has `E∥ = {0}` and uses all ambient features. The reduced paired
reference uses the rational unit pair `(5289/9161, 7480/9161)`, whose squared
numerators sum to `9161²`, close to the normalized irrational pair below.
Each pair has an orthogonal parallel row `(c, h)` and perpendicular row
`(-h, c)`. All its coordinates and acceptance bounds are exact rational
numbers, not rounded floating-point products.

For a reduced rational decomposition the infinite lattice has a nontrivial
intersection with the parallel subspace. Its internal lattice image is not
dense in the full internal space. A nonempty ideal projected set using a
bounded window has a nonzero translational period from this lattice
intersection. A non-axis-aligned rational rotation is **not aperiodic**.

### Configuration I — exact irrational cut-and-project reference

For even `N = 2d`, use the direct product of `d` copies of the following
orthogonal decomposition. For each pair of lattice coordinates `(a,b)` after
the offset (expressed in ticks), the normalized coordinates are

`u = (a + √2 b)/√3`, and `z = (b − √2 a)/√3`.

The rows `(1,√2)` and `(−√2,1)` have zero dot product and squared norm 3.
The implementation admits the `SQRT2_CUT_AND_PROJECT` classification only for
this exact paired family, not for arbitrary numerical matrices. The ideal
cut-and-project properties follow analytically:

- Parallel projection restricted to the integer lattice is injective:
  `a + √2 b = 0` for integers implies `a = b = 0`. This holds for each pair.
- The internal lattice image is dense: `Z + √2 Z` is a dense additive
  subgroup of `R` because its generators have irrational ratio; the direct
  product is dense in `R^d`. Pigeonholing fractional parts of integer
  multiples of √2 gives arbitrarily small nonzero elements of the subgroup;
  multiples of such elements approach any real number. Scaling by fixed
  nonzero constants does not affect density. The exact internal projection
  is also injective on this discrete lattice (`b − √2 a = 0` has only the
  zero integer solution).
- For a compact window with nonempty interior and boundary of measure zero
  (both supported window families), the associated ideal model set is
  `ΛW = {π∥(ℓ) : ℓ ∈ L, π⊥(ℓ + γ) ∈ W}`. The observer stores the parallel
  coordinates of `ℓ + γ`, which translate this set by a fixed constant
  without altering its periods. Density implies it is nonempty.
  To see the absence of nonzero translational periods, any period of this
  set must be the parallel image of a lattice difference. Parallel
  injectivity would imply translation by that lattice difference in the
  preimage. All integer multiples of its internal shift would have to
  stay in the compact window. Hence the shift is zero, and internal lattice
  injectivity implies the lattice difference is zero. The period is zero.

This is an analytic statement about the **ideal infinite model set**, not
proof from the finite benchmark, not a claim of aperiodic time series, and
not a property of arbitrary irrational-looking matrices. It also does not
make the membership bit injective, secret, hard to predict or evidence of
trustworthiness. The continuous perpendicular map has rank `d` and nullity
`N − d`; on the integer-tick lattice its exact algebraic coordinates are
injective, but the window discards information about the full state when it
reduces coordinates to membership. These are different statements. The
audit records continuous nullity and the exact lattice-injectivity property
separately; independently verified security facts remain outside the window.

### Representation, approximation and boundaries

An algebraic numerator `a + b√2` is the immutable pair `Quadratic(a,b)`.
Addition and multiplication are exact in `Z[√2]`; the sign of opposite-sign
terms is obtained by comparing `a²` with `2b²`. Equality is exact coefficient
equality since 2 is not a perfect square. Comparisons, Gram validation,
membership and quantile selection have **zero floating-point tolerance**.
Neither `√2` nor `√3` is approximated in the decision path. `√3` is kept as
the common normalization metadata; multiplying the window scale by the
same positive factor preserves membership. The integer-tick representation
is exact after external normalization; the module does not claim that
external measurement/quantization error is zero.

The rational reference intentionally approximates the irrational orientation,
not its infinite-lattice structure. Its coefficient errors relative to
`1/√3` and `√(2/3)` and held-out coordinate/prediction differences are reported.
For a pair with normalized magnitude of each component at most 1 (zero
offset), the absolute coordinate error is bounded by the sum of the absolute
coefficient errors. These small geometric errors do not preserve irrational
lattice density or aperiodicity; rational approximation changes those
properties qualitatively. Display conversion of coordinates/rates to floats
is for reports only, not gates.

`HyperrectangleWindow` has strict positive interval widths and inclusive
endpoints; margin is `min_i(min(z_i − lower_i, upper_i − z_i))` in numerator
units (divide by `√s` for ticks). It is signed face/L∞ slack, not general
Euclidean distance to a corner. `HypersphereWindow` requires a positive squared
radius, and margin is `radius² − Σ(z_i − center_i)²`, in numerator-squared units
(divide by `s` for ticks²). Both contain points of exact zero margin; negative
margin is outside. An invalid point or scale has no margin and is never a
member. Window geometry is compact and non-degenerate. An extra arbitrary
ellipsoid runtime API is not needed in Phase I; the covariance-aware full-state
control explicitly tests ellipsoidal statistical constraints. A rotated
perpendicular box is already generally non-axis-aligned in the ambient space.

## 3. Architecture and compatibility assessment

Baseline: verified `main` at `c3bb40a5807760e8d094ed5b001f7fb2042daee7`.
No existing implementation, public import, policy identifiers, version,
or wrapper path is modified. The new API is explicitly imported from
`ailee.domains.cybersecurity.geometric`.

| Module | Responsibility |
| --- | --- |
| `projection.py` | Exact algebraic arithmetic, schema-bound orthogonal decompositions, validated dimensions/rank/normalization, both coordinates and stable IDs. |
| `acceptance_window.py` | Closed box/ball membership, exact margins, immutable configurations and typed rejection. |
| `calibration.py` | One-shot split-validated nominal quantile calibration and immutable artifacts; separate held-out assessment. |
| `invariants.py` | Typed feature and origin contracts, bounded explicit context and evidence validation, invariant catalogue and counterfactual truth table. |
| `governor.py` | Stateless observer, audit and non-authorizing comparison with an existing decision. |
| `__init__.py` | Intentional Phase I public API; no default configuration or import-time evaluation. |

The actual Cybersecurity Governor supports URL integrity, external link
consistency, redirect/provenance checks, content advisories and scoped action
mandates. Its `CybersecurityAuthorizationRequest`, `CybersecurityDecision`,
`DecisionOutcome`, `CybersecurityAuditRecord`, reason and policy enums are
reused as the existing-decision input to the comparison and the native-policy
baseline. The domain does **not** accept process, file, resource or network
telemetry in that request. `TrustedProvenanceVerifier` checks reported state,
issuer labels, signature-field form and validity; independent authentication
is still an ingress responsibility. `OfflineTestProvenanceVerifier` remains an
explicit fixture verifier. No provenance/authentication logic is duplicated.

`CybersecurityActionWrapper` is the existing execution integration, including
its target binding and hard deny/high-risk review semantics. Even the existing
low-risk review-confirmation option is left intact. The new observer is not
an implementation of the existing governor interface, has no `authorize` or
`execute`, and never invokes the wrapper. The comparison is stricter than the
original optional low-risk review path only as a **counterfactual**. It does not
change it. `LocalComputingTrust` and native OS adapters remain independent;
the OS remains authoritative, and existing path/process/routing race and
capability limitations remain. `ailee.math_engine` implements the founding
Δv equation, not geometry; reuse its explicit validation/immutable
non-authoritative evidence design, rather than passing quadratic coefficients
through its floating-point Δv calculation. The optional general `ReplayBuffer`
is pipeline-oriented and has a wall clock and growing buffer; here exact audit
records are replayed from supplied bounded state instead of building a second
general replay framework.

### Non-authorizing integration

`GeometricGovernor.evaluate(observation, context)` produces one of `ACCEPTED`,
`REVIEW`, `REJECTED`, `INVALID_EVIDENCE`, distinct from `DecisionOutcome`.
`compare(existing_decision, observation, context, containment_active=...)`
returns a separate `CounterfactualComparison`: the recorded existing outcome,
the geometric finding, supplied independent containment state and a
counterfactual pass bit. It does not call the existing governor, change the
decision, execute anything, or persist operational policy. Trusted ingress
captures `comparison_binding_id(original_decision, original_observation)` and
retains it as `ObservationContext.expected_binding_id` independently of the
presented records. It binds the complete framed observation to request ID,
exact UTC microsecond, action tier, canonical target digest, outcome,
authorization flag, reason and policy. The observer also checks the evaluation
millisecond. A missing or different pin prevents a positive comparison.
Standalone geometric evaluation accepts a context without a pin. Creating a
fresh pin from the presented records during comparison provides no independent
evidence of their pairing. Ingress remains responsible for authenticating
telemetry, identity and mandates.

The hypothetical future condition `E(a,t) = C(a,t) ∧ G(x,t) ∧ ¬K(a,t)` is
evaluated only as evidence. Here `C` is a consistent recorded existing `ALLOW`,
and the additional geometric **research** condition also requires valid
evidence and an acceptable origin label. A window member with unverified
reported/model evidence is `REVIEW`, not an accepted disposition. `K` must
be explicitly supplied by trusted integration; unknown/non-Boolean containment
cannot produce a pass. Neither `C` nor the counterfactual bit is a new execution
authorization. No operational enforcement is enabled.

```python
from ailee.domains.cybersecurity.geometric import (
    EvidenceOrigin, FeatureReading, FeatureSchema, FeatureSpec, GeometricConfig,
    GeometricGovernor, HypersphereWindow, ObservationContext, ProjectionConfig,
    Quadratic, SecurityObservation,
)

# Abstract synthetic observations only, not real host telemetry.
schema = FeatureSchema("example/v1", "normalized-example/v1", (
    FeatureSpec("axis_a", -10000, 10000),
    FeatureSpec("axis_b", -10000, 10000),
))
projection = ProjectionConfig.cut_and_project_sqrt2(schema)
window = HypersphereWindow((Quadratic(0),), Quadratic(3_000_000), 3)
observer = GeometricGovernor(GeometricConfig(projection, window, 1000))
observation = SecurityObservation(schema.schema_id, "req-1", "obs-1", 1000, (
    FeatureReading("axis_a", 100, EvidenceOrigin.SYNTHETIC),
    FeatureReading("axis_b", 200, EvidenceOrigin.SYNTHETIC),
))
context = ObservationContext("req-1", "obs-1", 1000, ())
finding = observer.evaluate(observation, context)
record = finding.audit.to_dict()
assert record["experimental_only"]
```

## 4. Evidence, numerical limits and audit

The benchmark schema is `synthetic-cybersecurity/v1`, using the following
ordered, signed normalized-deviation features, each in ticks within
`[-10000,10000]`:

| Feature | Synthetic meaning |
| --- | --- |
| `privilege_change_deviation` | Deviation of a simulated privilege-related workload indicator. |
| `file_access_deviation` | Deviation of a simulated file-activity indicator. |
| `network_activity_deviation` | Deviation of a simulated network-activity indicator. |
| `resource_use_deviation` | Deviation of a simulated resource-use indicator. |

These are not privilege levels, paths, packets, credentials or measurements.
All comparators see the same four features and use the same explicit
normalization. The schema version, normalization ID, exact bounds and ordering
are content-addressed. No permutation, missing dimension, bool, float (even
finite), NaN/infinity, non-tuple or out-of-range numeric input is coerced,
clamped, imputed or accepted. Upstream measurement, feature normalization,
authentication, independent hard security policies and the clock are external
responsibilities.

Each typed reading records its origin: `SYNTHETIC`, `VERIFIED_AT_INGRESS`,
`REPORTED`, or `MODEL_OUTPUT`. These labels describe a caller-supplied
observation category; they do not verify a signature, sensor or identity.
Reported/model evidence inside the window is review-only. Trusted context
independently supplies the expected request/observation IDs, evaluation epoch
milliseconds, and a bounded tuple of known prior observation IDs. Future,
stale, missing, contradictory or known duplicate evidence is invalid. Exact
age equal to the configured bound is valid. No clock is read from the OS.
Replaying identical inputs/context for research returns the same record; real
deduplication must be durable and atomic at ingress. A supplied empty or
incomplete history is not independently verified here.

Bounds: at most 16 features, absolute feature and offset ticks ≤ 1,000,000,
matrix components and rational denominator ≤ 10,000, squared normalizer ≤
100,000,000, algebraic components ≤ 2^120. Projected coordinate components
are further limited by the maximum bounded matrix sum; window squared
components by the corresponding squared-distance bound. Identifiers are
bounded ASCII up to 128 characters; prior IDs ≤ 256; freshness ≤ 24 hours;
calibration/validation splits each ≤ 4096 records. Exact-type and length
checks precede arithmetic/iteration, including rejecting oversized tuples.
Configuration Gram validation is O(N³), projection O(N²), membership O(m),
and evidence/audit work bounded by feature count and prior-ID limit. The
observer holds no growing state or automatic history. Deliberately malformed
bytes may consume memory before conversion to Python objects; bound parsing
and memory/process-level controls still belong to ingress.

Every handled evaluation returns a frozen record with stable configuration,
schema/projection/window/calibration identifiers, exact validated evidence and
context snapshots, their SHA-256 content identifiers, disposition/reason, both
coordinate vectors, scale, margin and kind when evaluated, nullity and lattice
metadata. The audit ID binds these fields; the comparison ID binds the audit
and recorded existing outcome. Retain the referenced immutable schema,
projection, window and calibration configuration outside the audit when later
reconstruction is required; a digest alone is not its content. SHA-256 is
ordinary content addressing, **not** a signature or proof of authenticity.
A structurally bounded but invalid frame
(e.g., wrong feature order or stale timestamp) is retained and bound. An
unframeable/malformed object is not serialized or echoed: the failed frame's
digest is explicitly absent and the structured rejection is retained. Such an
opaque malformed payload cannot be exactly reconstructed from the record.
External parsing, audit persistence, process integrity, privacy/retention,
and resource exhaustion beyond the bounded API are not solved by this
research observer. No real telemetry or user data should be supplied in Phase I.

## 5. Security contracts and verification obligations

| Invariant | Implemented contract / verification |
| --- | --- |
| G1 Determinism | Explicit state, algebraic comparison, domain-separated IDs; generated numerical properties and cross-hash-seed replay. |
| G2 Input integrity | Exact typed, bounded frames with schema/order/range validation; invalid evidence cannot have an accepted disposition. |
| G3 Authority preservation | Comparison requires original consistent `ALLOW`; DENY and REVIEW never satisfy it. Original decision unchanged. |
| G4 Containment precedence | Supplied active or unknown independent containment makes the counterfactual false. |
| G5 Configuration integrity | Frozen tuple-backed configurations, exact Gram/window checks, no active update API; invalid replacement cannot mutate existing observer. |
| G6 Evidence binding | Digests bind schema, order, validated observation, context and configuration. A positive comparison requires the independently retained decision/observation pin. |
| G7 No fallback authorization | Invalid evidence, mathematical errors, invalid/failed calibration or missing containment have no successful comparison. No default window or policy relaxation. |
| G8 Computational boundedness | Fixed dimensional/bit/tuple/sample caps; one bounded sort, bounded arithmetic, no unbounded history. |
| G9 Experimental isolation | No execution/adapters/networking; comparison consumes an already-computed decision. Tests guard against authorization/wrapper calls. |
| G10 Auditability | Typed reasons, exact coordinates/margins and scale, frame digests or explicit absence, repeatable audit records. |
| G11 Calibration integrity | Fit/validation roles and independent split IDs/seeds/sample IDs; held-out assessment is a separate read-only call; fit candidate never changes from validation. |
| G12 Projection integrity | Record continuous rank loss and discrete lattice injectivity separately; membership never proves full-state security. |
| G13 Origin is not authentication | Caller origin labels do not authenticate observations; actual identity, permissions and provenance remain independent. |

These are software contracts and verification obligations. The analytic
decomposition/lattice statements above are separate mathematical arguments.
Finite tests, property checks and deterministic replay are not formal
verification of all execution environments or proof of security.

## 6. Threat model (defined before evaluation)

Assume configurations, architecture, feature order and window parameters are
public. There is no reliance on obscurity or on an attacker being unable to
observe dispositions. The trusted process and independently supplied ingress
context are trust boundaries, not attacker-controlled code execution inside the
Python interpreter. The research evaluation is limited to fixed offline
case distributions and defensive conformance checks.

| Threat category | Defensive boundary and remaining limitation |
| --- | --- |
| Single-feature or coordinated deviations | Compare against matched per-feature/full-state/covariance controls; acceptance may miss genuine anomalies. |
| Malformed, nonfinite or incomplete observations | Bounded type/schema/order checks, invalid outcome; parsing limits are external. |
| Stale/replayed observations | Explicit freshness and known prior IDs; authenticity, durable replay state and atomic binding remain at ingress. |
| Continuous projection blind spots | Exact dimension/nullity metadata, analytic lattice distinction, independent mixed/common-mode cohorts and full-state controls. Membership still loses information. |
| Numerical boundary ambiguity | Exact sign and inclusive boundary, no tolerance/clamping; mathematical boundary fixtures. Upstream quantization remains a limitation. |
| Calibration contamination or drift | Reject explicit non-nominal/malformed samples and overlapping splits; validation cannot refit. Undetected label manipulation and unrepresentative workloads are unresolved. |
| Configuration/schema substitution | Immutable checked types and content IDs; independent configuration authenticity/storage is external. |
| Resource pressure | Dimension, integer, ID and sample bounds; sustained fixed workload and elapsed/CPU/allocation measurement. Host-level availability is not established. |
| Adaptive behavior informed by dispositions | No protection claim. Fixed cohorts estimate passive false negatives only; no adaptive evasion/search experiment is implemented or measured. |

No real privilege change, file operation, network activity, external target,
payload, intrusion or attack workflow is executed by the benchmark. The
projection-rank risk is analyzed mathematically and by independent synthetic
distribution contrasts; no targeted bypass generator is included. Boundary
fixtures operate on abstract mathematical coordinates, not optimized inputs
against a policy. An adaptive adversarial evasion rate is explicitly not
measured. This is a limitation against the full adversarial knowledge model.

## 7. Calibration method

The paper's ~1% acceptance normalization is not an operational policy target.
This protocol predeclares **95% nominal acceptance** (5% synthetic false-positive
budget) to compare detectors under reasonably common nominal retention. It is
an illustrative research budget, not a real operational false-positive SLA.
Windows have zero fixed center in normalized coordinates. In fit data, compute
max absolute centered internal coordinate for a symmetric box or squared
Euclidean centered norm for a sphere. For `n` fit scores and target `p` in
basis points, select ordered rank `round-half-up(n p / 10000)` and the associated
closed bound. No random or adaptive search, interpolation or retry is used.
Overacceptance due to ties can fail the stated tolerance. One sort and one
selection pass are bounded by the sample cap. Fit must be within 25 bp, and
independent validation within 250 bp of target. A validation miss is recorded
as failure, not retuned. These tolerances are protocol constants, not inferred
from held-out results.

`CalibrationDataset` has explicit role, versioned workload/schema IDs, seed,
ordered labeled records and distinct sample IDs. Fit and validation must be
distinct by IDs, seed and sample IDs. The observer also checks a content ID
of the sorted tick vectors with multiplicities. Complete copies remain
ineligible after renaming or reordering, including during held-out assessment.
Individual repeated measurements remain admissible on a quantized grid.
Partial copying and undisclosed common origins can escape these checks.
Require at least 128 samples by default, at least five
expected samples in each tail, feature variability, and projected coordinate
variability for calibration/validation. A constant or degenerate sample set,
non-nominal label, malformed or oversized data, overlap, invalid bound or
missed tolerance yields an explicit failure; no fallback window is returned.
Simple diversity checks are not a statistical guarantee of representativeness.
Neither declared split identity nor labels can prove independent truthful
sample collection; that remains an external research responsibility.

Version 2 artifacts bind all split-report metadata, ordered sample IDs,
multiset IDs, fit and validation data digests, counts, seeds, selected bound,
ties, observed rates, status and reason. The closed quantile rank must fall
within the reported tie group. A recipient with independently retained source
records can call `artifact.verify_sources(projection, fit, validation)` to
recompute the window and both reports. Wilson
95% intervals are available for rate reporting only. `assess_held_out` never
changes an artifact or window. `GeometricConfig.from_calibration` explicitly
constructs a new observer from a passing compatible artifact; it cannot apply
a failed one. A manually specified research window is possible only by
explicit validated construction, not as an automatic fallback.

## 8. Predeclared comparative benchmark protocol v1

Run `scripts/cybersecurity_geometric_benchmark.py`, which contains the fixed
offline generator, schema, split rules, comparator definitions and metric
calculations. No real telemetry, targets or arbitrary workloads are accepted.
The SHA-256 counter-based deterministic generator is solely for synthetic
data (not a security RNG). Seeds are `20260529`, `20260601`, `20260607`, with
separate derived split/cohort seeds and disjoint sample identifiers. Per seed:

- 2,048 calibration and 2,048 validation nominal observations.
- 2,048 held-out nominal observations plus 384 for each of six fixed
  non-nominal distribution cohorts: individual resource deviation, mixed
  coordinated deviations, common-mode coordinated deviations, simulated
  privilege deviation, simulated file activity, and simulated network activity.
- An additional 512 shifted **nominal** observations are reported separately
  to assess robustness under workload drift.
- Three native-policy and seven integrity/containment conformance cases are
  reported separately, never pooled into behavioral detection performance.
- 512 repeated fixed observations per comparator for stress/reproducibility
  and Python allocation reporting, in addition to the full replay pass.

The nominal generator models two correlated workload-feature groups with
independent integer noise. The two paired projection configurations do not
see held-out labels or optimize their rows. The fixed cohorts are distribution
contrasts independent of any fitted classifier, covering both discordant and
common-mode changes. Group structure is an assumption of this synthetic
experiment; it may favor some detectors and is not claimed to represent
general cybersecurity workloads. All comparators see identical observations,
normalization, explicit context, base requests and containment state.

| Comparator | Mechanism |
| --- | --- |
| A (`A_existing`) | Actual unmodified `CybersecurityGovernor.authorize`; ALLOW vs non-ALLOW. No telemetry API: native-policy reference, **not** a matched behavioral comparator. |
| B (`B_full_box`) | A + common integrity constraints + full-state per-feature threshold (identity box). |
| B (`B_full_sphere`) | A + common integrity constraints + full-state Euclidean ball (identity sphere). |
| D (`D_covariance`) | A + same integrity constraints + full-state regularized Mahalanobis score (covariance-aware). |
| C (`C_rational_box`, `C_rational_sphere`) | A + same integrity constraints + rational orthogonal 4→2 projection and respective window. |
| C (`C_sqrt2_box`, `C_sqrt2_sphere`) | A + same integrity constraints + exact irrational paired cut-and-project 4→2 projection and respective window. |

A sees all the evidence its existing request supports; it naturally has no
behavioral telemetry discrimination on these requests. The common integrity
gate is not attributed to geometry. All other models use the same nominal
target, fit/validation/held-out splits and calibration tolerances. Covariance
fit uses the calibration population mean and population covariance with fixed
diagonal regularization `25²` ticks², exact rational matrix inversion for the
four-dimensional problem, then the identical closed score quantile. It sees
all four features, not just projection coordinates. Its validation/held-out
data do not influence the fitted mean, precision matrix or cutoff.

Positive reference labels are synthetic non-nominal cases; a flag is a
non-pass (including review or invalid evidence), not attack prevention. Report
TP, FP, TN, FN, TPR/recall, FPR, TNR, FNR, precision and F1, count/denominator
and Wilson 95% intervals for proportions, per cohort, seed and pooled. Rates
with zero denominator are undefined, not zero. Precision/F1 depend on this
artificial class mix. For each C-vs-B/D comparison, predeclare matching as an
observed FPR gap no larger than **150 bp (1.5 percentage points)** at the
fit-only operating point; report raw `ΔS = TPR_C − TPR_baseline` for all and
matched ΔS only when that tolerance is satisfied. Also report paired ΔS for
the combined coordinated cohorts with approximate paired 95% normal intervals
and counts of discordant predictions. Do not move cutoffs after seeing test
labels. A missing/failed calibration is retained, never removed selectively
from pooled coverage. Intervals are approximate conditional synthetic
statistics; correlated workload structure, repeated seed conditions, multiple
comparisons and only three seeds limit inferential claims.

Ablations: full-state vs projected dimension, box vs sphere, near-rational vs
exact irrational orientation and lattice structure, descriptive fixed-radius
(0.1 normalized unit) vs calibrated sphere on nominal data, and native hard
policy vs additional telemetry conditions. The fixed-radius ablation is not
FPR-matched. All feature normalization is deliberately held constant; no
independent normalization effect is inferred. The archive also reports
orientation approximation error, held-out disagreement, exact continuous
rank/lattice metadata, seed-to-seed boundary and TPR/FPR variation, labeled
non-nominal split rejection and fixed validation-drift results. No adaptive
evasion rate is claimed; passive FNR is not an adaptive evasion measurement.

Compute overhead: timed end-to-end path includes the same unmodified native
governor, integrity checks and respective research/audit calculation. Report
median, p95, p99, throughput, process CPU time, and `tracemalloc` peak during
the separately repeated fixed workload. This is Python allocation peak, not
RSS or a platform-wide resource guarantee. The covariance comparator has a
compact research digest instead of the two-coordinate geometric audit;
latency comparisons include this implementation difference. Performance is
descriptive for the host/runtime, not a tuning criterion. The full functional
record has a digest independent of measurement timing.

### Falsification and decision rule

No general advantage is established unless the geometric methods outperform
the strong matched full-state controls, including the covariance-aware one,
with a credible coordinated-deviation result and no unacceptable losses on
other independently defined cohorts. An advantage that disappears at matched
FPR, or one present equally in the near-rational reference, is not evidence
for a distinct aperiodic contribution. Projection blind spots, unstable or
contaminated calibration, loss of determinism, and impractical resource cost
are reasons to reject or refine. Preserve unfavorable results. Changing this
methodology requires documenting the reason and an independently specified
new evaluation; never tune against the archived held-out set.

## 9. Reproduction and results

From the repository root (Python >= 3.9, stdlib runtime, existing pytest dev
dependency):

```sh
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_cybersecurity_geometric.py tests/test_cybersecurity_geometric_benchmark.py
python -m pytest -q tests/test_cybersecurity_domain.py tests/test_cybersecurity_adversarial.py
python -m scripts.cybersecurity_geometric_benchmark --output /tmp/geometric-phase1.json
PYTHONHASHSEED=19 python -m scripts.cybersecurity_geometric_benchmark --no-timing --output /tmp/geometric-phase1-replay.json
```

The output path must be new; the harness refuses to overwrite an archive.
The two `functional_digest` values should match under the documented runtime
contract. Hardware and timing fields necessarily vary. The executed results
and recommendation are documented in [the Phase I results](CYBERSECURITY_GEOMETRIC_RESULTS.md),
with machine-readable evidence under `tests/fixtures/cybersecurity/`.
The original archive is reproducible at commit
`f9517ed4d3b1b5975720c78c786ec34346ffe9d8`. Policy version 2 gives
hardened audits new IDs. Use `--verify-original` to compare classifications
and fitted parameters across revisions. The [independent validation report](CYBERSECURITY_GEOMETRIC_VALIDATION.md)
contains the fresh-seed protocol, reproduction commands and measured results.

## 10. Operational transition is out of scope

Phase I success means bounded implementation and reproducible falsifiable
research, not a positive detection result. Independent review would still need
representative authenticated observations and normalization, independently
maintained hard invariants and containment, robust calibration governance,
privacy/retention and durable replay controls, stronger threat validation,
availability/performance budgets and independent replication. Even an ideal
aperiodic model set provides no cryptographic hardness or authority by itself.
No activation or public release-version change is included.
