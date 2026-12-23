# Game AI Governance — research roadmap and gates

**Design down. Prove up. Govern before acting. Preserve autonomy.**

The domain is deliberately opt-in, engine-independent and experimental.
Phase 1 established the architectural specifications; Phase 2 (frozen concrete
schema and defensive fixtures) and Phase 3 (pure deterministic evaluator and
verification suite) are implemented inside `ailee/domains/game_ai/` and
`tests/domains/game_ai/`. Each later phase requires maintainer review and
explicit approval.

## Phase 0 — architectural audit (recorded)

The [domain README](README.md) records the exact verified `main`, published
release, source version, exact-commit CI, pre-change local regression, domain
inventory and public interface boundaries. Keep that starting evidence
separate from later feature-branch results. Existing behavior and unrelated
findings remain untouched.

## Phase 1 — specification foundation (completed; historical scope)

Deliver only the inert package marker and the six domain documents. Review
the [contracts](CONTRACTS.md), [14 invariants](INVARIANTS.md),
[threat model](THREAT_MODEL.md), and [benchmark methodology](BENCHMARKS.md)
for consistency, scope, evidence ownership, non-authorizing outcomes and
independent engine validation. Verify links, package discovery, Python
compatibility, import/registry isolation, unchanged version/public API and
applicable existing regressions. A draft PR is the handoff; no merge, release,
governor, fixtures, engine dependency, or provider integration is part of
this phase.

## Phase 2 — frozen concrete schema and defensive fixtures (implemented & verified)

- Delivered [schema.py](schema.py): strictly typed, `frozen=True`, Python 3.9+
  compatible immutable contracts (`Verdict`, `InvariantStatus`, `ReasonCode`,
  `IdentityContext`, `ObservationScope`, `AsymmetricRule`,
  `WorldRulesSnapshot`, `MutationSpec`, `ActionProposal`, `EvaluationContext`,
  `InvariantResult`, `DecisionVerdict` with `is_bearer_credential: Literal[False] = False`),
  plus `canonical_json_bytes(...)`, `canonical_sha256(...)`,
  `parse_strict_json_bytes(...)`, `compute_proposal_payload_hash(...)`, and
  `compute_replay_set_digest(...)`.
- Delivered [fixtures/](fixtures/manifest.json): SHA-256 manifest-pinned frozen
  JSON defensive scenarios: `baseline_allow.json` (6 scenarios including
  legitimate declared asymmetric rules), `adversarial_invariants.json` (29
  scenarios covering all 14 invariant IDs `GAI-01`..`GAI-14`), and
  `consume_and_toctou.json` (7 consume-boundary TOCTOU/replay cases).
- Verified deep immutability, defensive container freezing, bounded ingress,
  canonical digest determinism across `PYTHONHASHSEED` values, and zero
  modifications to root `ailee.__all__` (289 exports) or
  `get_available_domains()` (19 entries).

## Phase 3 — pure deterministic evaluator & defensive verification (implemented & verified)

- Delivered [evaluator.py](evaluator.py): pure stdlib-only deterministic
  `evaluate_game_action(identity, observation, world_rules, proposal, context) -> DecisionVerdict`
  plus consume-boundary revalidation helper `verify_consume_binding(...)`.
  Zero network calls, filesystem writes, subprocesses, randomness, ambient
  clocks, or global mutable state.
- Enforces deny-before-review-before-allow fail-closed precedence across an
  explicit check order covering all 14 invariants (`GAI-01`..`GAI-14`); `ALLOW`
  is strictly scoped eligibility (`is_bearer_credential = False`), never
  execution authorization or a bearer credential.
- Verified via `tests/domains/game_ai/` (`test_schema_and_determinism.py`,
  `test_invariants_14.py`, `test_asymmetry_and_overrestriction.py`,
  `test_isolation_and_replay.py`, `test_microbenchmark.py`): the PR reports 29 tests passing (21 test functions, including one nine-case parameterization),
  14/14 invariants covered in both positive and adversarial paths, 0 false
  `ALLOW` results, and legitimate declared asymmetric rules preserved without
  overrestriction. See [BENCHMARKS.md](BENCHMARKS.md) for measured offline
  microbenchmark numbers.

### Explicit remaining limitations (Phase 2/3 boundary)

- **No live game-engine consume boundary:** Validation uses offline synthetic
  fixtures and in-process Python harness calls; no live game engine enforces
  disclosures or commits state transitions.
- **No external authentication service:** `IdentityContext` attestation digests
  and permissions are synthetic harness inputs, not cryptographically verified
  external identity tokens.
- **No persistent transaction engine:** Evaluation never persists nonces,
  inventories, or world state; no coupling to `World-Shard-Continuity` or any
  external transaction coordinator exists.
- **No real player-study entertainment metrics:** Offline synthetic compliance
  and microbenchmark throughput do not measure human enjoyment or gameplay fun.

## Phase 4 — reproducible research (proposed, not authorized)

Pre-register the offline comparison protocol described in the benchmark
methodology. Publish fixture provenance, partitions, exact commands and
environment, independently adjudicated labels where available, all relevant
counts/timings and limitations. Compare governed and ungoverned agents with
the same ordinary engine rules. Report negative or inconclusive results as
such. Only independently supported evidence can justify a bounded claim
about compliance, responsiveness or gameplay impact.

## Later — optional integration research (not scheduled)

If independently approved, design an engine-owned adapter with established
identity, pre-disclosure observation controls, current authoritative rule
validation, atomic applicable state checks and separate audit/commit
semantics. Any World Shard Continuity composition is an optional separate
research effort; neither repository depends on the other. Qualify concrete
engine behavior and failure paths before operational claims. Packaging/release
changes and public API registration require their own decisions.

## Unresolved research questions

- Which game-specific action classes need governance, and how can protected
  effects be classified without needlessly interrupting ordinary simulation?
- What minimal, independently established evidence is sufficient for scoped
  views and permissions without turning explanations into information leaks?
- How do logical ticks, authority epochs, mutable asynchronous state and
  replay facts affect deterministic decision replay and safe consumption?
- Which configurable asymmetric rules preserve fairness, useful adaptation
  and meaningful agent choice without weakening the mandatory invariants?
- How much unnecessary review/denial is introduced by incomplete evidence,
  and which evidence-refresh patterns preserve legitimate responsiveness?
- Under what workloads can evaluation overhead be bounded without unsafe
  fallbacks? How can gameplay proxies and actual player enjoyment be measured
  separately and honestly?
- Where is the authoritative transaction boundary for a persistent change,
  especially when an optional continuity guard is unavailable, concurrent
  changes occur, or a result becomes stale?

No future phase is implemented or initiated by this document.
