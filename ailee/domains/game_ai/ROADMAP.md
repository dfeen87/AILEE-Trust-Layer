# Game AI Governance — research roadmap and gates

**Design down. Prove up. Govern before acting. Preserve autonomy.**

The domain is deliberately opt-in, engine-independent and experimental.
Each later phase requires maintainer review and explicit approval. This work
ends at the Phase 1 foundation and does not authorize implementation, release
or automatic progression to Phase 2.

## Phase 0 — architectural audit (recorded)

The [domain README](README.md) records the exact verified `main`, published
release, source version, exact-commit CI, pre-change local regression, domain
inventory and public interface boundaries. Keep that starting evidence
separate from later feature-branch results. Existing behavior and unrelated
findings remain untouched.

## Phase 1 — specification foundation (this draft)

Deliver only the inert package marker and the six domain documents. Review
the [contracts](CONTRACTS.md), [14 invariants](INVARIANTS.md),
[threat model](THREAT_MODEL.md), and [benchmark methodology](BENCHMARKS.md)
for consistency, scope, evidence ownership, non-authorizing outcomes and
independent engine validation. Verify links, package discovery, Python
compatibility, import/registry isolation, unchanged version/public API and
applicable existing regressions. A draft PR is the handoff; no merge, release,
governor, fixtures, engine dependency, or provider integration is part of
this phase.

## Phase 2 — minimal offline reference evaluator (proposed, not authorized)

First review and freeze concrete record schemas, canonical representations,
explicit bounds, reason precedence and provisional synthetic labels in a
separate reviewed change. Then, if approved, implement a standard-library-only
categorical evaluator and conformance tests with an independent synthetic
authority harness. Cover malformed inputs, explicit context, determinism,
scope, ownership, time/version binding and all three outcomes plus benign
cases. Verify no action or persistent-state side effects and no changes to
other domains. Do not add an engine or provider adapter. Gate progression on
reviewed requirements, real passing tests and documented unverified bounds;
a finite test suite does not establish enforcement outside the harness.

## Phase 3 — defensive validation (proposed, not authorized)

Expand original synthetic cases using the threat families, including
conflicting facts, isolated scopes, revoked permissions, malformed data,
privacy canaries and changes between evaluation and a simulated authoritative
consume boundary. Freeze expected labels before measurement and evaluate
benign controls, false allowance, false denial, unnecessary review and replay
consistency. Record actual evidence and unresolved defects. No live service,
real game-client bypass, or external system testing is in scope.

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
