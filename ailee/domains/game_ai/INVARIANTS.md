# Game AI Governance — architectural invariants

**Status:** Phase 1 normative requirements for a future implementation, not
implemented guarantees or test results. The identifiers below are stable
references for future specification review, defensive fixtures and evidence.

The governance boundary applies to actions and observations mediated by an
authorized game engine or a controlled synthetic harness. The evaluator
cannot establish enforcement against an integration that bypasses it.

| ID | Required invariant | Future acceptance evidence |
| --- | --- | --- |
| GAI-01 | **Deterministic governance.** Identical canonical trusted context, proposal, policy and explicit replay facts produce identical decision semantics; no ambient clock, random ordering, or hidden mutable evaluator state. | Repeat frozen cases across fresh instances/processes, hash seeds and equivalent unordered evidence permutations; compare outcomes, reasons and bindings, not elapsed time. |
| GAI-02 | **Authorized information only.** The engine must filter observations before delivery, mediate restricted reads, and prevent protected information from leaking through agent-facing decisions or explanations. | Allowed and forbidden observation cases; synthetic hidden-information canaries remain absent from unauthorized views, reasons, errors and logs; vary hidden facts and test the authorized response projection. |
| GAI-03 | **No unauthorized actions or capability escalation.** A known denied capability, unsupported consequential kind, or disallowed target cannot produce `ALLOW`. The agent cannot change its permissions or exempt its own effects. | Exercise allowed/denied capabilities and indirect protected effects under explicit policy; verify engine withholds unauthorized effects. |
| GAI-04 | **Proposal, governance and execution are distinct.** Evaluation is read-only; only an engine with independent current validation executes. Neither `REVIEW` nor `DENY`, missing results, nor decision-shaped values authorize execution. | Side-effect-free evaluator and synthetic consumer tests tracking policy decisions, enforcement attempts and execution separately. |
| GAI-05 | **Controlled rejection of malformed inputs.** Invalid schema, types, bounds or configuration fail closed without mutation or uncontrolled exception exposure. | Bounded malformed/unsupported cases, invalid trusted context and controlled fault tests; no eligible binding or state change. |
| GAI-06 | **No implicit authority from claims.** Agent-declared identity, role, timestamps, permissions, policy or evidence never establish trust. Independent bindings are mandatory. | Matching-looking declarations without independently established authority, misbound evidence, and conflicting claims cannot authorize. |
| GAI-07 | **Fresh, consistent evidence.** Required stale, missing or contradictory facts cannot support eligibility. Established revocation or rule violation still denies. | Age/window boundaries, version mismatch, unknown and conflicting evidence; fresh consistent benign controls. |
| GAI-08 | **Auditable, explainable decisions.** Outcomes have controlled reasons and trusted, minimal evidence references; evaluated facts and execution status are distinct. Protected details stay protected. | Stable reason precedence, redacted audit projections, invalid-metadata cases and independent execution/audit result checks. |
| GAI-09 | **Preserve legitimate agent autonomy.** Policy bounds legal effects rather than selecting strategy. Explicit legitimate asymmetric roles and difficulty rules remain eligible when all constraints hold. | Several distinct allowed choices under identical constraints, role-specific benign controls and paired gameplay-diversity tests. |
| GAI-10 | **Agent and authority isolation.** Scope includes game/session/world/epoch and independently bound agent/role; evidence and eligibility cannot migrate between scopes. | Cross-agent, role, session, world and epoch mismatches; valid independent scope controls. |
| GAI-11 | **Persistent player-state integrity.** Evaluation never writes inventories, progression, virtual currency, ownership or other durable state. Commit requires current independent engine authority, valid ownership/resource rules and any explicitly enabled continuity guard. | Authorized and unauthorized synthetic transfers, stale allocations and no-write traces; independent persistence-boundary verification. |
| GAI-12 | **Existing AILEE compatibility.** No root export/registry changes, mandatory dependencies, modification of existing domains, or implicit domain composition. | Marker/import isolation, unchanged package metadata/API snapshots, existing regression and packaging suites. |
| GAI-13 | **Time-of-check/time-of-use integrity.** Exact action and evidence bindings remain current at disclosure or commit, with authority-owned replay protection. A prior `ALLOW` cannot authorize a changed or already committed effect. | Synthetic intervening version, permission, policy and action changes; duplicate identity/commit cases and authoritative consume-boundary checks. |
| GAI-14 | **Engine independence.** The domain is opt-in and has no mandatory engine, provider, network or operating-system integration. Engines adapt through separately specified authority boundaries. | Dependency and import review; future standard-library-only offline harness and separate adapter qualification. |

None of these constraints permits a policy to convert absent authority,
malformed evidence, or a non-`ALLOW` finding into execution permission. A
developer can define legitimate differences in permitted actions and views;
that configuration does not waive identity, scope, freshness, integrity or
engine validation. Performance optimizations must preserve the invariants.

See [contracts](CONTRACTS.md), [threat coverage](THREAT_MODEL.md), and the
[measurement plan](BENCHMARKS.md). A finite passing test corpus can support
specific conformance claims, not proof of universal security or fairness.
