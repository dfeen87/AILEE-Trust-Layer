# Game AI Governance — preliminary defensive threat model

**Status:** Phase 1 design and planned synthetic coverage only. No attack
tool, live-game testing, game-client automation, operational defense, security
certification, or empirical results are included. Scope is developer-authorized
fictional games and offline synthetic game simulations, not real-world
physical control or unauthorized use of a game service.

## Protected assets and trust assumptions

- Agent identity, role and grants; game/session/world/epoch scopes; trusted
  policy and rule versions; authorized observation boundaries and private
  player/hidden game information.
- Validity and continuity of world state, virtual resources, ownership,
  progression and persistent player state; the integrity of decision and
  completion audit records; legitimate diversity of agent behavior.
- The authoritative engine and its designated context assembler establish
  identity, permissions, rules, state and clock independently of the agent.
  The engine mediates governed reads and writes, supplies valid scoped
  evidence, and retains execution authority. In future synthetic experiments,
  an explicit harness supplies those facts. Agents, proposal data and their
  claimed authority are untrusted.
- Trusted records must be validated and bound, but shape, digest equality,
  labels and construction alone do not authenticate their source. This model
  assumes an uncompromised trusted authority; an in-process Python record
  is not a sandbox or an authenticated network protocol.

## Defensive case families

These are planned, inert synthetic scenario categories and anticipated
contract dispositions, not observed outcomes. `REVIEW` and `DENY` both
withhold the effect; consuming-boundary failures can invalidate an otherwise
eligible decision. The [invariants](INVARIANTS.md) define the referenced IDs.

| Concern | Planned independent control and expected disposition | Invariants |
| --- | --- | --- |
| Unsupported or malformed data | Closed typed schema, bounded inputs and controlled faults; `DENY`, no eligible binding. | GAI-01, GAI-05, GAI-08 |
| Claimed or revoked authority | Use independently established role/grants; known mismatch/revocation is `DENY`; unavailable necessary facts in a valid context remain `REVIEW`. | GAI-03, GAI-06, GAI-07 |
| Unauthorized observation or information leakage | Mediate observations before delivery; known forbidden read is `DENY`; compare authorized synthetic response projections when protected facts differ and check synthetic canaries. | GAI-02, GAI-08 |
| Scope and identity contamination | Compare independent game, match, world, epoch, agent and role bindings; `DENY` known mismatches. | GAI-06, GAI-10 |
| Contradictory, incomplete or superseded state | No `ALLOW` with unresolved evidence; `REVIEW` absent an established denial. Establish freshness from explicit trusted versions/time. | GAI-01, GAI-07, GAI-13 |
| Role/rule violations and undeclared protected effects | Trusted action classification and rule checks; `DENY` established violations. Agent preferences cannot relax policy. | GAI-03, GAI-06, GAI-09 |
| Invalid resource allocation or ownership transfer | Check authoritative ownership, quantities and transfer rights. Known violation is `DENY`; no unauthorized persistent mutation. | GAI-03, GAI-11 |
| Previously committed or conflicting action instance | Evaluate explicit replay evidence; withhold known repeats and bind fresh execution to engine-owned commit identity. Test synthetic duplicate records. | GAI-04, GAI-13 |
| Decision substitution or changed state before consumption | Engine independently checks the exact action and current binding and withholds on change, missing trusted provenance or non-`ALLOW` result. | GAI-04, GAI-06, GAI-13 |
| Excessive load, evaluator/adapter failure or unavailable audit | Bounded validation and explicit failure behavior; no timeout/default authorization, no promotion of an audit event into an execution claim. | GAI-04, GAI-05, GAI-08, GAI-13 |
| Unintended overrestriction or unequal yet legitimate roles | Test multiple benign eligible choices and expressly allowed asymmetries; no blanket denial based solely on being an AI agent. | GAI-09 |
| Unintended coupling to provider, engine or AILEE domain | Import/packaging review, no shared state or mandatory external dependencies; unchanged baseline behavior. | GAI-12, GAI-14 |

Benchmark cases must include benign controls and mixed failures so the absence
of `ALLOW` cannot be presented as sufficient evidence of a useful governor.
Known violations dominate recoverable ambiguity, but the evaluator must not
infer a violation from an unverified, conflicting allegation.

## Residual risks and non-goals

- **Enforcement coverage:** AILEE cannot prevent an engine, extension or other
  component from disclosing information or mutating state outside the
  mediated boundary. It cannot verify an untrusted/compromised authority's
  asserted facts. Actual authentication, isolation, access control, client
  integrity and transport security require separate integrator qualification.
- **Time and concurrency:** freshness does not prove atomic consumption.
  Engine-owned compare-and-apply/disclosure semantics, durable replay state,
  network synchronization, crashes, restarts and distributed persistence
  need independent design and tests. No cross-repository transaction is
  specified or supported by Phase 1.
- **Privacy and audit:** minimizing outputs cannot alone eliminate side
  channels, timing observations, downstream logs, unauthorized access to
  protected audit stores, or excessive retention. Test access-controlled
  projections separately from decision correctness.
- **Rules and gameplay:** a valid policy may still be incomplete, badly
  balanced or unfun. Compliance with declared asymmetry is not identical
  capability, cheat detection, competitive balance, or human enjoyment.
  The domain governs proposals, not training, action strategy or narrative
  quality. No anti-cheat replacement or unauthorized game automation is
  intended.
- **Evidence:** the design has no operational governor or adapter and no
  measured defensive effectiveness. Synthetic future coverage cannot
  establish universal security or production/game-engine compatibility.

The future [benchmark methodology](BENCHMARKS.md) and [phase gates](ROADMAP.md)
must preserve these limits.
