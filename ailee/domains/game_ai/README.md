# AILEE Game AI Governance — experimental domain

**Phases 1–3: architectural specifications, immutable contracts, and offline deterministic evaluation.**

**Design down. Prove up. Govern intelligence. Preserve play.**

Game AI Governance is a proposed, optional domain for evaluating consequential
actions by autonomous agents in developer-authorized video games and synthetic
game simulations. It governs the boundaries of an agent's decisions, not how
the agent thinks. Behavior trees, state machines, utility systems, learned
policies, and narrative systems remain independent of AILEE.

Phase 1 introduced the specifications and package marker. Phases 2 and 3
add immutable domain-local contracts, manifest-verified synthetic fixtures,
a deterministic evaluator, and an in-process consume-binding helper.
`ALLOW` is scoped eligibility only, never execution authorization.
There is no live game-engine adapter, external authentication provider,
persistent transaction engine, or production enforcement. The opt-in
domain is not registered as an operational AILEE domain. Existing root
exports, registry entries, and mandatory dependencies remain unchanged;
release metadata is aligned to v11.1.0.

## Phase 0 — historical architectural baseline

Audit recorded on 2026-11-28, before adding domain files.

| Baseline evidence | Verified observation |
| --- | --- |
| Repository and default branch | `dfeen87/AILEE-Trust-Layer`, `main` |
| Exact source baseline | [`c3bb40a5807760e8d094ed5b001f7fb2042daee7`](https://github.com/dfeen87/AILEE-Trust-Layer/commit/c3bb40a5807760e8d094ed5b001f7fb2042daee7) — docs: list four missing AILEE trust domains in README (2026-11-19) |
| Published release | [v10.3.0 — V10.3 OpenNAM](https://github.com/dfeen87/AILEE-Trust-Layer/releases/tag/v10.3.0), published 2026-11-19, neither draft nor prerelease; tag points to `c9f377f8e5b6cf2df6b99f89a722c6f1df54d1d5`, not the subsequent main HEAD |
| Source version | `10.3.0`; existing [cross-runtime metadata test](../../../tests/test_release_metadata.py) passed locally |
| Hosted CI at exact baseline | [CI run 525](https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/44624262131), push on `main`, completed successfully: 12/12 jobs (Python 3.9/3.10/3.11, quality, packaging, three native Local Computing jobs, v9.3 governance, Rust, TypeScript and C++) |
| Local baseline | Python 3.12.14 / pytest 9.2.0 on Linux: `python -B -m pytest tests -q -rs --tb=short -p no:cacheprovider` — 1,257 passed, 1 platform-specific Windows/macOS skip, 144 warnings; 0 failures |
| Proposed branch | `feat/game-ai-governance-domain`, based on the verified main commit |

The baseline has 24 domain subpackages: `CRISPR`, `auditory`, `automotive`,
`cross_ecosystem`, `crypto_mining`, `cybersecurity`, `datacenter`, `governance`,
`grids`, `health_safety`, `imaging`, `industrial`, `licensing`,
`light_transition`, `memory`, `neuro_assistive`, `ocean`, `opennam`,
`release_events`, `robotics`, `telecommunications`, `topology`,
`video_temporal_provenance`, and `watermark_provenance`, plus the separate
`dual_domain.py` composition module. Package inventory is not the same thing
as operational availability. In the local baseline, `ailee.__all__` contained
289 names and `get_available_domains()` had 19 named flags (18 true; `grids`
was already false in this environment). The opt-in Health Safety and OpenNAM
packages are not eagerly imported or advertised by that registry.

A tracked-path and source-text search for game AI, game engines, gaming,
gameplay, NPCs, and World Shard Continuity found no dedicated game-AI package
or existing game-engine integration. This is an inventory finding, not a
claim about every possible use of general-purpose AILEE middleware.

### Reusable patterns and isolation decisions

| Reviewed architectural boundary | Game AI foundation decision |
| --- | --- |
| [Core architecture](../../../docs/ARCHITECTURE.md) and [audit schema](../../../docs/AUDIT_SCHEMA.md) | Preserve deterministic decision semantics with explicit inputs and reasoned evidence. Numeric confidence, GRACE, consensus and fallback values are not game-action permissions. |
| [Licensing, industrial and composition](../../../docs/DOMAIN_GOVERNANCE.md) | Keep typed evidence, independent authority, temporal checks and separate decision dimensions; do not import or modify their implementations. |
| [Local Computing](../../../docs/local_computing/README.md) | Follow the separation of policy, underlying authority, enforcement, completion and audit. Here the authoritative game engine, not AILEE, owns execution. Do not use native host-action APIs. |
| [Health Safety](../health_safety/README.md) and [OpenNAM](../opennam/README.md) | Follow the isolated, opt-in research-domain convention; keep Game AI contracts domain-local rather than reusing another domain's outcomes or trust state. |
| [Root exports](../../__init__.py), [domain namespace](../__init__.py), and [package discovery](../../../setup.py) | `find_packages` discovers the inert marker. Do not register an unavailable governor, add root-level outcome names, or change packaging; the Markdown specifications are repository documentation, not a promise about wheel contents. |

### Recorded baseline conflicts and limitations

- The root [README](../../../README.md) still describes v10.3.0 and v10.2.0
  as unreleased candidates. This is stale relative to the published release
  and tags. The documentation discrepancy is recorded here, not corrected
  as part of Game AI.
- The core pipeline's bounded numeric results and another domain's apparently
  permissive outcome cannot be mapped to an action authorization. Game AI
  will have its own categorical decision vocabulary and no shared mutable
  history, fallback, policy registry, or automatic domain composition.
- The existing availability registry deliberately remains unchanged, including
  the local baseline's unavailable flag. The new package is a research
  namespace, not proof of engine compatibility or operational readiness.

## Responsibility boundary

```mermaid
flowchart TD
    A[Game AI proposes] --> G[AILEE offline evaluator]
    T[Trusted engine evidence] --> G
    G -->|ALLOW| E[Engine revalidates and decides]
    G -->|REVIEW or DENY| N[No execution authorization]
    E -->|Invalid or stale| N
    E -->|Valid, guard required| P[Optional continuity guard]
    E -->|Valid, no guard required| C[Engine-controlled effect]
    P -->|Guard accepts| C
    P -->|Guard withholds or unavailable| N
```

The engine must mediate restricted observations **before** disclosure to the
agent. An `ALLOW` finding describes eligibility against the supplied trusted
snapshot; it is not an instruction, authentication credential, or guarantee of
execution. The engine independently checks current permissions, rules, and
state before any disclosure or mutation. `REVIEW` and `DENY` never authorize
execution. An enabled continuity guard must also agree before a protected
persistent effect. See [the contracts](CONTRACTS.md) for the proposed boundary.

## Potential game environments

All examples are prospective and confined to fictional game environments.
No adapter, game-specific rule set, competitive advantage tool, or real-world
control capability is implemented.

| Environment | Example governance responsibility |
| --- | --- |
| Tactical multiplayer bots | Observe only permitted match information; respect team roles, objective interaction rules, and session boundaries. |
| Cooperative AI teammates | Respect teammate permissions, shared virtual resources, and permitted assistance. |
| Open-world NPCs | Validate quest eligibility, inventory interactions, and world-specific permissions. |
| Racing opponents | Respect declared track, vehicle, and race rules; permit expressly configured difficulty asymmetries. |
| Collectible-card opponents | Respect hidden versus visible cards, turn order, legal card effects, and ownership. |
| Narrative intelligence | Constrain consequential dialogue or quest-state proposals to authorized characters and continuity flags without choosing the story. |
| Life and action simulations | Respect virtual character roles, household or world resources, ownership, and durable state transitions. |

Fairness means compliance with the versioned, developer-declared rules of a
game mode. A boss, commentator, accessibility assistant, scripted NPC, or
difficulty-adjusted opponent may legitimately have different capabilities.
The relevant authority must establish those differences explicitly; an agent
cannot grant itself an exception. Governance should preserve meaningful choice
among legal actions, not standardize strategy or make opponents identical.

## Optional World Shard Continuity boundary

[World Shard Continuity](https://github.com/dfeen87/World-Shard-Continuity)
is a separate project. A future integration could let AILEE evaluate a
proposed action, let the game engine independently validate the actual effect,
and let World Shard Continuity independently protect an authorized persistent
state transition. The engine retains execution and commit authority. AILEE
neither writes shard state nor assumes that a continuity check grants the
agent permission. Any such composition must bind the same state version and
transition and reject ambiguous or stale authorization; the exact transaction
boundary would require independent design and verification. No dependency or
integration between the repositories is introduced here.

## Specification index

- [CONTRACTS.md](CONTRACTS.md) — proposed interface, evidence and decision semantics.
- [INVARIANTS.md](INVARIANTS.md) — 14 required invariants and future acceptance evidence.
- [THREAT_MODEL.md](THREAT_MODEL.md) — trust assumptions, defensive cases and residual risks.
- [BENCHMARKS.md](BENCHMARKS.md) — pre-measurement evaluation and performance plan.
- [ROADMAP.md](ROADMAP.md) — explicit phase gates and unresolved research questions.

Phase 2/3 offline fixture and microbenchmark evidence is reported in [BENCHMARKS.md](BENCHMARKS.md). No live engine, player-study, or production performance claim follows from that evidence.
