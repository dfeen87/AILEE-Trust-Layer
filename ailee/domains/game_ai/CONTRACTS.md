# Game AI Governance — proposed contracts

**Status:** Phase 1 specification, not a Python API. The names below are
design vocabulary only. None of the records, outcomes or evaluator exists in
this phase. No specification example authorizes an action.

## 1. Intended evaluation boundary

Future interface: `evaluate(proposal: ProposedAction, *, context: EvaluationContext) -> GameAIDecision`.

The evaluator takes an untrusted proposal and a separately assembled,
immutable context. It performs a read-only, deterministic check of eligibility
against a versioned game policy. It does not select a strategy, run the agent,
retrieve hidden observations, call the engine, reserve resources, execute a
command, or modify gameplay, replay, or persistent state. It has no implicit
clock, policy, trusted identity, or permissive fallback.

Authority is established by the developer-controlled integration, not by a
model, proposal, record constructor, matching identifier, or digest. An
offline future reference evaluator can exercise this boundary with synthetic
trusted harness facts; it will not authenticate arbitrary game clients.

## 2. Evidence and ownership of the records

The following logical contracts distinguish declarations from independently
established facts. Concrete serialization, size bounds and type definitions
must be frozen and tested before an evaluator is implemented.

| Contract | Required information and origin |
| --- | --- |
| `ProposedAction` | **Untrusted.** Schema version, correlation/proposal ID, claimed agent and scope references, expected world revision, action kind, exact bounded parameters and target/resource references. Claims are compared to trusted facts, never used to derive authority. A proposal cannot carry its own permission, role, policy, clock or outcome. |
| `AuthorityScope` | **Trusted.** Game, session/match, world/shard, authority epoch, agent ID and role. Identities and scopes are separately established by the engine or its authorized harness; names alone are not proof. |
| `AgentAuthority` | **Trusted.** Scope, role, capability grants and restrictions, status (active, revoked, etc.), permission revision, and validity window. Explicit grants must cover the exact action and targets. |
| `ObservationScope` | **Trusted.** Allowed observation classes and object references, scope, observation policy revision, and versioned evidence about the authorized view relevant to the proposal. Acceptance of an agent-provided observation is not verification of its visibility. |
| `WorldSnapshot` | **Trusted.** Scope/authority epoch, version of the authoritative world and the relevant projected facts, capture tick, evidence provenance/availability and authoritative current revision for comparison. Conflicting or unavailable facts are explicit, not default values. |
| `GamePolicy` | **Trusted.** Policy ID and immutable version/content reference, game mode, known action kinds and consequence classification, role-specific permissions, observation rules, game constraints, resource/ownership rules, freshness and decision validity bounds, and schema limits. The selected policy must apply to the trusted scope. |
| `ResourceEvidence` | **Trusted.** Object identities, availability, owner/authorized controller, relevant quantities, state version, transfer eligibility and persistence classification. A request for a resource is not evidence of entitlement. |
| `EvaluationContext` | **Trusted assembly.** Scope, authority, view, world snapshot, policy, resource evidence, explicit evaluation tick and clock/epoch identity, and any required current replay/commit facts. Required evidence can be marked unavailable or contradictory by the harness. Invalid trust assembly is a distinct fault, not an otherwise valid context. |
| `GameAIDecision` | **Future evaluator output.** Categorical outcome, controlled primary reason; validated context, policy and evidence references; explicit evaluation tick when available; and an exact eligibility binding only for `ALLOW`. Separate protected audit projection; no executable command or credential. |

The engine supplies the minimum authoritative evidence necessary for each
check. It filters ordinary observations by independently authorized scope
*before* the agent receives them. Restricted observation requests are
consequential proposals and, if eligible, still require a fresh engine check
before disclosure. Neither privileged world state nor internal reason details
may be returned to an unauthorized agent through this evaluator.
The full decision is for the authorized consumer; provide only an authorized
projection to the agent. If revealing outcome differences would disclose
protected facts, withhold those distinctions in the agent-facing response.

## 3. Consequence classification and declared rules

The selected policy classifies action kinds and their possible effects. Each
governed proposal has a known action kind and typed, bounded parameters; a
request spanning several effects must satisfy every applicable constraint.
Restricted reads, grants, objective/state transitions, ownership changes and
durable writes require the relevant checks. An unknown or unsupported kind or
undeclared consequential effect is ineligible, not an ungoverned default.

Pure animation, rendering, and ordinary local simulation updates may be
outside this boundary when the authority explicitly establishes that they
cannot produce protected effects or disclose restricted information. The
agent cannot self-classify a consequential action as exempt. The engine must
mediate all protected effects, including those initiated indirectly by an
otherwise ordinary update.

Policy may allow asymmetric roles, special abilities, or difficulty rules.
Such exceptions must be explicit, scoped, versioned, and consistent with
nonnegotiable invariants. An evaluator does not decide whether the strategy is
optimal, human-like, or entertaining; it checks compliance with the applicable
rules. An agent's score, confidence, persuasion, peer agreement, or claimed
urgency never substitutes for authorization.
Policy is default-deny: a known absence of an applicable grant is not a
recoverable evidence gap. An applicable restriction cannot be overridden by
a broad grant; conflicting or invalid policy configuration fails closed.

## 4. Determinism, validation and freshness

- Use immutable value snapshots and a versioned, closed schema. Reject wrong
  types, unsupported versions, unknown fields/kinds, duplicate identifiers
  where uniqueness is required, nonfinite/invalid or out-of-range numbers,
  and violations of explicit size/cardinality limits without coercing them
  into valid evidence. Every enabled action kind must have a defined parameter
  contract and required evidence. Treat narrative text or other content as
  bounded opaque references, not policy or authority instructions.
- Canonicalize unordered sets of evidence by stable identifiers, preserve
  meaningful sequence order, and specify exact numeric representation and
  comparison semantics before implementation. IDs and content references
  bind values but are not proof of provenance. Use no process-random ordering,
  uncontrolled current time, network requests, global policy or mutable hidden
  history in evaluation. The same canonical inputs, including versioned
  policy, trusted evaluation context and replay facts, must produce the same
  categorical outcome, reason and eligibility binding. Operational timing
  measurements are distinct from decision semantics.
- A world revision must be unambiguously scoped to its authority epoch and
  never reused within that scope. Required facts must bind to the relevant
  snapshot and current authoritative version. A caller's expected version is
  a declaration and is checked, not adopted as truth. Revision equality does
  not by itself prove freshness, and an old epoch cannot be treated as a
  current revision. A policy may define narrower authoritative consistency
  units and relevant object versions so unrelated world updates need not
  invalidate a proposal, but every fact needed by its effects must be bound.
- Use an independently supplied, scoped monotonic game tick (or an equivalent
  explicitly specified authority clock). A captured tick must not be later
  than the evaluation tick. The age must be within the policy's explicit
  maximum and each required evidence/permission validity window must hold
  (`valid_from <= evaluation_tick < valid_until` for windowed facts). The
  receiver must verify the clock scope and use unambiguous bounded integer
  comparisons. Missing or contradictory time/version evidence does not
  become fresh by substituting a local clock. Revoked or explicitly expired
  authorization is a violation, not just a stale observation. Policy and
  clock semantics must account explicitly for pause, restart or rollback;
  do not reuse an old authority epoch after a clock discontinuity.
- An unavailable fact in an otherwise valid, independently assembled context
  can be modeled explicitly for reevaluation; an invalid trust bootstrap,
  malformed context or invalid policy cannot authorize anything. Reject
  malformed values in a controlled manner without executing user-defined
  callbacks or logging arbitrary input. Unexpected evaluator failure is
  non-authorizing; no exception or timeout may imply `ALLOW`.

## 5. Categorical outcomes and precedence

The future evaluator must distinguish structural/established constraint
failures from recoverable evidence gaps. With valid bindings, it applies
deny-before-review-before-allow semantics: any independently established
violation dominates unresolved evidence, but a disputed fact is not treated
as established merely because one account asserts it. `ALLOW` requires
positive satisfaction of *all* required checks.

| Outcome | Required meaning | Effect at the integration boundary |
| --- | --- | --- |
| `DENY` | Malformed/unsupported proposal, invalid context/policy, known scope/authority/observation/rule/ownership violation, known replay, or controlled evaluator failure. | Withhold the proposed action. No eligible action binding or execution authorization. |
| `REVIEW` | No established denial, but necessary independently supplied evidence is missing, stale, unresolved or contradictory; or a comparable world revision has changed. | Withhold. Obtain current, independently established evidence and evaluate a new proposal/context. A review indication or manual acknowledgment is not permission to execute. |
| `ALLOW` | Every required constraint is positively satisfied against valid, current, consistent evidence. | Eligibility of this exact proposal against this exact context, for consideration by the authoritative engine. Not execution, authentication, or durable permission. |

The following proposed primary reason groups are ordered by outcome and,
within each group, in the order listed. Choose only a reason actually
established; short-circuited checks must not be described as passed. Reason
codes are controlled identifiers, not agent-authored strings.

| Outcome | Minimum proposed reason vocabulary (priority order) |
| --- | --- |
| `DENY` | `MALFORMED_INPUT`, `INVALID_CONTEXT`, `UNSUPPORTED_POLICY_OR_ACTION`, `SCOPE_MISMATCH`, `PERMISSION_DENIED`, `OBSERVATION_FORBIDDEN`, `ROLE_VIOLATION`, `RULE_VIOLATION`, `RESOURCE_OR_OWNERSHIP_VIOLATION`, `REPLAY_DETECTED`, `EVALUATION_FAILURE` |
| `REVIEW` | `CONTRADICTORY_EVIDENCE`, `STALE_EVIDENCE`, `EVIDENCE_UNAVAILABLE` |
| `ALLOW` | `CONSTRAINTS_SATISFIED` |

These categories refer only to the evaluator's decision; engine validation,
operation completion, continuity validation and audit delivery have their
own outcomes. A constructed lookalike does not establish evaluator provenance,
and a replayed result does not establish current eligibility. No other AILEE
domain's decision may be implicitly promoted into this vocabulary.

## 6. Eligibility binding and time-of-check/time-of-use

An `ALLOW` result must bind the canonical action and exact parameters (or a
content reference to that exact value), proposal ID, independently established
agent/scope/role, permission and observation policy revisions, game policy
version/content, required world/resource versions, authority epoch, evaluation
tick and a bounded validity window no wider than the checked evidence and
policy permit. It conveys no transferable capability.

The engine receives the result through its own trusted integration boundary
and checks provenance, binding, freshness and current authority again. It
must independently validate the actual effect under game rules and enforce
the relevant permissions. It must prevent the same committed action from
being applied more than once using engine-owned action identity and replay/
commit state. A proposal ID alone is not proof that an action is new.

For a governed mutation, the current versions and authority checks must be
coupled to the actual state transition (for example, through an authoritative
version-checked transaction). For a protected read, current authorization
must be coupled to the actual disclosure. If state, authority, policy, scope,
expiry, or the proposal changes between evaluation and use, withhold the
effect and reevaluate with a fresh snapshot. Where the engine cannot establish
the required atomicity or current authority, do not commit the governed
change or disclose the protected information. Re-evaluation alone cannot
remove a race if the consuming boundary is not enforced.

The evaluator itself is read-only. Replay reservation, idempotent execution,
rollback, distributed coordination and persistent transaction integrity belong
to the engine and explicitly selected continuity components. The engine must
not treat `REVIEW`, `DENY`, a missing result, or any previous `ALLOW` as a
fallback candidate to execute.

## 7. Audit and explainability

Record a minimal protected audit projection: outcome/controlled reason,
validated scoped correlation and proposal reference, policy and relevant
evidence versions, evaluated tick (or explicit absence), and eligibility
binding on `ALLOW`. Invalid context may have absent trustworthy metadata.
Record only performed checks and distinguish unknown evidence from passed
checks. Do not echo rejected payloads, credentials, private player data, or
hidden game state into logs or agent-facing explanations. Internal audit
access, redaction, retention, delivery, and correlation to subsequent engine
validation/completion are integrator responsibilities. Audit delivery is not
execution permission, and `ALLOW` must not be logged as a completed action.

See [required invariants](INVARIANTS.md) and the [defensive threat model](THREAT_MODEL.md).
