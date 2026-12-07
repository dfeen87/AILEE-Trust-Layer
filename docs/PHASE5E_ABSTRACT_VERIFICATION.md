# Phase 5E: abstract execution and containment safety

This local verification artifact is deliberately separate from the Phase 5C PR.
It specifies a transition system in SMT-LIB (`QF_LIA`) with unbounded
mathematical integers and Boolean observations. It does **not** translate the
Python implementation or its cryptography/storage into the solver.

## Model

Persistent state is `(K, T, S, P_epoch, K_epoch, tx_nonce, recovery_nonce, spent)`:
an ordinary containment latch, trusted-state loss flag, state sequence, policy
and containment epochs, transaction/recovery nonces, and cumulative spend.
The well-formed-state invariant requires nonnegative counters, positive sequence
and policy epoch, and `T ⇒ K`. The initial state has sequence and policy epoch
one, zero other counters, and neither flag active.

Five actions are represented: evaluate an ordinary authorization request
(authorize or deny), request an operator hold, restart, recover, and update
policy. The authorization predicate requires cryptographic, intent, permission,
freshness, amount and nonce readiness, absence of both flags, and successful
primary and witness commits. Denial may commit an audit increment but cannot
spend or advance the transaction nonce. Recovery can clear ordinary containment
only with independently verified, fresh, bound quorum authorization, a clean
environment observation, a new recovery nonce, and successful commits. Trusted
state loss cannot be repaired by this ordinary recovery action. Restart with
trusted state preserves the modeled state; otherwise the model contains.

Policy updates require the recovery-domain authorization and valid policy
rules; these are predicates, not verified signatures or actual policy parsing.
Policy transitions do not clear containment. The advisory signal is absent
from the authorization formula by construction.

## Reproduce

```sh
python -m scripts.phase5e_check_model --output benchmarks/phase5e_abstract_model_results.json
```

The model is [`verification/phase5e_containment.smt2`](../verification/phase5e_containment.smt2).
The runner requires the installed Z3 executable, checks each named expected
solver result, rejects unknown or missing results, and archives
[the exact outcomes](../benchmarks/phase5e_abstract_model_results.json).

## Results and proof boundary

Z3 4.16.0 returned **UNSAT for all 15 negated safety obligations** and **SAT for
all three non-vacuity checks** (initial execution, reachable operator hold,
ordinary recovery from that held state). The obligations cover initiation and
inductive preservation of the state invariant, authorization prerequisites,
denial non-mutation, latch persistence and release, commit failure, restart,
monotone counters, authorized policy progression, and structural advisory
noninterference. Since the invariant is inductive and the transition safety
properties hold for every well-formed pre-state, these results apply to
arbitrary-length traces of this mathematical relation.

This proof is conditional on the model's atomic commit and predicate semantics.
It does not prove implementation refinement/equivalence, correctness of
cryptographic primitives, quorum verification, filesystem atomicity, thread or
process serialization, clocks, actual restart restoration, or hardware trust
boundaries. The abstract loss flag conservatively retains modeled high-water
marks; it does not establish their reconstruction from missing persistent data.
Phase 5C's eight public-interface checks are separate implementation evidence.
The follow-up [observed implementation trace](./PHASE5E_IMPLEMENTATION_TRACE.md)
adds eleven exact concrete transition comparisons without claiming general
refinement. Broader correspondence and independent review remain separate gates.
