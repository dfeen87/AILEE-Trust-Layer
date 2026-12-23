# Phase 5E: observed implementation-to-model transition conformance

The [abstract model](./PHASE5E_ABSTRACT_VERIFICATION.md) is not a translation
of the Python implementation. This additional finite conformance check maps
eight public governor status fields to its state variables, fixes the Boolean
and integer inputs from a disposable ordinary-control fixture, and asks Z3
whether the observed successor and output decisions are implied by the model.

For each step, the solver first checks that the fixed pre-state and modeled
inputs are satisfiable. Then it checks the negation of the equality between
the model's successor/outcomes and the observed implementation successor and
outcomes. A `sat, unsat` pair means the comparison is not vacuous and agrees
for that concrete observation. The initial observation also satisfies `Init`.

**All eleven exact transition comparisons passed.** They cover two nominal
authorizations, three trusted reopen events (healthy, contained, post-rotation),
an ordinary missing-intent denial, operator hold, a candidate while held,
ordinary quorum recovery, authorized policy rotation, and one simulated witness
service outage. The witness outage's in-memory containment and accounting
transition agrees with the abstract model. Reopening after the outage also
produced both containment and integrity-loss flags, but exact counter mapping
at that point remains unresolved: the durable and in-memory views may differ,
and lost ledger state is not valid recovered ledger evidence.

The [observed trace](../benchmarks/phase5e_observed_transition_results.json)
contains the fixed inputs, mapped states and solver outcomes, without any
private credentials. Run:

```sh
python -m scripts.phase5e_implementation_trace --output benchmarks/phase5e_observed_transition_results.json
```

This connects actual public-API observations to the previously proved model.
It is **not** a general refinement or equivalence proof of the implementation.
In particular, cryptographic verification, durable-store atomicity, partial
commit/restart semantics, concurrency and platform behavior are not exhaustively
formalized by this trace. Do not infer universal implementation safety.
