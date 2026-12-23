# PSBT evaluation time (A-02)

The PSBT adapter's public authorization API does not accept an evaluation-time
override. Use `adapter.authorize(tx, auth, unsigned_psbt, signed_psbt)`.
The deployment host's OS wall clock supplies Unix epoch milliseconds immediately
before invoking the governor, after RPC and cross-runtime verification. Invalid
or unavailable clock readings deny authorization.

The adapter requires a policy with `require_explicit_eval_time=True` so that
the existing governor checks the signed intent validity window, transaction
age and persisted evaluation-time high-water mark. Caller-provided transaction
and intent timestamps remain signed claims, not the evaluation clock.

This is a host-trusted clock boundary, not a hardware-attested or independent
time service. OS/process compromise, administrator clock manipulation and clock
rollback above the last committed high-water mark are outside this guarantee.
Deployments must maintain a trustworthy synchronized clock. The lower-level
research governor retains its explicit time argument for trusted internal
callers and controlled testing; it must not be exposed as an untrusted API.

The focused A-02 tests use a test-only monkeypatch and the actual governor
freshness predicate with simulated surrounding dependencies. They do not
demonstrate live Bitcoin Core execution or full durable-state verification.
