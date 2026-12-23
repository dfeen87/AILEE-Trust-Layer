# Phase 5C — Persistent independent containment (experimental)

Phase 5C extends the Phase 5A/5B offline wallet simulator. The governed
authorization predicate remains `E = C ∧ I ∧ P ∧ F ∧ ¬K` (valid cryptographic
credential, authenticated intent, permission, freshness/continuity, and no
containment). An affirmative decision additionally requires successful durable
local state and witness commits. Geometry and temporal telemetry are advisory.

## Interface and intended controls

- `create_phase5c_governor()` initializes a new test-wallet state and
  `open_phase5c_governor()` reopens it. The Phase 5C factories require a
  continuity witness; `FileContinuityWitness` must reside outside the primary
  state directory and have a distinct integrity key. The file adapter is a
  local stand-in for an independently controlled witness, not a separately
  attested service. The witness authenticates the sequence, state digest,
  containment and policy epochs, recovery high-water marks and migration lock.
- `IndependentExecutionGovernor.evaluate()` checks intent authorization against
  the current policy epoch, verifies permissions and freshness, and records a
  consumed intent and ledger mutation only on an authorized, committed result.
  No legacy simulator execution entry point is supported for Phase 5C.
- `recover_with_quorum()` uses a distinct public-key recovery registry. Recovery
  is scoped to the wallet, current containment reason, epoch, sequence, recovery
  nonce and validity interval. A valid recovery quorum clears an ordinary
  containment latch only after persistence. When trusted state or witness
  continuity is lost, the simulator remains contained; signed acknowledgment
  alone does not reconstruct a lost ledger, revocation registry or policy.
- `transition_policy()` requires recovery-domain quorum authorization, checks
  policy epoch progression and quorum floors, and persists credential rotation,
  revocations, and the resulting policy snapshot. A policy transition cannot
  itself release containment. Active intent and recovery approver IDs and keys
  must be disjoint; observed wallet keys are conservatively recorded.
- Same-directory operations are serialized by reentrant process-local locks
  and OS file locks on supported POSIX systems. A stale active handle can be
  rejected rather than transparently refreshed; reopen it against the current
  authenticated state. On non-POSIX platforms the in-process lock alone is not a
  cross-process serialization guarantee.

## Verification and scope boundaries

The focused public-interface conformance suite is
[`tests/test_wallet_persistent_containment_phase5c.py`](../tests/test_wallet_persistent_containment_phase5c.py).
It uses synthetic HMAC transaction fixtures and generated test Ed25519
approvers, temporary directories, and an offline file witness. Checks cover
nominal commit and reopen, missing intent, operator-requested containment and
authorized recovery, policy rotation, witness configuration and availability,
legacy API guards, and sequential use of stale handles. Run:

```sh
python -m pytest -q tests/test_wallet_persistent_containment_phase5c.py
```

These checks concern specific API decisions and simulated persistence faults.
They are not an empirical security advantage, a formal proof, a real power-cut
durability measurement, independent security review, or integration with a
Bitcoin node. The simulator does not control network consensus or external
transaction submission. Its in-process verifier objects, local file witness,
fixture keys and caller-provided environment observations are not hardware
isolation, service attestation, or evidence of production funds protection.
No real keys, funds, or network operations are used by the new conformance suite.

The accompanying abstract reference state machine is a model scaffold only;
it does not yet establish equivalence with the implementation. Comparative
evaluation (5D), formal model checking (5E), and independent review, isolated
regtest and hardware validation (Phase 6) remain separate gates.

## v10.5.0 Updates (Post-Quantum CFR & Remediation)

Version **v10.5.0** retains Phase 5C's historical offline controls above while
adding `QuorumContinuityWitness` (`M-of-N` witness quorum tolerance), PQ
(`ML-DSA` / `SLH-DSA`) quorum options, enrolled key pinning, hybrid/input/clock
binding, and non-bricking two-phase `remediate_integrity_with_quorum(...)`
(which heals $T = 1$ storage faults while keeping `K = 1` latched until an
explicit Phase 2 `recover_with_quorum(...)`). See
[V10_5_0_CFR_REMEDIATION.md](./V10_5_0_CFR_REMEDIATION.md) for current scope
and unchanged host/L1 boundaries.
