# AILEE wallet governance — independent review package (not an audit)

This package is for a future qualified independent defensive reviewer. It is
prepared locally; no reviewer has been contacted, no external review has
occurred, and no protocol-compatible hardware-backed wallet result is claimed.

## Review target and provenance

- Repository: `dfeen87/AILEE-Trust-Layer`
- Phase 5C published review target: [PR #110](https://github.com/dfeen87/AILEE-Trust-Layer/pull/110)
- Exact head: `29acbb8cdc00a46f417cf069d34e33fe640d9659`
- Stacked base: open [PR #109](https://github.com/dfeen87/AILEE-Trust-Layer/pull/109),
  `46571cedcfa8362b9069668a299a63ff5bdf754c`
- PR contains one commit across seven files. Original Antigravity edits remain
  in their original worktree; the mixed scenario automation is not in this PR.
- This package, the Phase 5D/5E models and Phase 6 validation belong to the
  separate stacked validation branch `research/phase5d-5e-phase6-validation`.
  Their locally recorded results are not part of #110's CI or its
  implementation claim.

## Evidence index and decision gates

| Gate | Evidence | Status |
| --- | --- | --- |
| 5C simulator control conformance | [Phase 5C design](./PHASE5C_PERSISTENT_CONTAINMENT.md), 8 focused checks, 227 selected local tests total, Black/mypy/compile/diff checks | Local pass; published CI workflows also passed |
| 5D abstract matched controls | [Protocol](./PHASE5D_MATCHED_CONTROL_PROTOCOL.md), [results](./PHASE5D_MATCHED_CONTROL_RESULTS.md) | 12/12 parity with control-equivalent reference; no observed model advantage |
| 5D matched implementation controls | [Protocol](./PHASE5D_IMPLEMENTATION_PROTOCOL.md), [results](./PHASE5D_IMPLEMENTATION_RESULTS.md) | 210/210 expected decisions; 170/170 actual denials non-mutating; 70/70 Phase 5B+witness vs Phase 5C decision parity; independent external comparison still pending |
| 5E formal abstraction | [Model and proof scope](./PHASE5E_ABSTRACT_VERIFICATION.md), [concrete trace](./PHASE5E_IMPLEMENTATION_TRACE.md) | 15/15 negated obligations UNSAT; 3/3 non-vacuity checks SAT; 11/11 exact observed transitions match; universal refinement not established |
| 6 isolated regtest | [Metadata smoke](./PHASE6_REGTEST_METADATA_SMOKE.md), [PSBT conformance](./PHASE6_REGTEST_PSBT_CONFORMANCE.md) | Fresh test wallet, native PSBT signing/finalization, metadata binding and local node dry-run passed; no broadcast or change to node UTXO; production signer integration pending |
| 6 independent defensive review | This package | Pending qualified independent reviewer and review authorization |
| 6 hardware-backed validation | [Secure Enclave capability](./PHASE6_HARDWARE_CAPABILITY.md) | Fresh local P-256 API sign/verify passed; protocol algorithm mismatch (Ed25519/secp256k1) and attestation remain pending |

## Review questions and acceptance criteria

The reviewer should evaluate these intended controls and the stated boundaries,
with synthetic test fixtures and without production assets or external targets.

1. Authorization: does the documented governor entry point require independent
   intent, permission, freshness, no containment and confirmed commit? Is
   controlled denial non-mutating with respect to transaction accounting?
2. Recovery: are recovery authorizers independently configured, are ordinary
   releases bound to the persisted state and explicit consent, and is trusted
   state loss treated as unresolved remediation rather than reconstructed from
   fallback credentials?
3. Persistence: are state and witness records validated consistently at the
   supported boundary; are sequence, epochs, revocation state and nonce
   high-water marks preserved on supported paths; are interrupted or unavailable
   commits kept non-authorizing? Assess platform-specific locking and filesystem
   limitations separately from the simulator claims.
4. Lifecycle: are credential and policy changes authorized, auditable,
   monotone where required, and compatible with fixed quorum floors? Do policy
   changes preserve containment and verifier registry consistency?
5. Separation: distinguish logical registries and MAC-authenticated local files
   from truly independent processes, hardware custody, key isolation and
   authenticated environment attestation. Assess whether experimental defaults
   and the supported API are communicated precisely.
6. Evidence: reconcile the solver's abstract atomic-commit and predicate
   assumptions with implementation behavior before any refinement claim.
   Reproduce the stated conformance checks and treat the Phase 5D comparison as
   configuration parity, not as empirical wallet superiority.

A favorable review requires documented findings, reproduced defensive control
checks and explicit residual assumptions. No claim of production safety follows
from passing tests alone. Record what is unverified, differences in supported
platforms, and recommendations with severity and rationale; do not mark the
independent review completed until a qualified independent reviewer delivers
their assessment.

## Hardware gate prerequisites

Use dedicated test-only hardware/keys, a documented authorization and recovery
ceremony, verifiable firmware and device provenance, an approved attestation
method, a non-production execution boundary and an independent reviewer.
Establish which credentials and continuity state are actually hardware protected
and which remain host controlled. No existing personal hardware-backed keys or
credentials should be repurposed. Until the prerequisites and evidence exist,
hardware-backed validation remains pending.

## Remaining work (gated)

- Complete the review of #109, then reconcile ancestry/retarget #110 to main
  when appropriate; no merge is part of this package.
- Use the implementation-level comparisons and their negative results as
  groundwork for an independently implemented matched baseline, rather than
  asserting a measured advantage over established wallets.
- Extend concrete-to-model correspondence beyond eleven observed transitions;
  specifically resolve partial commit and untrusted-restart counter semantics.
- Progress beyond native disposable PSBT and node dry-run conformance only
  with a separately reviewed signing/custody adapter and commitment mapping.
- Select a protocol-compatible hardware signer or explicitly review an
  algorithm extension; no change to the signing protocol is included here.
- Arrange qualified independent review, with explicit approval before any
  external disclosure or new publication.
- Note: **v10.5.0** subsequently consolidated this stack onto `main` and implemented
  software remediation for findings `F1, F2, F4 (witness quorum/PQC bounds), F5, F6, F7, F8`;
  see [V10_5_0_CFR_REMEDIATION.md](./V10_5_0_CFR_REMEDIATION.md) alongside the
  frozen Phase 5D–6 archives above. Independent external review and hardware
  enclave/L1 enforcement remain pending.
