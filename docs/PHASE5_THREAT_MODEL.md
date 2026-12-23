# Phase 5 Threat Model & Experimental Architecture — Independent Wallet Execution Governance

- **Branch:** `research/phase5-independent-wallet-governance`
- **Baseline:** Preserves `v10.4.1` (`a20e031` / `v10.4.1` tag) as the frozen Phase 1–4 research baseline; existing Phase 1–4 manuscripts, benchmark archives, versions, and release tags remain untouched.
- **Scope:** Simulated regtest/testnet experimental governance only. **No mainnet addresses (`1...`, `3...`, `bc1...`), real funds, or production signing authority.**

---

## 1. Research Question & Transition from Phases 1–4 to Phase 5

Phases 1–4B/4C investigated whether Krüger–Feeney cut-and-project geometry (`4D Z[sqrt(2)]`, `5D` canonical hypercube zonotope, and causal rolling-window cross-projection coupling) improves anomaly detection relative to statistical baselines. Those experiments established clear negative results for geometric superiority (`E_parallel` null-space evasion, loss to calibrated covariance / uncoupled ablations) and established durable fail-closed containment persistence (`PersistentWalletSimulator`).

Phase 5 shifts focus from **statistical anomaly detection** to **security architecture**:

> **Core Research Question:** *Can independently governed wallet authorization prevent unauthorized local execution even when valid signing credentials have been compromised?*

### Fundamental Architectural Shift in Phase 5
1. **Execution Governance Separated from Telemetry:** Geometric and statistical detectors (`GeometricWalletObserver`, `TemporalShadowMonitor`, `ClippedTemporalShadowMonitor`) are explicitly **non-authorizing advisory telemetry**. They can log risk scores and observations, **never** satisfy or veto execution invariants (`allow_geometric_veto = False`).
2. **Independent Execution Invariant:** Local simulated execution is permitted **if and only if** all five mandatory conditions hold simultaneously:

$$E(x, t) = C(x, t) \land I(x, t) \land P(x, t) \land F(x, t) \land \neg K(x, t)$$

| Symbol | Requirement | Enforcing Component | What Compromised Signing Keys Alone Cannot Satisfy |
| :---: | --- | --- | --- |
| $C(x,t)$ | Cryptographic verification | Layer 1 verifier (`validate_cryptographic_layer`) | Satisfiable by a compromised signing key — **explicitly insufficient on its own** |
| $I(x,t)$ | Independently authenticated intent | `IntentAuthority` + `AuthenticatedIntent` binding | Requires an isolated approval credential & exact recipient/amount/fee/change/quorum match |
| $P(x,t)$ | Verified operational permissions | Policy & ledger evaluator (`WalletPolicyConfig`, `WalletLedgerState`, migration lock) | Enforces spend caps, velocity, fee/rate ceilings, anti-downgrade, reuse & script hygiene, clean enclave |
| $F(x,t)$ | Freshness and state continuity | Monotonic ledger + intent expiry + `WalletStateStore` continuity | Prevents tx/intent replay, expired approvals, nonce rollback, and missing/tampered state |
| $K(x,t)$ | Independent containment | `IndependentContainmentGuard` + durable WAL/anchor/state store | Latches fail-closed (`K = 1 => E = 0`) on security faults, forged intent auth, or $\ge 3$ rejections |
| $E(x,t)$ | Execution permission | `IndependentExecutionGovernor` -> `PersistentWalletSimulator` | Simulated execution authorized iff $C \land I \land P \land F \land \neg K = 1$ |

**Core Invariant:** *A valid signature alone ($C(x, t) = 1$) cannot satisfy $E(x, t)$.*

---

## 2. Architecture Diagram & Trust Separation

```text
  Cryptographically Valid Transaction x            Independent Intent Approval
  (secp256k1 / PQ hybrid signed; potentially       Authenticated by isolated IntentAuthority
   legitimate OR from compromised signing keys)     (secret strictly disjoint from signing & K keys)
                      │                                              │
                      ▼                                              ▼
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │                 Independent Execution Governor (Phase 5A+)                       │
  │                                                                                  │
  │  [C] Cryptographic Verification       ──> Regtest/testnet, conservation, V_C/V_PQ│
  │  [I] Independently Authenticated Intent > MAC/auth, wallet/context, quorum, match│
  │  [P] Verified Operational Permissions ──> Spend, velocity, fee, version, reuse   │
  │  [F] Freshness & State Continuity     ──> Replay, nonce, expiry, store continuity│
  │  [K] Independent Containment Guard    ──> K(x,t)=1 => E(x,t)=0 unconditionally   │
  │                                                                                  │
  │  * Geometric & Statistical Telemetry (5D zonotope, 8D sqrt2, Phase 4B/4C shadow) │
  │    remains STRICTLY ADVISORY (cannot grant or block execution permission E).     │
  └──────────────────────────┬───────────────────────────────────┬───────────────────┘
                             │ E = C & I & P & F & ~K = 1        │ Any failure / K = 1
                             ▼                                   ▼
                 Authorize Simulation                Deny & Persist Containment State
          (Atomic WAL+State+Anchor Commit)          (Ledger Unchanged; Reject/Latch K)
```

---

## 3. Central Boundary Limitation: Governed Wallet Path vs. Bitcoin Consensus

> **Explicit Scope Limitation (Central to Experimental Design):**
> Independently governed wallet authorization protects the **governed wallet execution path** (the host/wallet pipeline, policy ledger, PSBT/signing-orchestration boundary, and persisted local execution state).
>
> **If compromised private keys can be extracted and used outside the governed wallet environment, local wallet governance ($I, P, F, K$) CANNOT prevent an adversary from independently constructing and broadcasting a consensus-valid Bitcoin transaction directly to Bitcoin peers/miners.**

### Security Properties Within vs. Outside the Governed Boundary

| Threat Scenario | Adversary Capability | Outcome on Governed Wallet Path | Outcome on Direct External Bitcoin Broadcast | Mitigation Required Beyond Local Software |
| --- | --- | --- | --- | --- |
| Compromised signing key used against local wallet API (`tx` signed, no/mismatched/forged intent) | Valid ECDSA / hybrid PQ signature ($C = 1$) | **Blocked (`E = 0`)** via $I$, $P$, $F$, or $K$; forged intent auth latches $K = 1$ | N/A if key never leaves governed boundary; **Accepted by consensus** if raw key is extracted outside | Hardware isolation / HSM / MPC threshold signing so key cannot leave governed custody |
| Compromised key paired with host memory tampering (`IntentRecord` spoofed locally without `IntentAuthority` key) | Valid signing key + spoofed unsigned intent struct | **Blocked (`E = 0`)**; MAC/signature verification in $I$ fails (`INVALID_INTENT_AUTH`), latches $K = 1$ | **Accepted by consensus** if single-sig UTXO key was exfiltrated | Isolated external intent approver + multi-party / on-chain threshold script |
| Valid signing key attempts spend limit, velocity, address-reuse, or downgrade bypass | Valid signing key ($C = 1$) | **Blocked (`E = 0`)** via $P$ or $K$; persisted ledger untouched | **Accepted by consensus** if single-sig key exists outside wallet | On-chain covenants / timelocked vaults / multisignature scriptPubKeys |
| Compromised signing key + replayed `AuthenticatedIntent` or stale nonce (within session or after restart) | Valid key + captured prior `AuthenticatedIntent` | **Blocked (`E = 0`)** via $F$ (`INTENT_REPLAYED` / `TX_REPLAY_OR_STALE`) | Single-sig key can sign fresh non-wallet tx independently | On-chain UTXO consumption handles double-spend at consensus; custody requires key isolation |
| External adversary holds raw `secp256k1` key (exfiltrated or derived on-chain via CRQC) | Builds tx externally and broadcasts to miners | Governed simulator unaffected; cannot force consensus censorship | **Cannot be stopped by local wallet governance** | On-chain consensus enforcement (e.g., multisig, BIP-360 P2MR / PQ opcodes, vault covenants) |

In Phase 5A, both outcomes are demonstrated explicitly side-by-side:
1. `IndependentExecutionGovernor.evaluate(...)` blocks the compromised-key transaction (`execution_authorized = False`, `C = True`, `E = False`).
2. `simulate_external_consensus_broadcast(...)` shows that the **exact same compromised-key transaction** passes standalone consensus signature/conservation checks (`broadcast_accepted_in_simulation = True`) whenever the raw key operates outside the governed path under single-sig UTXO rules.

---

## 4. Phase 5 Experimental Roadmap (Objectives 5A–5E)

- **5A — Independent Authorization (Implemented in this milestone):** Formalize $E = C \land I \land P \land F \land \neg K$ on top of `PersistentWalletSimulator`; isolate `IntentAuthority` credentials from signing and containment credentials; enforce advisory-only telemetry (`allow_geometric_veto = False`); prove compromised real `secp256k1` (and hybrid PQ) signing credentials cannot authorize simulated execution; contrast with simulated external broadcast. See [execution_governor.py](../ailee/domains/wallet_governance/execution_governor.py) and [test_wallet_execution_governor_phase5a.py](../tests/test_wallet_execution_governor_phase5a.py).
- **5B — Trust Separation (Implemented in this milestone):** Separate host verification (`QuorumIntentVerifier`, public-key-only) from off-host asymmetric approvers (`AsymmetricIntentApprover` over `Ed25519` / `secp256k1`); count distinct verified quorum signatures (`verified_quorum_count`) instead of trusting caller headers; reject Bitcoin-key reuse (`INTENT_SIGNER_NOT_INDEPENDENT`); isolate faulty advisory telemetry (`telemetry_fault_isolated`). See [trust_separation.py](../ailee/domains/wallet_governance/trust_separation.py), [PHASE5B_TRUST_SEPARATION_REPORT.md](./PHASE5B_TRUST_SEPARATION_REPORT.md), and benchmark archives ([phase5b_trust_separation_results.json](../benchmarks/phase5b_trust_separation_results.json), [phase5b_trust_separation_summary.csv](../benchmarks/phase5b_trust_separation_summary.csv)).
- **5C — Persistent Independent Containment:** Adds independent recovery authorization, an external continuity witness, persisted policy epochs and credential lifecycle state. See [Phase 5C design and scope](./PHASE5C_PERSISTENT_CONTAINMENT.md) for the offline control checks and limitations.
- **5D — Comparative Evaluation (pending):** Evaluate defensive control conformance, availability and evaluation cost under matched synthetic observations and explicitly stated architecture assumptions. Report negative as well as positive findings; an offline comparison cannot establish an advantage over deployed wallets or on-chain custody.
- **5E — Formal Verification (pending):** Specify and check the abstract authorization, containment, restart and recovery invariants. Model results must be distinguished from conformance tests of the Python implementation.
- **Phase 6 — External Validation (pending):** Independent defensive security review, isolated Bitcoin regtest functional integration, and hardware-backed validation are separate evidence gates; none is established by Phase 5C's offline simulator.

---

## 5. Key Separation & Anti-Cheat Design Rules

1. **Disjoint Credential Domains:** Signing keys verified by $C$ (`secp256k1`, `ML-DSA`, `SLH-DSA`, or test HMAC key), `IntentAuthority` authentication secrets verified by $I$, `IndependentContainmentGuard` release secrets verified by $K$, and `WalletStateStore` integrity keys must remain strictly distinct. `IndependentExecutionGovernor` rejects shared test/containment secrets at construction time.
2. **Non-Overriding Advisory Telemetry:** `GeometricWalletObserver` (`5D` zonotope + `8D sqrt2`) and temporal shadow monitors (`TemporalShadowMonitor`, `ClippedTemporalShadowMonitor`) may only emit `AdvisoryTelemetry(authorizing=False)`. Any policy configured with `allow_geometric_veto=True` is rejected by `IndependentExecutionGovernor`.
3. **Reuse Without Rebuilding:** State persistence, WAL/anchor/state cross-validation, replay ledgers (`seen_request_ids`, `last_nonce`), UTXO pubkey-exposure/reuse tracking, containment latches, and migration locks reuse `PersistentWalletSimulator`, `WalletStateStore`, `WalletGovernancePipeline`, and `IndependentContainmentGuard` directly.

---

## 6. v10.5.0 Hardening Addendum (CFR Remediation Scope)

In **v10.5.0**, additional mandatory software enforcement options (`create_cfr_hardened_policy(...)` and default-enabled CFR locks under `create_phase5_policy(require_pq_hybrid=True)`) address post-classical software vulnerabilities (`F1, F2, F5, F6, F7, F8` plus `QuorumContinuityWitness`): PQ `ML-DSA`/`SLH-DSA` intent and recovery quorums, enrolled PQ/classical key pinning, enforced `HybridBindingContext` digests, UTXO input commitments, explicit monotonic timestamps, and two-phase integrity remediation. Section 3's Bitcoin L1 consensus boundary (`F3`) and single-host OS/process TCB limitations (`F4`) remain unchanged; see [V10_5_0_CFR_REMEDIATION.md](./V10_5_0_CFR_REMEDIATION.md).
