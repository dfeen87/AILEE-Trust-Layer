# Cryptographic Failure Resilience and Minimum Trust-Domain Cut Analysis for Post-Quantum Hybrid Bitcoin Wallet Governance

**Author:** Don Michael Feeney Jr.  
**Repository:** `https://github.com/dfeen87/AILEE-Trust-Layer` (DOI: `https://doi.org/10.5281/zenodo.23093176`)  
**Audited Baseline:** `v10.5.0` (`main` at `d549711087006d459f8375061052377e64ed2052`, PR #113 head `a43b32679ca11a687d1e64ebebb65d2411c1f124`)  
**Release Candidate / Strengthened Prototype:** `v10.6.0` on branch `feat/kappa2-multidomain-prototype` in isolated workspace `/Users/donfeeney/.gemini/antigravity/scratch/AILEE-Trust-Layer-kappa2-prototype` (archived artifacts in `benchmarks/` and CI gate in `.github/workflows/ci.yml`)  
**Manuscript Status:** Working draft prepared for submission review (*Journal of Cryptographic Engineering*); offline research prototype only — not a production custody system and not a Bitcoin Layer-1 consensus proposal.

---

## Abstract

Software-level policy guards in cryptocurrency wallet architectures frequently rely on logically distinct Python classes or cryptographic key registries executing inside a single operating-system host process. When evaluated under a structural trust-domain model—counting shared operating-system kernels, process memory, cryptographic C libraries, storage volumes, and unilateral lifecycle-recovery authorities as common-mode dependencies—such configurations collapse to a minimum compromise cut of $\kappa = 1$, regardless of algorithmic diversity or post-quantum signature adoption. We present a defensive security and cryptographic-engineering analysis of the AILEE Trust Layer wallet governance subsystem across its historical Phase 5D–6 validation baseline (PR #111, `f375276b`) and its cryptographic failure resilience (CFR) remediation release (PR #113 / `v10.5.0`, `d5497110`). While `v10.5.0` enforces conjunctive execution gating $E = C \land I \land P \land F \land \neg K$ with NIST FIPS 204 (`ML-DSA`) and FIPS 205 (`SLH-DSA`) approval quorums, allowlist key pinning, context-bound hybrid signatures, transaction input digests, monotonic clocks, threshold continuity witnesses, and two-phase integrity remediation (`9/9` safety `unsat`, `4/4` liveness `sat` in Z3 `4.16.0`), audit inspection shows it remains $\kappa = 1$ on a shared host and contains symmetric governance gaps around unilateral recovery-quorum key rotation and integrity-fault ledger watermark preservation. To evaluate concrete software-level mitigations offline, we implement and benchmark an isolated multi-domain prototype introducing: (1) cross-process `AF_UNIX` daemon isolation for `2-of-3` continuity witnesses and a Node.js `v24.3.0` Domain B verifier with independent SegWit/PSBT binary parsing; (2) mandatory cross-domain (`Recovery + Intent`) co-authorization for policy transitions and `T=1` integrity remediation with persistent nonce and velocity watermarks; (3) a hardware-ready `SignerAdapterProtocol` custody interface; (4) unanimous multi-runtime verification across Python, pure Rust (`ailee_commitment_check`), and Node.js/OpenSSL `3.6.3`; (5) a `QF_LIA` Z3 model (`5/5` single-domain safety `unsat`, `2/2` liveness and dual-compromise tightness `sat` at $\kappa = 2$) paired with finite concrete implementation traces; and (6) a network-disabled Bitcoin Core `v30.2.0` regtest `2-of-2` P2WSH script demonstration. We explicitly separate wallet-side post-quantum/operational controls from Layer-1 script rules and document remaining open external gates—hardware-rooted key attestation and independent third-party review—required before production $\kappa \ge 2$ claims can be supported.

**Keywords:** Cryptographic Engineering; Wallet Governance; Post-Quantum Hybrid Signatures; Fault-Domain Modeling; Cross-Runtime Verification; Formal SMT Verification; Bitcoin PSBT; Fail-Closed Containment

---

## 1. Introduction

Software execution governors for Bitcoin wallets aim to enforce defense-in-depth authorization invariants so that compromising a single signing credential does not suffice to spend funds. Prior AILEE Trust Layer development (`v10.4.2` through `v10.5.0`) formalized the conjunctive wallet-side authorization invariant:

$$E(x, t) = C(x, t) \land I(x, t) \land P(x, t) \land F(x, t) \land \neg K(x, t)$$

where $C(x,t)$ verifies classical (`secp256k1` ECDSA) and post-quantum (`ML-DSA`, `SLH-DSA`) transaction signatures, $I(x,t)$ verifies an independently signed quorum intent token, $P(x,t)$ checks operational spending caps, daily velocity, address hygiene, and allowlisted keys, $F(x,t)$ enforces transaction/intent freshness, input digests, and durable monotonic state continuity, and $K(x,t)$ represents an independent fail-closed containment latch (`K = 1 => E = 0`) paired with strictly non-authorizing advisory telemetry (`allow_geometric_veto = False`).

A central engineering mistake in security evaluations of such middleware is conflating *distinct logical modules* or *distinct cryptographic schemes* with *independent fault domains*. In cryptographic engineering, combining two signature algorithms inside one memory space, checking two JSON policy ledgers on one local disk, or giving a secondary recovery quorum unilateral authority to rotate primary intent keys leaves single points of failure intact.

### 1.1 Contributions and Classification Discipline

This manuscript makes three bounded engineering contributions, maintaining explicit classification labels throughout: `[Observed]` for facts established directly from repository source inspection, git history, solver output, or test executions; `[Modeled]` for formal fault-domain and SMT deductions conditioned on stated axioms; and `[Proposed]` for architectural designs beyond the verified local offline prototype. Facts concerning real production deployments not determinable from repository artifacts are explicitly marked `unknown`.

1. **Shared-Host Resilience Audit (`PR #111` vs `PR #113` / `main`):** We record exact provenance across the Phase 5D–6 validation branch (`f375276b`) and `v10.5.0` (`d5497110`), map every authorization, enforcement, persistence, and recovery function to shared dependencies, prove that upstream `main` is `NOT SUPPORTED` for $\kappa \ge 2$ ($\kappa = 1$ shared-host cut), and identify three concrete governance asymmetries (`Domain R` unilateral intent-key rotation, unrecursed child validation in `_validate_phase5c_witness` and duplicate-key admission in `QuorumContinuityWitness.__init__`, and `T=1` high-water-mark loss when primary state is unreadable).
2. **Offline Multi-Domain Strengthening Architecture & Cross-Runtime Implementation:** Within an isolated branch (`feat/kappa2-multidomain-prototype`), we close those software gaps, decouple `2-of-3` witnesses and `Domain B` approval/binary PSBT parsing into separate OS processes via `AF_UNIX` IPC, implement unanimous commitment and signature checking across Python, pure Rust, and Node.js/OpenSSL `3.6.3`, enforce cross-domain `(R + B)` co-authorization on policy rotation and `T=1` remediation, and verify a network-disabled Bitcoin Core `v30.2.0` regtest `2-of-2` P2WSH script binding.
3. **Conditional $\kappa = 2$ Formal Verification & Boundary Accounting:** We prove in Z3 `QF_LIA` that under single-domain compromise axioms across `Domain A`, `Domain B`, `Domain R`, or `1-of-3` witnesses (`Comp_W <= 1`), unauthorized execution and unilateral control takeover remain unsatisfiable (`5/5` `unsat`), while explicitly showing dual-domain compromise (`Comp_A && Comp_B`) is satisfiable (`sat`), bounding the model tightly at $\kappa = 2$—and documenting cleanly why localhost process separation does not fulfill hardware-rooted HSM attestation (`NIST P-256` local enclave mismatch) or external third-party audit prerequisites.

---

## 2. Threat Model and Definition of Trust-Domain Cut ($\kappa$)

Let $\mathcal{D}$ denote the set of abstract trust domains participating in transaction authorization, persistence, lifecycle key rotation, and containment recovery. Let $\mathcal{S}(d)$ denote the set of underlying operational and technical dependencies required for domain $d \in \mathcal{D}$ to preserve its integrity assumptions: human/organizational operators, physical host OS kernel and RAM, cryptographic credential storage, C/system software libraries, durable storage media, and administrative lifecycle authorities.

**Definition 1 (Shared-Dependency Collapse and Minimum Cut $\kappa$).** Two components $u, v$ belong to the same effective fault vertex whenever $\mathcal{S}(u) \cap \mathcal{S}(v)$ contains an unisolated dependency whose failure compromises both $u$ and $v$. Define the **minimum trust-domain cut** $\kappa$ as:

$$\kappa = \min \Big\{ |D'| : D' \subseteq \widetilde{\mathcal{D}},\ \text{compromise or failure of } D' \text{ permits unauthorized spend or unilateral governance takeover} \Big\}$$

where $\widetilde{\mathcal{D}}$ partitions components only across verified independent dependencies. Naming two Python objects differently or mixing classical `secp256k1`/`Ed25519` with post-quantum `ML-DSA`/`SLH-DSA` does not increase $\kappa$ if both share the same host process, filesystem root, or recovery override.

### 2.1 Separating Wallet-Side Enforcement from Bitcoin Layer-1 Consensus

Following `v10.5.0` threat boundary `F3` ([contracts.py](../ailee/domains/wallet_governance/contracts.py), [pqc_hybrid.py](../ailee/domains/wallet_governance/pqc_hybrid.py), [V10_5_0_CFR_REMEDIATION.md](./V10_5_0_CFR_REMEDIATION.md)), wallet governance must be analyzed strictly separately from Bitcoin Layer-1 consensus:

- **Wallet-side governed path (`[Observed]`):** Enforces `C && I && P && F && ~K`, hybrid `ML-DSA`/`SLH-DSA` + `secp256k1` signatures bound via `HybridBindingContext`, spend/velocity limits, UTXO input commitments, monotonic wall-clock checks, and continuity witness checkpoints. `prevents_onchain_exposed_key_spend` is explicitly `False`.
- **Bitcoin Layer-1 consensus (`[Observed]`):** Enforces only Bitcoin Script validity. A local Python/Rust/Node policy reject cannot stop an external adversary who already holds consensus-valid Layer-1 signing keys for a single-signature UTXO from broadcasting directly to peers (`simulate_external_consensus_broadcast` in [execution_governor.py](../ailee/domains/wallet_governance/execution_governor.py#L913)). Conversely, encoding `wsh(multi(2, pub_a, pub_b))` on Layer 1 forces consensus itself to reject single-party spends lacking both classical ECDSA signatures, while post-quantum (`ML-DSA-65`) authorization and governor epoch/velocity invariants remain strictly wallet-side controls.

---

## 3. Baseline Resilience Review: `PR #111` vs `PR #113` (`v10.5.0`)

### 3.1 Provenance Comparison (`[Observed]`)

- **Historical Baseline — PR #111 (`f375276b1fc5938a4dbfb608056d7575592725c2`, head `b424fbbb53f4715517dc289750b6bca39b24b03d`):** Merged validation artifacts (28 files, `+5,432` lines onto `research/phase5c-persistent-wallet-governance`) stacked over PR #109 (`46571ced` / `227e111`) and PR #110 (`29acbb8c`). Introduced Phase 5D matched control comparisons (`70/70` Phase 5C vs witness-equipped Phase 5B parity in [PHASE5D_IMPLEMENTATION_RESULTS.md](./PHASE5D_IMPLEMENTATION_RESULTS.md)), Phase 5E Z3 abstraction (`verification/phase5e_containment.smt2`, `15/15` `unsat`, `3/3` `sat`, `11/11` exact trace matches), and single-wallet regtest/Secure Enclave checks. Under PR #111 defaults, intent/recovery quorums used classical `Ed25519`/`secp256k1`, unpinned PQ pubkeys could pass if `enrolled_pq_pubkeys` was empty, a single `FileContinuityWitness` could brick operations upon `T=1` corruption, and `evaluate()` ran purely inside one Python runtime.
- **Merged `main` — PR #113 (`d549711087006d459f8375061052377e64ed2052`, tree equal to `a43b32679ca11a687d1e64ebebb65d2411c1f124`, tag `v10.5.0`):** Consolidated PRs #109–#112 (`be66dbe`, `2b981ab`, `a43b326`) across 67 files and added software remediation for cryptographic failure modes:
  - **F1:** Standardized PQ intent, recovery, and policy quorums (`ML-DSA-44/65/87`, `SLH-DSA-SHA2-128s/128f`), blocking classical rollback once `require_pq_approvers=True`.
  - **F2:** Enrolled pubkey pinning (`check_enrolled_signing_keys`) failing closed (`UNENROLLED_SIGNING_KEY`) when empty or unmatched under `enforce_enrolled_pubkeys=True`.
  - **F4-Witness / Bounds:** `M-of-N` `QuorumContinuityWitness` tolerating up to `N - M` witness faults, plus strict byte-length/timeout limits in `StandardsPQVerifier`.
  - **F5:** Enforced `HybridBindingContext` (`compute_governed_signing_message`) tying network, tx digest, `classical_alg`, `pq_alg`, hashed pubkeys, `policy_epoch`, and intent digest.
  - **F6:** Full UTXO `compute_inputs_commitment_hex` (`require_bound_inputs`) and monotonic caller timestamps (`require_explicit_eval_time`, `monotonic_eval_time_ms`).
  - **F7 & F8:** Hardened Z3 model `verification/phase5f_cfr_hardened.smt2` (`9/9` safety `unsat`, `4/4` liveness `sat`) and two-phase `remediate_integrity_with_quorum` (`T=1 -> 0` while preserving `K=1`).

### 3.2 Trust-Domain Mapping & Structural Findings on `v10.5.0`

| Architectural Role | `v10.5.0` Enforcement Symbols | Observed Code Boundary (`[Observed]`) | Effective Dependency / Cut (`[Modeled]`) | Real Deployment |
| --- | --- | --- | --- | --- |
| Signing & Tx Crypto (`C`) | `Secp256k1EcdsaVerifier`, `StandardsPQVerifier`, `HybridDualAuthorizer` ([layers.py#L89-L125](../ailee/domains/wallet_governance/layers.py#L89-L125)) | In-process Python calls into shared `cryptography` / `OpenSSL` C libraries; `Secp256k1EcdsaVerifier` falls back to pure-Python `ecdsa` | Shares host OS, process memory, & C crypto stack with governor | `unknown` |
| Intent Approval (`I`) | `AsymmetricIntentApprover`, `QuorumIntentVerifier` ([trust_separation.py#L851](../ailee/domains/wallet_governance/trust_separation.py#L851)) | Disjoint public-key verification logic inside Python; `main` has no off-host binary PSBT parser verifying output scriptPubKeys | Cryptographic isolation of keys *if* externally held; in-repo runs share verification host/runtime | `unknown` |
| Governance & Containment (`P, F, K`) | `IndependentExecutionGovernor`, `PersistentWalletSimulator` ([execution_governor.py#L971](../ailee/domains/wallet_governance/execution_governor.py#L971)) | Enforces `C && I && P && F && ~K`, atomic state commits, file locking, and `allow_geometric_veto = False` | Host root/RAM compromise directly controls policy flags, ledger updates, and `evaluate()` return values ($\kappa = 1$) | `unknown` |
| Continuity Witnesses (`W`) | `FileContinuityWitness`, `QuorumContinuityWitness` ([persistence.py#L202-L445](../ailee/domains/wallet_governance/persistence.py#L202-L445)) | `main` checks distinct paths across `FileContinuityWitness`, **not** distinct `_integrity_key`s; `_validate_phase5c_witness` skips recursion into `QuorumContinuityWitness` | Local files under shared host root unless mounted/hosted remotely; same-key quorum configuration passes factory checks in `main` | `unknown` |
| Recovery & Policy Lifecycle (`R`) | `QuorumRecoveryVerifier`, `plan_authorized_policy_transition`, `remediate_integrity_with_quorum` | `Domain R` alone can rotate `intent_approvers` or remediate `T=1`; `_remediate_governed_integrity` falls back to empty `self.ledger` when `bundle is None` | Unilateral `Domain R` compromise can replace intent quorums; `T=1` primary wipe can zero `last_nonce` and `rolling_spent_sats` | `unknown` |

### 3.3 Verdict on Baseline `main` (`v10.5.0`)

**Verdict: `NOT SUPPORTED` for $\kappa \ge 2$ (`[Observed]` / `[Modeled]`).**  
Upstream `v10.5.0` explicitly documents its shared-host boundary (`F4-Host` in `V10_5_0_CFR_REMEDIATION.md`) as $\kappa_{\text{local}} = 1$. Even ignoring physical single-host co-location, `main` lacked symmetric `(R + B)` co-authorization on intent-key rotation, lacked `last_tx_nonce` / `rolling_spent_sats` persistence across `ContinuityCheckpoint`, did not recurse into `QuorumContinuityWitness` children inside `_validate_phase5c_witness`, and did not provide off-host runtime or process isolation in the codebase.

---

## 4. Strengthened Multi-Domain Prototype Design (`#1`–`#6`)

To evaluate what software, formal, and Layer-1 script evidence is achievable locally—and prepare a clean `v10.6.0` release candidate with synchronized multi-runtime metadata (`Python`, `Rust`, `C++`, `TypeScript`, `CITATION.cff`, `CHANGELOG.md`) and GitHub Actions CI (`kappa2-multidomain` plus Python `3.9–3.11`)—we implemented the strengthened prototype on `feat/kappa2-multidomain-prototype`:

```mermaid
flowchart LR
    U["Human / Policy Operators"] --> DA
    U --> DB
    U --> DR

    subgraph DA["Domain A: Python Coordinator + Signer A"]
      GOV["IndependentExecutionGovernor (kappa2 Policy)"]
      SA["ProcessIsolatedSigner A (AF_UNIX)"]
      L1A["Regtest Wallet A (priv_a, pub_b)"]
    end

    subgraph DB["Domain B: Node.js v24.3.0 Daemon (AF_UNIX)"]
      PSBT["Pure-JS Bech32/Bech32m & PSBT Binary Parser"]
      LED_B["Independent Domain B Ledger (nonce, spent, epoch)"]
      SIGN_B["ML-DSA-65 / Ed25519 Keys + Regtest Wallet B"]
    end

    subgraph DW["Domain W: 2-of-3 Process Witnesses (AF_UNIX)"]
      W1["Witness Daemon 1 (key_1)"]
      W2["Witness Daemon 2 (key_2)"]
      W3["Witness Daemon 3 (key_3)"]
    end

    subgraph VER["CrossRuntimeVerifier"]
      PY["Python (ecdsa / OpenSSL 3.6.3)"]
      RS["Rust (ailee_commitment_check)"]
      JS["Node.js (node:crypto / OpenSSL)"]
    end

    DR["Domain R: Offline PQ Recovery Quorum"] -->|Co-Auth w/ Domain B| GOV
    DB -->|QuorumIntent + Co-Auth| GOV
    DA <--> VER
    DB <--> VER
    DA <--> DW
    L1A -->|"Partial PSBT A"| L1C["Bitcoin Core Regtest (-networkactive=0): wsh(multi(2, pub_a, pub_b))"]
    DB -->|"Partial PSBT B"| L1C
```

### 4.1 Cross-Process Separation & Witness Hardening (`#1`)

- Implemented `ProcessWitnessDaemon` and `ProcessWitnessClient` ([domain_separation_ipc.py](../ailee/domains/wallet_governance/domain_separation_ipc.py#L136-L259)) running separate OS subprocesses over `0o600` `AF_UNIX` sockets; Domain A receives only a protocol proxy and never accesses witness HMAC keys or files directly.
- Updated `QuorumContinuityWitness.__init__` ([persistence.py](../ailee/domains/wallet_governance/persistence.py#L352-L377)) to reject shared `_integrity_key` values across `FileContinuityWitness` leaves.
- Updated `_validate_phase5c_witness` ([execution_governor.py](../ailee/domains/wallet_governance/execution_governor.py#L2229-L2264)) to recursively enforce directory isolation (`outside state_dir`) and key separation on `QuorumContinuityWitness` child witnesses as well as IPC `socket_path` attributes.

### 4.2 Symmetric Cross-Domain Co-Authorization & `T=1` Watermark Floors (`#2`)

- **Policy Lock Flags:** Added `require_cross_domain_policy_transition` and `require_cross_domain_remediation` to `WalletPolicyConfig` ([contracts.py](../ailee/domains/wallet_governance/contracts.py#L288-L289)), persisted deterministically in `policy_to_snapshot` / `policy_from_snapshot` ([persistence.py](../ailee/domains/wallet_governance/persistence.py)), and enabled via `create_kappa2_hardened_policy(...)` ([execution_governor.py](../ailee/domains/wallet_governance/execution_governor.py)). Both Python `plan_authorized_policy_transition` (`KAPPA2_CROSS_DOMAIN_LOCK_CANNOT_BE_RELAXED`) and Node.js `domain_b_approver_daemon.mjs` (`DOMAIN_B_REFUSES_POLICY_DOWNGRADE`) refuse disabling these locks once set.
- **Domain-Separated Co-Authorization:** Added `PHASE6_POLICY_COAUTH_DOMAIN` (`"ailee-phase6-policy-coauth/v1"`) and `PHASE6_REMEDIATION_COAUTH_DOMAIN` (`"ailee-phase6-remediation-coauth/v1"`) in [trust_separation.py](../ailee/domains/wallet_governance/trust_separation.py), verifying both Recovery quorum signatures (`R`) and Intent quorum co-signatures (`Domain B`) during `transition_policy` and `remediate_integrity_with_quorum`. Node's Domain B additionally tracks `signed_policy_epochs` to block equivocation across the same `expected_policy_epoch`.
- **Watermark Continuity Across `T=1`:** Extended `ContinuityCheckpoint` with `last_tx_nonce: int = 0` and `rolling_spent_sats: int = 0` ([persistence.py](../ailee/domains/wallet_governance/persistence.py#L155-L197)), enforced monotonic bounds in `_is_non_monotonic_checkpoint` and `_check_witness_consistency`, and updated `_remediate_governed_integrity` ([persistence.py](../ailee/domains/wallet_governance/persistence.py#L2518-L2615)) to compute `max(...)` across in-memory ledger, surviving witness checkpoints, and Domain B-attested floors (`min_last_tx_nonce_floor`, `min_rolling_spent_sats_floor`).

### 4.3 Custody Boundary & macOS Hardware Capability Status (`#3`)

- Implemented `SignerAdapterProtocol` and `ProcessIsolatedSigner` ([domain_separation_ipc.py](../ailee/domains/wallet_governance/domain_separation_ipc.py#L264-L383)), keeping `secp256k1` and `ML-DSA-65` private keys inside an isolated daemon process behind a digest-signing interface. Its `attestation_metadata()` explicitly reports `hardware_rooted: false`, `attestation_type: "software_process_isolation_only"`, and `hsm_protocol_compatible: true`.
- Re-verified [phase6_secure_enclave_capability.swift](../scripts/phase6_secure_enclave_capability.swift) (`[Observed]`): CryptoKit confirms `secure_enclave_api_available: true` on `NIST P-256 ECDSA`, while `matches_current_phase5c_intent_algorithms` and `independent_hardware_attestation_performed` remain `false`. True HSM/TEE custody remains an open external gate.

### 4.4 Cross-Runtime Verification & Independent Binary Parsing (`#4`)

To remove common-mode Python implementation bugs:

1. **Rust Canonical Commitment & Bounds Binary:** [ailee_commitment_check.rs](../src/bin/ailee_commitment_check.rs) compiles cleanly under `cargo clippy --all-targets --all-features --locked -- -D warnings` and `cargo build --bin ailee_commitment_check --locked` with existing crate dependencies (`sha2`, `serde_json`). It independently serializes Python-equivalent canonical ASCII JSON (`sort_keys=True`), computes double-SHA256 transaction commitments, input/output digests, `QuorumAuthenticatedIntent` digests, and length-prefixed `HybridBindingContext` digests, and enforces checked satoshi conservation and policy bounds.
2. **Node.js `v24.3.0` Domain B Approver & Raw-Tx/PSBT Parser:** [domain_b_approver_daemon.mjs](../scripts/domain_b_approver_daemon.mjs) persists an independent monotonic ledger (`domain_b_state.json`), signs `Ed25519`/`secp256k1` natively via `node:crypto` and `ML-DSA`/`SLH-DSA` via OpenSSL `>= 3.5` CLI, and parses binary SegWit raw transactions and BIP-174 PSBTs (`0x70736274ff` header, global unsigned tx, `witness_utxo` amounts, and Bech32/Bech32m output `scriptPubKey` decoding) so a tampered Domain A payload cannot disguise destination addresses or amounts.
3. **Python Standards Crypto Fallback & CI Portability:** [pqc_hybrid.py](../ailee/domains/wallet_governance/pqc_hybrid.py), [trust_separation.py](../ailee/domains/wallet_governance/trust_separation.py), and [domain_separation_ipc.py](../ailee/domains/wallet_governance/domain_separation_ipc.py) support `cryptography` priority with OpenSSL `>= 3.5` SPKI DER (`ML-DSA-44/65/87`, `Ed25519`) and pure-Python `ecdsa` fallbacks, while `tests/test_kappa2_multidomain_prototype.py` includes Python `3.9+` compatible guards and `test_portable_cross_runtime_ed25519_rust_node_coauth` so Ubuntu 24.04 CI runners without OpenSSL `3.5` still exercise live IPC witnesses, Rust, Node.js Domain B, co-authorization, and `T=1` watermark preservation.
4. **Unanimous Multi-Runtime Quorum (`CrossRuntimeVerifier`):** Requires `python_ok && rust_ok && node_ok` with zero violations before execution proceeds in prototype tests ([domain_separation_ipc.py](../ailee/domains/wallet_governance/domain_separation_ipc.py#L717)).

---

## 5. Formal Verification, Trace Conformance, and Regtest L1 Results (`#5`, `#6`)

### 5.1 Z3 Formal Safety, Liveness, and Exact $\kappa = 2$ Modeling (`[Observed]` / `[Modeled]`)

We extended AILEE's SMT-LIB (`QF_LIA`) verification suite with [phase6_kappa2_multidomain.smt2](../verification/phase6_kappa2_multidomain.smt2) ([phase6_kappa2_verify.py](../scripts/phase6_kappa2_verify.py), archived in [benchmarks/phase6_kappa2_multidomain_results.json](../benchmarks/phase6_kappa2_multidomain_results.json)), explicitly modeling worst-case compromise predicates `Comp_A`, `Comp_B`, `Comp_R`, and `Comp_W_cnt` (`0..3`), plus domain soundness axioms. Table 1 summarizes all Z3 `4.16.0` model-checking and concrete trace results executed after our final source edit.

| Verification Artifact | Properties Checked (`[Observed]`) | Result (`Z3 4.16.0`) | Proof Scope & Assumptions (`[Modeled]`) |
| --- | --- | --- | --- |
| [phase5e_containment.smt2](../verification/phase5e_containment.smt2) | Initiation, inductive invariant, denial non-mutation, containment persistence, advisory non-interference | `15/15` `unsat`, `3/3` `sat` (`all_expected: true`) | Symbolic transition relation; assumes atomic commit & honest host execution |
| [phase5f_cfr_hardened.smt2](../verification/phase5f_cfr_hardened.smt2) | `C_c` break vs PQ quorums/pinning, hybrid/UTXO/clock binding, two-phase `T=1` remediation & recovery | `9/9` `unsat`, `4/4` `sat` (`all_expected: true`, archived in [benchmarks/phase5f_cfr_hardened_results.json](../benchmarks/phase5f_cfr_hardened_results.json)) | Separates classical compromise from PQ invariants within abstract model |
| [phase6_kappa2_multidomain.smt2](../verification/phase6_kappa2_multidomain.smt2) | Single-domain compromises (`Comp_A`, `Comp_B`, `Comp_R`, `Comp_W_cnt=1`), watermark preservation on `T=1`, `1`-witness outage liveness, and `Comp_A && Comp_B` collusion witness | `5/5` safety `unsat`, `2/2` liveness/bound `sat` (`all_passed: true`) | Proves $\kappa = 2$ *conditionally* on non-compromised peer signing axioms and unforgeability |
| [phase5e_implementation_trace.py](../scripts/phase5e_implementation_trace.py) | Concrete Python governor states vs Phase 5E SMT relation | `11/11` `exact_matches` (`sat, unsat`) | Finite observed trace correspondence; not general program refinement |
| [phase5f_implementation_trace.py](../scripts/phase5f_implementation_trace.py) | Hardened CFR F1/F6/F8 Python trace + 1-of-3 witness fault + `T=1` remediation watermark preservation | `6/6` `all_matched: true` (`sat, unsat`, archived in [benchmarks/phase5f_observed_transition_results.json](../benchmarks/phase5f_observed_transition_results.json)) | Preserves `txn_nonce=1`, `spent=100000` across primary `wallet_state.json` wipe |

### 5.2 Isolated Offline Regtest `2-of-2` P2WSH & Prototype Suite Verification (`[Observed]`)

Running [phase6_regtest_multisig_demo.py](../scripts/phase6_regtest_multisig_demo.py) (archived in [benchmarks/phase6_regtest_2of2_multisig.json](../benchmarks/phase6_regtest_2of2_multisig.json)) against a fresh, disposable Bitcoin Core `v30.2.0` node (`-regtest -networkactive=0 -listen=0 -connect=0`) with separate descriptor wallets (`signer_a` holding private key A only, `signer_b` holding private key B only, and key-less watch-only `coord` holding `wsh(multi(2, pub_a, pub_b))`) established:

- Submitting a spoofed destination output against the real unsigned BIP-174 PSBT was rejected by Node.js Domain B (`RAW_TX_OUTPUT_MISMATCH`).
- Single-wallet signing by either `signer_a` alone or `signer_b` alone produced incomplete PSBTs (`finalizepsbt` returned `complete: false`).
- Following unanimous `CrossRuntimeVerifier` agreement and `IndependentExecutionGovernor` (`create_kappa2_hardened_policy`) authorization over a `2-of-3` process witness quorum, combining both partial PSBTs finalized cleanly (`combined_2of2_complete: true`) and passed `testmempoolaccept` (`allowed: true`) with zero transaction broadcast, empty mempool, unchanged UTXO, and full temporary-directory cleanup.

Complete post-edit test suite ledger on the `v10.6.0` workspace (`Python 3.13.13`, `Cargo --locked`, `Z3 4.16.0`, `Node v24.3.0`, `OpenSSL 3.6.3`, `CMake/AppleClang`):

| Verification Suite | Outcome | Scope / Notes |
| --- | --- | --- |
| `tests/test_kappa2_multidomain_prototype.py` | **`6 passed, 0 skipped`** | End-to-end process witnesses, Node Domain B, Rust verifier, portable `Ed25519` cross-runtime path, cross-domain co-auth, `T=1` watermarks, Z3 models/traces, regtest `2-of-2` P2WSH |
| `tests/test_release_metadata.py` & `tests/test_governance_v1.py` | **`18 passed, 1 skipped`** | Verifies `v10.6.0` metadata consistency across Python, Rust, C++, TypeScript, `CITATION.cff`, `README.md`, CI; skips optional `FastAPI` route test locally |
| Full `pytest -q` | **`1419 passed, 16 skipped, 0 failed`** | Local `miniforge3` Python 3.13 lacks the `cryptography` wheel, causing 13 `cryptography`-guarded wallet skips (exercised via `kappa2-multidomain` CI with `cryptography>=45.0.0`) and 3 non-wallet optional integration skips |
| `cargo fmt --all -- --check && cargo clippy ... -D warnings && cargo test --all-targets --locked` | **`40 passed, 0 failed`** | Pure-Rust verifier + all locked Rust crate tests (`28 + 7 + 5 + 0`), zero clippy/fmt warnings (`ailee_trust_core v10.6.0`) |
| `cmake -S . -B /tmp/ailee-cpp-build && cmake --build ... && ctest` | **`1/1 passed`** | C++ temporal provenance build & test at `VERSION 10.6.0` |
| `scripts/phase6_isolated_regtest_smoke.py --psbt-check` | **Passed (`allowed: true, broadcast: false`)** | Re-verified single-node PSBT dry-run baseline |

Note on performance measurements (`[Observed]`): in `v10.5.0`'s archived Phase 5D matched control study ([PHASE5D_IMPLEMENTATION_RESULTS.md](./PHASE5D_IMPLEMENTATION_RESULTS.md)), in-process Phase 5C evaluation measured `6.092 ms` median vs `5.687 ms` for witness-equipped Phase 5B across 210 local observations (`Darwin arm64`). The IPC prototype in this study introduces subprocess and CLI verification latency intentionally omitted from comparative runtime ranking because localhost daemon communication is not representative of distributed wide-area deployment latency.

---

## 6. Residual Limitations, Open External Gates, and Conclusion

1. **Acceptance Criteria Evaluation:** Our prototype satisfies both offline criteria at the *multi-process, multi-runtime, and Layer-1 regtest script level*: no single software domain cut (`Domain A`, `Domain B`, `Domain R`, or `1-of-3` witness daemon) permits unauthorized spends, policy-flag relaxation, or watermark resets, while authorized recovery (`R + B` followed by `R`) safely restores operations after simulated primary-store loss.
2. **Physical Host and Administrative Separation (`unknown`):** Because all prototype processes execute on one macOS workstation under one user account in this study, physical infrastructure independence remains `[Proposed]`. Production $\kappa \ge 2$ custody requires deploying Domain A, Domain B, each witness daemon, and Domain R across separate physical hosts/VMs, distinct administrative accounts, and independent human signers.
3. **Gate #3 — Protocol-Compatible Hardware Custody and Attestation:** True non-extractable private key storage requires integrating certified HSMs, smartcards, or attested TEEs behind `SignerAdapterProtocol` matching protocol signature algorithms (`secp256k1`, `Ed25519`, or audited FIPS 204/NIST P-256 extensions) with verifiable remote attestation.
4. **Gate #6 — Independent Security Audit & Remote CI Execution:** `.github/workflows/ci.yml` defines a dedicated `kappa2-multidomain` Ubuntu 24.04 CI job (`cryptography>=45.0.0`, `ecdsa`, Node 24, Rust, `Z3`) plus Python `3.9–3.11` bare test matrix; remote GitHub Actions execution upon PR push and independent external cryptographic/systems review covering cross-runtime JSON/binary parsing equivalence, PSBT script verification, and key-rotation ceremonies remain prerequisites prior to any production claim.
5. **Bitcoin Layer-1 Consensus Boundary (`F3`):** Local post-quantum signatures (`ML-DSA-65`, `SLH-DSA`) do not alter Bitcoin Script rules on mainnet or regtest; long-term on-chain resistance against cryptanalytically relevant quantum computers requires Bitcoin consensus upgrades (e.g., `BIP-360` P2MR or soft-forked PQ opcodes).

**Conclusion:** Upgrading a governed wallet from shared-host $\kappa = 1$ to verifiable multi-domain resilience requires more than hybrid cryptography inside one runtime: it requires symmetric cross-domain co-authorization across normal, rotation, and remediation paths, monotonic high-water-mark survival across witnesses, independent raw-transaction parsing across distinct runtimes, and Layer-1 multisignature enforcement—paired transparently with non-bypassable physical, hardware, and external audit gates.

---

## Declarations & Reproducibility

- **Competing Interests / Funding:** Author-maintained open-source research (`MIT` License); author to insert institutional/funding disclosures prior to journal submission.
- **Safety & Ethics Statement:** All tests, Bitcoin Core regtest chains (`-networkactive=0`), and cryptographic keys in this study are strictly disposable offline fixtures (`MAINNET_FORBIDDEN`); no live networks, production wallets, or real assets were accessed.
- **Reproducibility Commands** (inside `/Users/donfeeney/.gemini/antigravity/scratch/AILEE-Trust-Layer-kappa2-prototype`):
  ```sh
  cargo build --bin ailee_commitment_check --locked && cargo test --locked --quiet
  PYTHONPATH=. python3 -m pytest -v tests/test_kappa2_multidomain_prototype.py tests/test_release_metadata.py
  PYTHONPATH=. python3 scripts/phase5f_verify_cfr.py
  PYTHONPATH=. python3 scripts/phase6_kappa2_verify.py
  PYTHONPATH=. python3 scripts/phase5f_implementation_trace.py
  PYTHONPATH=. python3 scripts/phase6_regtest_multisig_demo.py
  swift scripts/phase6_secure_enclave_capability.swift
  ```

---

## References

1. Feeney Jr., D. M. (2026). *AILEE Trust Layer (`v10.5.0` baseline; `v10.6.0` multi-domain strengthening candidate)*. Zenodo (`https://doi.org/10.5281/zenodo.23093176`); source repository `https://github.com/dfeen87/AILEE-Trust-Layer`.
2. National Institute of Standards and Technology (NIST). *NIST FIPS 203 (ML-KEM)* — key-encapsulation standard referenced for supporting transport channels in `ailee/domains/wallet_governance/pqc_hybrid.py`.
3. National Institute of Standards and Technology (NIST). *NIST FIPS 204 (ML-DSA)* — `ML-DSA-44`, `ML-DSA-65`, and `ML-DSA-87` signature standard referenced in `ailee/domains/wallet_governance/pqc_hybrid.py` and verified via OpenSSL `3.6.3`.
4. National Institute of Standards and Technology (NIST). *NIST FIPS 205 (SLH-DSA)* — `SLH-DSA-SHA2-128s` and `SLH-DSA-SHA2-128f` stateless hash-based signature standard referenced in `ailee/domains/wallet_governance/pqc_hybrid.py`.
5. Bitcoin Core `v30.2.0` (`bitcoind` / `bitcoin-cli`) Descriptor Wallets, BIP-174 Partially Signed Bitcoin Transactions (`psbt`), and Segregated Witness `wsh(multi(2,...))` scripts.
6. Z3 Theorem Prover (`Z3 version 4.16.0 - 64 bit`, `QF_LIA` logic), invoked via `z3 -smt2`.
7. `BIP360_P2MR_SIMULATED` script target referenced in AILEE Phase 3–5 wallet-governance contracts.
