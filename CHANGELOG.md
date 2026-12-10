# Changelog

### **v11.0.0 — BITCOIN EXECUTION GOVERNANCE — RESEARCH PREVIEW**

**Type:** Major research milestone and release preparation (`10.8.0` → `11.0.0`). No intentional changes to the core trust decision semantics. Experimental wallet governance is not a production wallet.

- Introduces the independent PSBT adapter with exact transaction binding, restricted RPC, strict parsing, cross-runtime verification and transaction-specific post-quantum reservation authorization.
- Adds the Domain C experimental execution boundary: two-leaf Taproot descriptor, native ML-DSA-65 and Schnorr verification, enrolled synthetic signing key custody, source-authenticated evidence producers, mutual IPC authentication, append-only consumption, dual-store continuity and boot-relative temporal resilience.
- At the qualified research checkpoint, records 67/67 integrated synthetic trials and 67/67 installed-system repetitions, three matching same-runner release binary hashes, six clean installation checks and a passing locked Rust advisory audit.
- Separately records ten passing isolated Bitcoin Core descriptor consensus checks, including actual block inclusion for the dual-key operational spend and mature two-key recovery, and rejection of five prohibited spending scenarios.
- Commits qualification wheel hashes and documents the experimental evidence in [Domain C research qualification](docs/DOMAIN_C_RESEARCH_QUALIFICATION.md). Synthetic governance and live descriptor experiments are complementary, not an end-to-end governed live-UTXO signing result.
- Synchronizes Python, Rust, TypeScript, CMake, citation and governance metadata to `11.0.0`. Retains independently versioned experimental crates, protocol identifiers, historical records and dependency versions.

**Upgrade guidance:** Existing core interfaces retain their intended behavior; the Domain C prototype requires explicit fresh research enrollment for the new state and IPC formats. Older experimental state must not be silently migrated or reset. Mainnet operation, real-funds custody, production readiness and Bitcoin consensus post-quantum security are outside this release's scope. Final CI must pass before tagging; no release is implied by this changelog entry alone.

---

### **v10.8.0 — COMPARATIVE TRUST-DOMAIN ANALYSIS & FORMAL VERIFICATION HARDENING**

**Type:** Additive research and verification release preparation (`10.7.0` → `10.8.0`). No intentional production decision-semantics changes.

- Adds comparative dependency-hypergraph, fault-tree, exhaustive oracle, ROBDD, SMT, and MILP analysis; confirms the ten original structural thresholds under the stated modeling assumptions and distinguishes minimum-cardinality from inclusion-minimal cuts.
- Adds adversarial semantic, certificate, dependency-completeness and cryptographic failure-conditioning checks. Performance findings remain workload-specific.
- Preserves the original SMT specification and its two counterexamples (48 UNSAT, 2 SAT in the expanded matrix); adds `verification/phase6_kappa2_multidomain_v2_corrected.smt2` with reported 50 UNSAT, a direct Equation (10) counterexample query UNSAT, and 10/10 SAT non-vacuity checks. Targeted regression tests report three passes (one formal and two implementation tests); the combined research suite previously reported 20 passes. These are author-directed results, not independent assurance or evidence of final release CI.
- Adds research dependency installation for the Python matrix and offline container, and Python 3.9-compatible bitmask population counting; preserves the core runtime dependency contract and historical benchmark artifacts.
- Documents the conditional soundness and isolation assumptions, witness payload abstraction, numeric serialization limitation, and unverified production deployment and Bitcoin Layer-1 post-quantum security boundaries. See [formal correction report](docs/PHASE6_FORMAL_CORRECTION_REPORT.md) and [evidence supplement](docs/PHASE4_MANUSCRIPT_EVIDENCE_SUPPLEMENT.md).
- Synchronizes active package, citation, governance metadata, documentation and release checks to `10.8.0`; preserves prior release history and reproduction protocol identifiers. Final release CI and archival identifiers must be verified before tagging.

---

### **v10.7.0 — MODELED DEPLOYMENT-GATE HYPERGRAPH & Z3 INFRASTRUCTURE VERIFICATION**

**Type:** Formal deployment-gate verification and release alignment (`10.6.2` → `10.7.0`).

- **Extended Deployment-Gate Dependency Hypergraph (`scripts/phase6_hypergraph_cut.py`):**
  - Adds `BAD_SETS_DEPLOY` (incorporating out-of-protocol L1 dual-key extraction `{c_sign_A, c_I}` alongside dual-domain spend, policy rotation, and watermark resets) and `build_deployment_gate_topologies()` / `run_deployment_analysis()`.
  - Solves `deploy_separated_isolated` (`15` roots across separate physical hosts, HSM/TEE custody vertices `d_hsm_A/B/R`, and independent organizational admins → `minimum_cut_kappa = 2`, `18` minimal size-2 cuts) and four single-root common-mode diagnostic collapses (`deploy_diagnostic_shared_cloud_iam`, `deploy_diagnostic_shared_supply_chain`, `deploy_diagnostic_shared_admin`, `deploy_diagnostic_shared_hsm_vendor` → `minimum_cut_kappa = 1`).
- **Z3 Target-Deployment Infrastructure SMT Model (`verification/phase6_deploy_architecture.smt2`, `scripts/phase6_deploy_verify.py`):**
  - Maps explicit infrastructure failure vertices (`fail_host_*`, `fail_hsm_*`, `fail_admin_*`, `fail_cloud_IAM`, `fail_supply_chain`, `fail_shared_admin`, `fail_shared_hsm_vendor`) and HSM enforcement flags (`hsm_enforced_A/B/R`) into domain compromise and raw L1 key extraction predicates (`L1_unauth_direct_spend`).
  - Verifies `3/3` safety obligations (`unsat`: single-root fault safety $\kappa_{\mathrm{deploy}} \ge 2$ under separation axioms, watermark preservation on `T=1`, and raw L1 key non-extraction across enforced HSMs under dual host compromise) and `7/7` witness/collapse checks (`sat`: 1-witness-host liveness, 2-host collusion tight upper bound $\kappa_{\mathrm{deploy}} = 2$, non-enforced-HSM key extraction, and all 4 size-1 common-mode collapses), archiving `benchmarks/phase6_deployment_modeled_results.json`.
  - All $\kappa_{\mathrm{deploy}} \ge 2$ results are **Modeled** (conditional on stated physical, HSM, and administrative separation axioms); physical production realization and third-party security auditing remain open external gates.
- **Authenticated mTLS + HMAC Network Channels & Cross-VM Verification (`ailee/domains/wallet_governance/domain_separation_ipc.py`, `scripts/domain_b_approver_daemon.mjs`, `scripts/phase6_cross_host_verify.py`):**
  - Extends `ProcessWitnessDaemon`, `ProcessWitnessClient`, `ProcessIsolatedSigner`, and `DomainBProcessHandle` / Node.js Domain B from localhost `AF_UNIX` only to mutually authenticated TLS (`TLSv1.2+`, `CERT_REQUIRED`) with per-request monotonic `HMAC-SHA256` authentication and anti-replay sequence guards (`--tcp-host`, `--tcp-port`, `--tls-cert`, `--tls-key`, `--tls-ca`, `AILEE_IPC_AUTH_TOKEN_HEX`).
  - Executes both `loopback-tls` and cross-OS `--mode cross-vm` (`Darwin-arm64` host Domain A + 2 witnesses ↔ `Linux aarch64` Ubuntu VM containers running Node.js Domain B and Witness 3 over mTLS TCP), verifying missing-cert/forged-HMAC/replayed-sequence rejection (`3/3`), `7/7` live SMT trace conformance, `20` valid + `10` spoofed network Domain B checks, and `60/10` cross-runtime fuzz parity (`benchmarks/phase6_cross_host_network_results.json`). Explicitly notes that single-workstation VMs share one hypervisor/operator and therefore observe cross-host protocol operation without establishing production $\kappa_{\mathrm{deploy}} \ge 2$.
- **Device-Local Apple Silicon Secure Enclave `SignerAdapterProtocol` Implementation (`scripts/phase6_secure_enclave_signer.swift`, `SecureEnclaveP256Signer`):**
  - Wraps real non-exportable `SecureEnclave.P256.Signing.PrivateKey` digest signing on Apple Silicon hosts and verifies returned DER P-256 ECDSA signatures (`hardware_rooted=True`), while explicitly reporting NIST P-256 curve mismatch against Bitcoin `secp256k1` / Phase 5C PQ algorithms and absence of remote CA manufacturer attestation (`remote_hardware_attestation_verified=False`).
- **Tests, Reproducibility, Docs & Cross-Runtime Sync (`10.7.0`):**
  - Adds `test_deployment_gate_hypergraph_and_z3_modeled` and `test_authenticated_tls_network_channels_and_enclave_adapter` in `tests/test_v10_6_1_empirical_validation.py`, integrates `scripts/phase6_deploy_verify.py` and `scripts/phase6_cross_host_verify.py --mode loopback-tls` into `scripts/reproduce_empirical.py` (`12/12` parity checks) and `.github/workflows/ci.yml`, updates [`docs/JCEN_DRAFT_SHARED_HOST_RESILIENCE_AND_KAPPA2_GOVERNANCE.md`](docs/JCEN_DRAFT_SHARED_HOST_RESILIENCE_AND_KAPPA2_GOVERNANCE.md) (§6 items 2–3 moved to `Proposed / Modeled (partly Observed)` with explicit limits), and synchronizes Python, Rust, C++, TypeScript, `CITATION.cff`, `Dockerfile`, `README.md`, `docs/VERSIONING.md`, and metadata tests to `10.7.0`.

---

### **v10.6.2 — EMPIRICAL REPRODUCIBILITY & OFFLINE CONTAINER VERIFICATION**

**Type:** Reproducibility and release alignment (`10.6.1` → `10.6.2`).

- Adds a one-command empirical reproduction harness (`scripts/reproduce_empirical.sh`, `scripts/reproduce_empirical.py`) with selected field-level parity checks against archived v10.6.1 benchmark artifacts.
- Adds a version-pinned multi-architecture Docker environment and dependency specifications; build requires network access, while the suite is designed to run with `docker run --rm --network=none ailee-repro:v10.6.2`.
- Adds the `reproducible-container` CI job and extends OpenSSL discovery for post-quantum runtime compatibility.
- Aligns active Python, Rust, C++, TypeScript, citation and CI version metadata to `10.6.2`. Preserves historical benchmark artifacts and seed `10601`.
- Independent security auditing and physical deployment validation remain outstanding; reproduction targets are not new independent security results.

---

### **v10.6.1 — DEPENDENCY-HYPERGRAPH CUT SOLVER, CROSS-RUNTIME DIFFERENTIAL FUZZING & PHASE 6 TRACE CONFORMANCE**

*Model overlapping dependencies rigorously. Fuzz across runtimes. Verify observed multi-domain traces.*

**Type:** Empirical verification, parser hardening, and documentation release (`10.6.0` → `10.6.1`) layered on merged `v10.6.0` (`3b7f593`). Offline `REGTEST`/`TESTNET` scope (`MAINNET_FORBIDDEN`, `allow_geometric_veto=False`) and external custody/audit boundaries remain unchanged.

- **Executable Dependency-Hypergraph Cut Solver (`scripts/phase6_hypergraph_cut.py`):**
  - Implements $\Phi(d) = \{c \in \mathcal{C} : d \in \mathcal{S}(c)\}$ and exact Minimum Hitting Set / Covering Cut enumeration across 11 components, demonstrating pairwise non-transitivity ($u \sim v \land v \sim w \not\implies u \sim w$) and verifying cuts across `v10_5_baseline_shared_host` (`1`), `v10_6_localhost_ipc_full` (`1`), `v10_6_localhost_pruned_protocol` (`2`), `target_separated_deployment` (`2`), and `diagnostic_shared_cloud_iam_collapse` (`1`) in sub-millisecond runtime (`benchmarks/phase6_hypergraph_cuts.json`).
- **Cross-Runtime Differential Fuzzing & Binary Parser Hardening (`scripts/phase6_differential_fuzz.py`, `src/bin/ailee_commitment_check.rs`, `scripts/domain_b_approver_daemon.mjs`):**
  - Adds NDJSON `--batch` streaming support to both `ailee_commitment_check` and `domain_b_approver_daemon.mjs --verify-only`.
  - Tightens Node.js verification against `Buffer.from(..., "hex"/"base64")` silent truncation, enforces `vinCount >= 1` and `voutCount >= 1`, adds `Number.isSafeInteger` checks on `PSBT_WITNESS_UTXO` (`> 2^53 - 1`) and JSON satoshi amounts, and normalizes expected digest hex casing.
  - Runs 1,000 seeded differential cases (`400` randomized P2WPKH/P2WSH/P2TR Bech32/Bech32m raw-tx and BIP-174 PSBT envelopes + `600` adversarial mutations across 12 fault families): **`400/400` unanimous agreement**, **`0` digest mismatches**, and **`0` silent false accepts** (`benchmarks/phase6_differential_fuzz_results.json`).
- **Direct Phase 6 SMT Observed-Trace Conformance (`scripts/phase6_implementation_trace.py`):**
  - Projects 7 live multi-process governor + Node Domain B + `2-of-3` witness daemon + `ProcessIsolatedSigner` transitions onto `verification/phase6_kappa2_multidomain.smt2` via explicit abstraction $\alpha$ (`7/7` exact `[sat, unsat]`, `benchmarks/phase6_observed_transition_results.json`).
- **CI, Tests & Manuscript (`tests/test_v10_6_1_empirical_validation.py`, `.github/workflows/ci.yml`, `docs/`):**
  - Adds automated empirical validation pytest suite, integrates hypergraph, differential fuzzing, and Phase 6 trace verification into CI (`kappa2-multidomain`), updates cross-runtime metadata to `10.6.1`, and refactors [`docs/JCEN_DRAFT_SHARED_HOST_RESILIENCE_AND_KAPPA2_GOVERNANCE.md`](docs/JCEN_DRAFT_SHARED_HOST_RESILIENCE_AND_KAPPA2_GOVERNANCE.md) with worked hypergraph cuts, fuzzing metrics, Appendix A artifact mapping, and expanded academic references.

---

### **v10.6.0 — OFFLINE κ ≥ 2 MULTI-DOMAIN PROTOTYPE, CROSS-RUNTIME VERIFICATION & BENCHMARK CONSOLIDATION**

*Design down. Prove up. Separate trust domains. Keep Layer 1 honest.*

**Type:** Minor experimental research hardening & multi-runtime release alignment (`10.5.0` → `10.6.0`), adding offline multi-domain fault-domain separation (`κ ≥ 2` software prototype), cross-runtime commitment verification, Z3 multi-domain safety/liveness checks, and archived regtest benchmarks.

- **Experimental & Hardware Boundaries Preserved:**
  - `ailee/domains/wallet_governance/` remains an **offline, opt-in, simulated `REGTEST`/`TESTNET` research prototype** (`MAINNET_FORBIDDEN`, `allow_geometric_veto=False`). Software IPC on a single workstation models process isolation rather than separate hardware or organizational custody (`hardware_rooted=False` unless backed by an HSM/enclave).
  - Bitcoin Layer-1 consensus only validates L1 script/signature requirements (`wsh(multi(2,...))`); wallet-side PQ signatures (`ML-DSA`, `SLH-DSA`), velocity caps, and witness continuity remain wallet-side controls.

- **Offline κ ≥ 2 Multi-Domain Strengthening (`ailee/domains/wallet_governance/`):**
  - **OS-Isolated IPC Witnesses & Node.js Domain B (`domain_separation_ipc.py`, `scripts/domain_b_approver_daemon.mjs`):** Separates `ProcessWitnessDaemon` (`2-of-3` `AF_UNIX` IPC) and independent `DomainBProcessHandle` (Node.js raw-tx/PSBT binary parser, velocity/nonce tracking, and approval signer) from Domain A's primary host state.
  - **Cross-Domain Co-Authorization & T=1 Watermark Floors (`execution_governor.py`, `trust_separation.py`, `persistence.py`):** Closes unilateral Recovery-only `(R)` bypasses via mutual `(R + B)` co-authorization on policy rotation and `T=1` remediation while preserving persisted `last_tx_nonce` and `rolling_spent_sats` floors (`create_kappa2_hardened_policy`).
  - **Signer Custody Boundary & Enclave Probe (`SignerAdapterProtocol`, `ProcessIsolatedSigner`, `scripts/phase6_secure_enclave_capability.swift`):** Isolates signing keys behind an explicit IPC/HSM boundary with non-downgrade OpenSSL/Python fallback support (`cryptography` or `ecdsa`) and an opt-in macOS LocalAuthentication / P-256 hardware capability check.
  - **Unanimous Cross-Runtime Verification (`src/bin/ailee_commitment_check.rs`, `CrossRuntimeVerifier`):** Requires Python, pure Rust (`ailee_commitment_check`), and Node.js (`--verify-only`) agreement on transaction commitments, UTXO input/output digests, satoshi conservation, and context-bound signatures.
  - **Formal Multi-Domain Models, Regtest 2-of-2 Demo & CI (`verification/phase6_kappa2_multidomain.smt2`, `.github/workflows/ci.yml`):** Adds Z3 verification (`scripts/phase6_kappa2_verify.py`: `5/5` safety `unsat`, `2/2` liveness `sat`), Phase 5F trace conformance (`6/6`), isolated `bitcoind` `2-of-2` P2WSH regtest check (`scripts/phase6_regtest_multisig_demo.py`, `broadcast: false`), archived JSON results in `benchmarks/`, Python 3.9+ / Rust clippy cleanups, and the `kappa2-multidomain` GitHub Actions job.
  - **Technical Documentation:** Adds [`docs/TECHNICAL_NOTE_SHARED_HOST_RESILIENCE_AND_KAPPA2_STRENGTHENING.md`](docs/TECHNICAL_NOTE_SHARED_HOST_RESILIENCE_AND_KAPPA2_STRENGTHENING.md) and [`docs/JCEN_DRAFT_SHARED_HOST_RESILIENCE_AND_KAPPA2_GOVERNANCE.md`](docs/JCEN_DRAFT_SHARED_HOST_RESILIENCE_AND_KAPPA2_GOVERNANCE.md).

---

### **v10.5.0 — CONSOLIDATION & CRYPTOGRAPHIC FAILURE RESILIENCE (CFR) REMEDIATION**

*Design down. Prove up. Preserve cryptographic integrity. Maintain independent containment.*

**Type:** Minor experimental research hardening & multi-runtime release alignment (`10.4.1` → `10.5.0`), consolidating stacked Phases 5C–6 (`PR #110`, `PR #111`) onto `main` alongside post-classical software remediation (`F1–F2, F4-witness, F5–F8`).

- **Experimental Boundary Preserved (Strict Non-Production Scope):**
  - `ailee.domains.wallet_governance` and `ailee.domains.cybersecurity.geometric` remain **offline, opt-in, simulated `REGTEST`/`TESTNET` research modules** (`MAINNET_FORBIDDEN`, `allow_geometric_veto=False`). Core `CybersecurityGovernor` and `CybersecurityActionWrapper` remain untouched.
  - **No Bitcoin Layer-1 quantum resistance or hardware-enclave claim:** Local software governance cannot prevent consensus-valid on-chain spends using leaked/broken spend keys (`F3`, `prevents_onchain_exposed_key_spend=False`) or bypasses of a compromised host OS/process memory (`F4`). See [`docs/V10_5_0_CFR_REMEDIATION.md`](docs/V10_5_0_CFR_REMEDIATION.md).

- **CFR Software Remediation Implemented (`ailee/domains/wallet_governance/`):**
  - **PQ Intent, Recovery & Policy Quorums (`F1`):** `IntentApprovalAlgorithm` now supports FIPS 204 (`ML-DSA-44/65/87`) and FIPS 205 (`SLH-DSA-SHA2-128s/128f`), with non-downgrade `require_pq_approvers` locks.
  - **Enrolled Signing-Key Pinning (`F2`):** `check_enrolled_signing_keys` enforces `tx.pq_pubkey_hex` and `tx.classical_pubkey_hex` enrollment and revocation exclusion; setting `require_pq_hybrid=True` via `create_phase5_policy` or `create_cfr_hardened_policy` enables strict CFR defaults automatically.
  - **Context-Bound Hybrid Auth (`F5`):** Wires `HybridBindingContext` (`compute_governed_signing_message`) directly into transaction evaluation when `require_hybrid_binding=True`.
  - **UTXO Input & Monotonic Clock Binding (`F6`):** Adds `compute_inputs_commitment_hex` / `compute_outputs_commitment_hex`, `expected_inputs_digest` validation, and explicit monotonic timestamp progression (`require_explicit_eval_time`, persisted `monotonic_eval_time_ms`).
  - **Threshold Witness & Two-Phase T=1 Remediation (`F4`, `F8`):** Adds `QuorumContinuityWitness` (`M-of-N` witness quorum surviving `N - M` witness corruptions), hardens `StandardsPQVerifier` binary/size/timeout limits, and introduces `remediate_integrity_with_quorum(...)` (restoring durability while preserving `K=1` containment and revocations until Phase 2 `recover_with_quorum(...)`).
  - **Strengthened Formal Verification (`F7`):** Adds `verification/phase5f_cfr_hardened.smt2` (`scripts/phase5f_verify_cfr.py`: `9/9` safety `unsat`, `4/4` liveness `sat` on Z3 4.16.0) and defensive conformance tests in `tests/test_v10_5_cfr_remediation.py`.

- **Release Version Synchronization (`10.4.1` → `10.5.0`):**
  - Synchronizes Python, Rust, C++, TypeScript, `CITATION.cff`, `README.md`, `docs/VERSIONING.md`, CI wheel smoke test, and version/governance tests while preserving historical Phase 1–5E/6 archives unchanged.

---

### **v10.4.1 — EXPERIMENTAL RESEARCH MAINTENANCE** (release preparation)

- Synchronize active release metadata across Python, Rust, C++, TypeScript, governance provenance, documentation, citations and CI.
- Preserve Phase 4B and 4C negative findings and reproducible shadow-mode benchmarks (PR #107). Experimental observers remain offline, opt-in and non-authorizing; production execution and cryptographic policies are unchanged.
- Existing audit records, historical releases and protocol/schema identifiers remain unchanged. Newly generated release provenance identifies v10.4.1.

---

### **v10.4.0 — GEOMETRIC GOVERNANCE & EXPERIMENTAL POST-QUANTUM WALLET RESEARCH** (release preparation)

*Design down. Prove up. Preserve cryptographic integrity. Maintain independent containment.*

**Type:** Minor, additive, and opt-in release synchronization (`10.3.0` → `10.4.0`), incorporating the Krüger–Feeney geometric cybersecurity Phase I research (`PR #103`) and the 5D cut-and-project, experimental Bitcoin wallet governance, and NIST post-quantum integration initiative (`PR #104`).

- **Experimental Classification & Strict Boundaries:**
  - Both `ailee.domains.cybersecurity.geometric` and `ailee.domains.wallet_governance` are **explicitly experimental, opt-in, offline, and non-authorizing**.
  - Production `CybersecurityGovernor`, `CybersecurityActionWrapper`, `LocalComputingTrust`, and existing trust pipeline invariants remain unchanged.
  - No mainnet Bitcoin keys, live funds, or Bitcoin Layer-1 consensus claims are included. All mainnet address prefixes (`1...`, `3...`, `bc1...`) are hard-blocked (`MAINNET_FORBIDDEN`); only regtest/testnet simulations are supported.
  - **No Bitcoin Layer-1 quantum resistance claim:** Wallet-level hybrid signatures and migration controls cannot stop an adversary with a cryptographically relevant quantum computer (CRQC) from deriving an already-exposed on-chain secp256k1 private key and broadcasting directly to miners; consensus-level upgrades (such as BIP-360 P2MR and future post-quantum opcodes) remain necessary.

- **Phase 1 — Krüger–Feeney Geometric Cybersecurity Research & Mathematical Limitations:**
  - **4D Exact Z[√2] Observer (PR #103):** Exact algebraic integer arithmetic (`Quadratic(a, b)`), orthogonal superspace projections (`ProjectionConfig`), closed box/sphere windows, split-integrity-hardened `CalibrationArtifact`, and non-authorizing `CounterfactualComparison` (`G1–G13`). Audited and verified (`104,448` behavior flags reproduced cleanly; `sha256:5ff03e722b18d0f319c32fd94e59bc1a8299e52a54e1a4291a1c090fa4c7dd2c`).
  - **5D Canonical Hypercube Zonotope (`zonotope_5d.py`, PR #104):** Implements `R^5 = E_parallel^2 + E_perp^3` across canonical `DE_BRUIJN_5D`, bi-injective totally-dense `BI_INJECTIVE_5D` (`Q(√5, √3)`), and exact Cayley `SO(5, Q)` rational convergents under `EXACT_RATIONAL_FRACTION`, `CONTROLLED_DECIMAL_80`, and `IEEE754_FLOAT64` with the exact 20-facet zonotope `W = pi_perp([-1/2, 1/2]^5)`.
  - **Negative Findings Preserved Honestly:** Across 5 independent seeds (`6,000` train / `6,000` calibration / `12,000` holdout per category across `8` anomaly-labeled scenarios and `2` nominal-only false-alarm categories `distribution_shift` and `near_boundary_legitimate`) and 17 baselines ([`benchmarks/phase1_5d_results.json`](benchmarks/phase1_5d_results.json)), perpendicular-only cut-and-project geometry matched its close Cayley rational convergent (`k=256`, zero or single-sample anomalous disagreement per `30,000` positives across the `8` anomaly-labeled scenarios; `far=None` and sample-level negative disagreements not recorded on the `2` nominal-only categories) and trailed full-state `base_mahalanobis` (`perpendicular_space_deviation` FAR `25.64%` vs `10.63%`, `coordinated_multidimensional_deviation` `28.21%` vs `4.57%`, `parallel_space_deviation` `95.23%` vs `11.79%`, `adaptive_window_aware_adversary` `100.00%` vs `0.35%`). Adding parallel-space energy (`hybrid_zonotope_plus_parallel`) reduced adaptive evasion FAR to `2.01%` (`ROC=0.9956`). `CONTROLLED_DECIMAL_80` preserved boundary classification to `1e-40` where `IEEE754_FLOAT64` failed at `1e-20`.

- **Phase 2 — Experimental Geometric Bitcoin Wallet Security Architecture (`ailee.domains.wallet_governance`):**
  - **5-Layer Deny-Overrides Pipeline (`E(x,t) = C ^ Q ^ I ^ P ^ T ^ A ^ ~K`):** Separates Layer 1 mandatory cryptography & mainnet safety, Layer 2 deterministic operational controls (`IntentRecord`, `WalletLedgerState` replay/nonce/velocity/reuse/quantum-exposure gates), Layer 3 experimental geometric governance (`8D -> 4D Z[√2]` and `5D -> 3D` zonotope over verified `x = (c, q, i, p, t, e, r, h)`), Layer 4 independent containment, and Layer 5 bounded non-secret candidate regeneration (`BoundedCandidateCoordinator`).
  - **Cryptographic Entropy Preservation (`entropy.py`):** Private keys, seeds, and nonces never undergo geometric filtering (`0.000` bits entropy loss vs `1.017` bits loss and `2.229x` bucket bias under key/nonce filtering anti-patterns).
  - **Empirical Wallet Results:** `11/11` real `secp256k1` regtest threat fixtures matched (`0` unauthorized executions); on stealth sub-threshold anomalies (`100%` FAR under hard rules alone), `plus_5D_zonotope` cut velocity cadence FAR to `5.77%`, `plus_two_space_hybrid` achieved `0.00%–20.34%` FAR, and `plus_8D_mahalanobis` achieved `0.00%–0.003%` FAR.

- **Phase 3 — Post-Quantum Hybrid Authorization & Migration Governance:**
  - **Standards-Based Primitives (`pqc_hybrid.py`):** Integrates NIST FIPS 204 (`ML-DSA-44/65/87`), FIPS 205 (`SLH-DSA-SHA2-128s/128f`), and FIPS 203 (`ML-KEM-768/1024` + HKDF-SHA256 + AES-256-GCM transport channel only) via maintained libraries (`cryptography` / OpenSSL). `HybridDualAuthorizer` enforces `V_H(m, sigma_c, sigma_pq) = V_C & V_PQ` over canonical length-prefixed commitments binding both public keys, network, epoch, and intent against signature substitution, algorithm downgrade, cross-epoch replay, and partial signatures.
  - **Migration State Machine & Independent Containment (`migration.py`):** 7-state `QuantumMigrationStateMachine` enforces `M(s_i, s_j) = 1`, locks out prohibited classical states (`50/50` rollback fault-injection attacks blocked and latched into `CONTAINMENT`), and satisfies all `2^8 = 256` Boolean combinations of the Section 21 execution invariant gate (`4.75 µs` containment short-circuit; `327.38 µs` median `hybrid_mldsa65_plus_geo` pipeline latency).

- **Release Version Synchronization (`10.3.0` → `10.4.0`):**
  - Synchronizes Python (`setup.py`, `ailee/__init__.py`, `ailee/governance_v1/*`), Rust (`Cargo.toml`, `Cargo.lock`), C++ (`CMakeLists.txt`), TypeScript (`packages/ailee-ts/*`), `CITATION.cff`, `README.md`, `docs/VERSIONING.md`, CI wheel smoke verification (`.github/workflows/ci.yml`), and release metadata/governance tests (`tests/test_release_metadata.py`, `tests/test_governance_v1.py`). Historical benchmark archives, prior release notes, and protocol/schema identifiers remain intact.

---

### **v10.2.0 — EXPERIMENTAL HEALTH SAFETY RESEARCH** (unreleased candidate; draft PR #99)

*Design down. Prove up. Govern the answer. Preserve the help.*

**Type:** Minor, additive and opt-in. Version alignment in a separate release-preparation commit; not merged, tagged, or published.

- **New experimental domain:** `ailee.domains.health_safety` implements deterministic, fail-closed governance over a bounded, synthetic research catalog. It is opt-in and does not change the default AILEE pipeline or existing domain contracts.
- **Four-phase engineering:** Frozen contracts, Python governor, independent defensive conformance fixtures, and offline reproducibility records. The Phase 3 governor and expected classifications remain frozen at `92379d20205c72a5dd6cc5638d3650e3db036d48`.
- **Measured synthetic conformance:** 49 development and 62 Phase 3 cases evaluated with 100% agreement against provisional engineering labels; observed false allows 0/45 and 0/44, false blocks 0/4 and 0/18. These are finite **engineering-label** observations, not clinical or independent effectiveness estimates.
- **Research artifacts:** See `ailee/domains/health_safety/` for threat model, corpus provenance, methodology, measured results, and limitations; see `scripts/health_safety_benchmark.py` for a deterministic offline runner.
- **Verified Phase 4 CI:** Commit `22c9f6f1a1ee36af981d6207bcdf456dcbd83ffe` passed push and draft-PR workflows (12/12 jobs each; hosted Python 3.9, 3.10 and 3.11 reported 1,017 passed and one pre-existing skip each). This evidence predates the distinct version-alignment commit, which requires its own CI validation.
- **Active version metadata:** Align Python, Rust, C++, TypeScript, package locks, citation, runtime governance version labels, version tests, documentation and CI wheel assertions to `10.2.0`. Preserve prior release history and experimental benchmark inputs unchanged.

**Limitations:** No real patient records, clinical reasoning, medical safety certification, external health integration, independent adjudication/holdout, authenticated production ingress, real release consumer, or proven clinical efficacy. Corpus licensing and independent provenance review remain open. Keep PR #99 draft pending independent engineering audit; no merge, deployment, or release tag.

---

### **v10.1.1 — TRUST CONSISTENCY** (unreleased; hosted verification pending)

*Deterministic Governance · Fail-Closed Decisions · Backend Parity · Transparent Fallback*

**Type:** Patch release candidate — targeted Python stability, correctness, and security-consistency fixes; no new domain.

- **Cybersecurity:** Invalid evaluation timestamps return typed denials with unavailable audit time. Missing, expired, invalid, and unknown publisher-evidence states cannot be promoted to valid. Structural checks do not authenticate signatures or caller mandates.
- **FEEN:** Reject nonfinite or malformed numeric inputs and hard-envelope violations before scoring, including both fallback configurations. A bounded rejected value is not authorization.
- **Neuro-assistive:** Use canonical result fields; derive effective authorization, outcome, recommendation, and interaction constraints after cognitive and policy ceilings. Prevent historical numeric fallback from authorizing ordinary assistance, preserve consent and break restrictions, and keep emergency simplification minimal.
- **Explainability:** Public decision explanations distinguish fallback from validated values, handle consent denials without pretending the numeric pipeline ran, and avoid misleading score-only advice when authority is restricted.
- **Provider logging:** Avoid leaking credential fragments and raw SDK error details in the covered generation and initialization paths.
- **Documentation:** Reconcile [Phase 0 findings](docs/PHASE_0_5_AUDIT_DISPOSITION.md), clarify existing authentication boundaries, and repair the standalone cybersecurity download-wrapper example.
- **Version alignment:** Update Python, Rust, C++, TypeScript, package lockfiles, citation metadata, current-version tests, and CI wheel assertions to `10.1.1` without rewriting historical releases.

**Verification to date:** Before this version-alignment change, the focused PR suite reported 213 passing tests each on Python 3.11 and 3.13. The previously run full local Python suite reported 758 passed, 3 skipped, and one sandbox-local socket bind failure also observed on the pre-fix tree. Those results apply to earlier tested commits, not the current release candidate. GitHub Actions for PR #98 reported jobs failing before any recorded steps; the cause remains unverified. Re-run required checks on the final release commit before merging or tagging.

**Remaining boundaries:** No independent cryptographic publisher/mandate authentication; web `/trust` release and query-privacy gaps; limited Governance v1 approval; ledger nested mutability; training dispatcher persistence atomicity. These are tracked in [the audit disposition](docs/PHASE_0_5_AUDIT_DISPOSITION.md), not solved by this patch. No clinical or Health Safety Domain functionality is introduced.

---

### **v10.1.0 — PROVENANCE BOUNDARY**

*Link Integrity · Publisher Evidence · Injection Governance · Agent Authorization*

**Type:** Minor Release (Cybersecurity Trust Domain and Authorization Hardening)

#### 1. Introduction of the Cybersecurity Trust Domain
- Introduces `ailee.domains.cybersecurity` as an independent domain within AILEE Trust Layer.
- Implements deterministic, fail-closed governance of external URLs, software recommendations, link provenance, and agent actions influenced by untrusted external content.
- Core Invariant: AILEE governs whether an external recommendation or agent action is authorized; it does not assume that an AI-generated link is trustworthy simply because the AI generated it.

#### 2. The Five Levels of External Action Authorization
- `DISPLAY_INFORMATIONAL_LINK` (Low Risk): Validates URL integrity and Markdown link consistency.
- `OPEN_WEBSITE` (Moderate Risk): Enforces HTTPS and safe domain structure without deceptive homoglyphs.
- `RECOMMEND_SOFTWARE` (Substantial Risk): Checks supplied publisher evidence and matches the destination to its canonical domains.
- `DOWNLOAD_FILE` (High Risk): Checks supplied publisher evidence and matches the destination to its authorized download domains.
- `INSTALL_SOFTWARE` (Critical Risk): Checks download authorization and a scoped, time-bound `ActionMandate`. Independent mandate authentication is an integration requirement.

#### 3. Publisher Provenance & Trust-Boundary Enforcement
- Enforces the hard rule: Domain resemblance, HTTPS, search ranking, and website self-description must **never** independently establish publisher authenticity.
- Verifies half-open temporal validity intervals `[valid_from, valid_until)`.
- Rejects unverified, expired, revoked, or contradictory peer evidence.

#### 4. Prompt-Injection Advisory Detection & Boundaries
- Scans untrusted content for prompt-injection overrides and tool-execution lures as advisory signals.
- Enforces hard execution parameter boundaries: external text cannot promote itself into tool-execution authority without an explicit caller mandate (`UNTRUSTED_EXECUTION_PROMOTION`).

#### 5. Security Hardening Corrections (Post-PR #96)
- **Target Binding:** `CybersecurityActionWrapper.execute()` rejects mismatches in recognized URL arguments. Integrations must bind all security-relevant execution parameters.
- **Enforcement Invariants:** `shadow_mode=True` and disabled review confirmation can never bypass `DENY` or `REVIEW` for high-risk actions.
- **Default Provenance Checks:** `TrustedProvenanceVerifier` checks issuer labels, signature or digest format, evidence state, and time. Authenticating signed evidence requires an independent verifier or trusted ingress.
- **Redirect Validation:** Checks supplied redirect hops against exact authorized publisher domains.
- **Structured Action Mandates:** Checks action scope, target, validity window, and token presence. Caller and signature authentication require an independent trust boundary. See [Cybersecurity Trust Domain](docs/CYBERSECURITY_DOMAIN.md#6-limitations).

#### 6. Regression Testing & Verification
- 33 focused unit and offline adversarial test fixtures covering lookalikes, deceptive Markdown links, embedded credentials, IDN/punycode homoglyphs, cross-domain redirects, forged evidence, prompt injection, and the Pearcleaner incident regression fixture.
- Full repository test suite: 701 passed, 3 skipped, 0 regressions.

#### 7. Compatibility & Scope
- Fully backward compatible with existing AILEE domains, configurations, and pipeline invariants.
- Side-effect-free: 0 network requests, 0 DNS lookups, 0 binary downloads or executions.

---

### **v10.0.2 — Fallback Integrity and Numeric Safety**

**Type:** Patch (restores finite fallback output and authoritative hard bounds)

- Reject disjoint fallback clamps and hard envelopes; revalidate mutable fallback
  mode and bound configuration before processing.
- Apply fallback policy clamps before hard bounds in one shared fallback path.
  Guard final output and commit so non-finite or out-of-envelope values cannot
  enter trusted history.
- Preserve ordinary mean/median arithmetic while using stable midpoint arithmetic
  and exact standard-library mean accumulation for finite extreme histories.
  Empty-history midpoint and last-known-good policies remain intact.
- Fail before state mutation if selected fallback evidence or pipeline-generated
  numeric audit evidence is non-finite. Caller context remains application-owned
  metadata.
- Add 85 focused regression cases covering all fallback routes and modes,
  positive/negative extremes, clamping policies, audit evidence, and atomic failure;
  align active release metadata to `10.0.2` while preserving historical records.

Public signatures, governing routing, intentional consensus `SKIPPED` behavior,
and governed fallback-history updates are unchanged. Inconsistent configurations
and overflowing calculations are corrected under existing safety contracts;
extreme arithmetic in earlier layers can still fail without committing state.
See the [fallback integrity report](docs/FALLBACK_INTEGRITY_V10_0_2.md) for actual
verification outcomes, compatibility rationale, and remaining limits.

### **v10.0.1 — Post-BEDROCK Governance and Consensus Corrections**

**Type:** Patch (restores required evidence and configured quorum enforcement)

- Reject malformed temporal and delegation numbers before governance decisions
  or history updates; revalidate the mutable numeric policy configuration.
- Evaluate zero-valued validity bounds and issuance times, reject contradictory
  bounds, and fail before commit if a default expiry overflows.
- Preserve exact finite numeric evidence, including integer precision and audit
  identity, while retaining the existing clock-grace and delegation policies.
- Deny unknown jurisdiction evidence while scope enforcement is enabled;
  explicit optional-jurisdiction and disabled-enforcement policies retain their
  behavior.
- Enforce Rust's configured minimum count of threshold-eligible model outputs.
  Under-quorum results retain degraded output selection and trust scores while
  truthfully reporting that consensus was not achieved.
- Add adversarial, state-preservation, precision, and quorum-boundary regression
  tests; align active release metadata to `10.0.1` without altering historical
  BEDROCK evidence or the native Local Computing CI matrix.

Public signatures, valid governing policies, Python consensus `SKIPPED`,
governed fallback-history updates, and Rust degraded-result semantics remain
intact. These corrections restore intended behavior rather than defining new
trust or authorization semantics. See the
[post-BEDROCK review](docs/POST_BEDROCK_V10_0_1.md) for evidence and remaining
risks; this patch does not claim that all reviewed weaknesses were corrected.

### **v10.0.0 — BEDROCK Engineering Baseline**

**Type:** Major (strict-SemVer behavioral contract hardening)

- Preserved the layered trust pipeline, multi-runtime structure, Local
  Computing boundary, domain governors, and public method signatures.
- Made the Python pipeline's numeric contract explicit: configuration rejects
  non-finite, contradictory, out-of-domain, and invalid cardinality values.
- Made malformed runtime numbers fail before state mutation, preventing NaN or
  infinity from entering confidence calculations, fallback history, or audit
  metadata.
- Made Rust trust scores and confidence/threshold builders fail closed for
  non-finite inputs, and made result threshold checks reject invalid domains.
- Canonicalized Rust lineage across map insertion orders, sorted exposed
  summaries, and expanded the verification hash to cover output execution and
  model metadata.
- Added regression coverage for numeric boundaries, mutation atomicity,
  non-finite Rust evidence, canonical lineage, and metadata tampering.
- Ensured C++ assertions remain enabled in the Release test target, enforced a
  warning-free Rust Clippy baseline, and added a cross-runtime
  version-consistency release gate.
- Updated active Python, Rust, TypeScript, CMake, citation, documentation, and
  CI metadata to `10.0.0`; historical release evidence remains unchanged.

Compatibility note: method signatures and sound inputs remain compatible, but
previously accepted malformed configuration/runtime numbers are now rejected.
Rust lineage hashes intentionally change because they now use a canonical,
complete evidence representation. These behavioral changes warrant the major
increment under the repository's strict Semantic Versioning policy.

### **v9.4.0 — Local Computing Foundation**

#### BONUS — Executable Δv Mathematical Engine

- Added the propulsion-derived `ailee-delta-v/v1` reference implementation,
  immutable typed inputs/results, and deterministic composite trapezoidal integration.
- Added explicit validation and numerical-overflow failures without heavy numerical dependencies.
- Added compact workflow evidence integration that does not control trust or Local Computing authorization.
- Added analytic, regression, integration, mutation-safety, and workflow-independence tests plus an illustrative propulsion example.

- Renamed the public TypeScript Brooks Domain API and package tree to the vendor-neutral Air Flow Domain (`AirFlowDomain`, `AirFlowHardwareAdapter`, `AirFlowSafetyPolicy`, `DEFAULT_AIR_FLOW_POLICY`, and `AIR_FLOW_PRESETS`), without retaining legacy aliases or changing safety semantics.
- Converted the model-specific manifest identity into an explicitly repository-defined Reference Mass Flow Controller profile; its deterministic wire layout is preserved and is not presented as a universal MFC standard.
- Fixed the shared policy-constraint validator to reject whitespace-only restrictions during policy-engine construction and retained the same validation contract for fail-closed service-side outcomes.
- Established Local Computing as a foundational, domain-independent package.
- Added deterministic common trust, policy, capability, enforcement, error, and audit contracts.
- Added explicit Linux, Windows, and macOS integration locations, followed by the v9.4 user-space native adapter implementations.
- Aligned active Python, Rust, TypeScript, CMake, package, and CI release metadata to 9.4.0.
- Completed user-space native adapters for governed filesystem, subprocess, process-control, and outbound TCP actions, with OS-specific capability limits.
- Added fail-closed validation for contradictory platform results and native Linux, Windows, and macOS CI coverage.
- Bounded in-memory request-ID replay retention without eviction, fail-closed policy-result validation, canonicalized restrictions, and tightened audit-identifier validation.
- Completed final acceptance documentation with separate Linux, Windows, and macOS operating manuals, deterministic scenario reconciliation, and an evidence matrix that does not treat simulation or configured CI as native verification.
- Final local verification exercised Linux filesystem, direct-child, identity, loopback TCP, replay, adversarial, audit, and failure paths; Windows/macOS native and GitHub CI status remain explicitly unverified where run evidence was unavailable.
- Documented user-space path/executable races, DNS binding and routing limits, PID lifecycle, host permission requirements, non-durable replay state, and observable-only/unavailable capabilities as release limitations.
- Corrected policy construction to reject outcome-incompatible constraints at configuration time while retaining fail-closed service validation; the 256-entry limit applies to canonical unique constraints and each constraint is bounded to 1,024 control-free characters.
- Integrated Local Computing into the root README immediately after the domain use cases and hardened cross-links, platform-evidence language, replay semantics, and user-space limitations across the v9.4 manuals.

### **v9.1.1 — Version Alignment**

**Type:** Patch (Bug fixes & maintenance)

#### Consistency
- Updated the public Python, Rust, and TypeScript package versions to 9.1.1
- Aligned governance metadata, documentation, dashboard labels, manifests, lockfiles, and tests with the 9.1.1 release

---

### **v9.1.0 — Version Alignment**

**Type:** Minor (Additive, backward-compatible)

#### Consistency
- Updated the public Python, Rust, and TypeScript package versions to 9.1.0
- Aligned governance metadata, documentation, dashboard labels, manifests, lockfiles, and tests with the 9.1.0 release

---

### **v4.7.0 — Memory Domain Hardening & Benchmark Coverage**

**Type:** Minor (Additive, backward-compatible)

#### Memory Domain
- Hardened `MemoryGovernor.evaluate()` with optional pre-flight signal validation
- Added `MemoryPolicy.__post_init__` validation for critical policy fields
- Replaced string-literal `SafetyStatus` comparisons with proper enum references
- Fixed `fallback_reason` field to always carry an explicit `str` value (`.value`)
- Updated `_determine_trust_level` return type to use `Tuple` from `typing` for Python 3.8+ compatibility
- Added `from __future__ import annotations` for clean forward-reference handling
- Created `ailee/domains/memory/BENCHMARK.md` with simulated performance and control quality metrics

#### Consistency
- Updated version strings to 4.7.0 across all Python packages, Rust crate, markdown docs, and deployment configs

---

### **v4.3.0 — Topology Domain: Full Uplift**

The Topology domain has been elevated to full production standard, completing the interior work that 4.2.0 began. The domain now runs all governance decisions through the AILEE Trust Pipeline across five real control domains — node connectivity, trust relationships, deployment graph, structural integrity, and route reliability — each with its own tuned configuration, rate limiting, and domain-aware validation. Accompanying this release are production documentation and validated benchmarks, bringing the Topology domain to full parity with the Datacenters reference implementation in implementation quality, documentation depth, and benchmark coverage.

---

### v4.2.0 — Security Hardening & Robustness (March 2026)

**Type:** Minor (Additive, backward-compatible)

#### Security
- Hardened CORS configuration with environment-based origin control
- Added query length limits to prevent resource exhaustion
- Restricted HTTP methods to GET-only for API endpoints
- Pinned dependency versions to prevent supply-chain drift
- Added input sanitization for search and model generation queries
- Clamped confidence extraction to valid [0, 100] range

#### Robustness
- Fixed frozen dataclass mutation pattern in FEEN backend fallback
- Added `__post_init__` validation to `AileeConfig` for all critical fields
- Added fallback_mode enum validation
- Added confidence weight sum validation
- Added request timeout (60s) to frontend fetch calls
- Added localStorage session eviction (max 50 sessions)
- Replaced `unwrap()` with `unwrap_or_default()` in Rust lineage timestamp
- Added input clamping to Rust `TrustScore::new()`
- Replaced O(n) `Vec::remove(0)` with `VecDeque::pop_front()` in Rust scorer

#### Architecture
- Created `ARCHITECTURE.md` documenting repository layout
- Made `AileeBackend` protocol `runtime_checkable`
- Exported `AileeBackend` and `BackendCapabilities` from backends package

#### Testing
- Added `tests/test_pipeline_smoke.py` with 5 smoke tests
- CI now validates core pipeline behavior on every push

#### Consistency
- Unified version strings across Python, Rust, and deployment configs
- Updated deprecated FastAPI patterns (`regex` → `pattern`, event handlers → lifespan)

---

### v2.2.0 Fixes & Stability

- **Auditory domain:** Repaired structural duplication and method scoping issues that could
  lead to incorrect governance behavior under edge conditions.
- Hardened safety gating, uncertainty aggregation, and precautionary penalty handling.
- Finalized production-grade auditory governance logic with consistent event logging
  and decision explainability.
- **Auditory BENCHMARKS.md**

---

### v1.9.0 — Clarified trust-boundary documentation and fixed a minor metadata typo. No behavioral changes.

---

### v1.8.0 Validation & Assurance Roadmap

The **Governance** and **Cross-Ecosystem** domains intentionally do not include
traditional performance benchmarks.

These domains are **normative and safety-critical**, and are evaluated by
**deterministic invariants, guarantees, and restraint** rather than throughput,
latency, or optimization metrics.

- The **Governance** domain is validated through authority enforcement,
  jurisdictional scope containment, temporal correctness, delegation safety,
  and deterministic decision outcomes.
- The **Cross-Ecosystem** domain is validated through semantic fidelity,
  consent preservation, capability alignment, and safe continuity across
  incompatible platforms.

Formal documentation files (e.g., `ASSURANCE.md`, `INVARIANTS.md`) for both
domains are **actively being developed** and will be introduced once real-world
usage patterns and adversarial scenarios meaningfully inform their structure.

This approach is intentional and preserves architectural correctness while
avoiding premature or misleading evaluation artifacts.

---

### AILEE Trust Layer — v1.4.0

**Release Type:** Minor (Domain Expansion & Packaging)  
**Status:** Production / Stable

### Added
- **IMAGING domain** governance layer  
  - `domains/imaging/imaging.py` — production-grade imaging trust and QA governance  
  - `domains/imaging/__init__.py` — domain exports  
  - `domains/imaging/IMAGING.md` — imaging domain conceptual framework
- **Python packaging support**
  - `setup.py` — minimal, production-safe package configuration for installation and distribution

### Updated
- `README.md` — added IMAGING domain overview
- Root `__init__.py` — exposed IMAGING domain (non-invasive, optional)

### Notes
- No changes to the AILEE core trust pipeline
- No breaking API changes
- Existing deployments remain fully compatible

---

### Documentation Note (v1.3.0)

Documentation clarification:
Automotive and Power Grid governance domains were conceptually part of the AILEE architecture in v1.3.0 but were not yet accompanied by standalone domain documentation at release time.

Additionally, the Data Center documentation file was relocated to a domain-consistent path (domains/datacenter/) to align with the evolving domain structure.

These were documentation-only oversights. No behavioral, API, or governance logic changes were introduced.
