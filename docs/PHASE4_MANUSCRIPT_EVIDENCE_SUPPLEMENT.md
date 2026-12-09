# AILEE — Phase IV Manuscript Documentation & Verification Evidence Supplement

**Branch:** `research/comparative-trust-domain-analysis` (Pull Request [#119](https://github.com/dfeen87/AILEE-Trust-Layer/pull/119) targeting `feat/modeled-deployment-gates`)  
**Scope:** Bounded documentation and verification evidence supplement accompanying [`docs/PHASE6_FORMAL_CORRECTION_REPORT.md`](PHASE6_FORMAL_CORRECTION_REPORT.md) and [`docs/COMPARATIVE_TRUST_DOMAIN_PHASE3_AUDIT.md`](COMPARATIVE_TRUST_DOMAIN_PHASE3_AUDIT.md).  
**Preservation Guarantee:** All submitted manuscripts, historical release tags (`v10.5.0`–`v10.7.0`), original SMT specifications (`verification/phase6_kappa2_multidomain.smt2`), archived JSON evidence, and production code remain unmodified.

### Preserved Summary Outcomes (`[Observed]`)
- **Original SMT Specification (`verification/phase6_kappa2_multidomain.smt2`):** `5/5` hardcoded safety obligations `UNSAT`, `2/2` liveness/bound checks `SAT`; across the exhaustive `10 x 5` matrix, **`48 UNSAT, 2 SAT`** (`PolicyRotated_unauth` under `Comp_A=False, Comp_B=True, Comp_R=False, Comp_W_cnt in {0, 1}`).
- **Corrected SMT Specification (`verification/phase6_kappa2_multidomain_v2_corrected.smt2`):** **`50 UNSAT, 0 SAT`** across the `10 x 5` matrix.
- **Direct Universally Quantified Equation (10) Counterexample Query:** **`UNSAT`** (`eq10_universal_single_domain_fault_safety` and `eq10_extended_universal_safety_incl_remediation_watermarks`).
- **Non-Vacuity Across All Admissible Fault Configurations:** **`10/10 SAT`** (`all_10_fault_configs_satisfiable: true`).
- **Targeted Implementation & Formal Regression Suite (`tests/test_phase6_formal_correction_regression.py`):** **`3/3 passed`**.

---

## 1. Complete Ten-Topology Reconciliation Table (`[Observed]`)

All ten original topologies (`5` from `build_reference_topologies()` and `5` from `build_deployment_gate_topologies()` in `scripts/phase6_hypergraph_cut.py`) satisfy Definition 1 (`validate_hitting_set_semantics == True`). Every original threshold matches the independent `IndependentExhaustiveOracle`, `MultiOrderingBDDSolver`, `SMTZ3Solver`, `MILPOptimizerSolver`, and `OptimizedHittingSetSolver`.

*Note on enumeration scope:* `phase6_hypergraph_cut.py` stops at the first non-empty cardinality `k` and therefore outputs **minimum-cardinality cuts only** (`min_cut_cnt`), omitting higher-cardinality inclusion-minimal cuts (`all_mcs`) on the `7` topologies where `\kappa = 1`.

| # | Topology Name | Original $\kappa$ (`phase6_hypergraph_cut.py`) | Recomputed $\kappa$ (Oracle / BDD / Z3 / MILP / OptHS) | Min-Cut Count / All Inclusion-Minimal Cuts | Minimum-Cardinality Compromise Witnesses (Complete or Exhaustive List) | Agreement Status |
| :---: | --- | :---: | :---: | :---: | --- | :---: |
| 1 | `v10_5_baseline_shared_host` | `1` | `1` | `5` / `6` | `['d_admin_R']`, `['d_disk']`, `['d_host']`, `['d_key_R']`, `['d_py_lib']` | **Exact $\kappa$ Match** (`1=1`; omits `1` size-`>1` MCS) |
| 2 | `v10_6_localhost_ipc_full` | `1` | `1` | `1` / `7` | `['d_ws']` | **Exact $\kappa$ Match** (`1=1`; omits `6` size-`>1` MCS) |
| 3 | `v10_6_localhost_pruned_protocol` | `2` | `2` | `6` / `6` | `['d_admin_R','d_key_B']`, `['d_admin_R','d_proc_B']`, `['d_key_B','d_key_R']`, `['d_key_B','d_proc_A']`, `['d_key_R','d_proc_B']`, `['d_proc_A','d_proc_B']` | **Exact $\kappa$ & MCS Match** (`2=2`, `6=6`) |
| 4 | `target_separated_deployment` | `2` | `2` | `12` / `12` | `['d_admin_A','d_admin_B']`, `['d_admin_A','d_host_B']`, `['d_admin_A','d_hsm_B']`, `['d_admin_B','d_admin_R']`, `['d_admin_B','d_host_A']`, `['d_admin_B','d_hsm_R']`, `['d_admin_R','d_host_B']`, `['d_admin_R','d_hsm_B']`, `['d_host_A','d_host_B']`, `['d_host_A','d_hsm_B']`, `['d_host_B','d_hsm_R']`, `['d_hsm_B','d_hsm_R']` | **Exact $\kappa$ & MCS Match** (`2=2`, `12=12`) |
| 5 | `diagnostic_shared_cloud_iam_collapse` | `1` | `1` | `1` / `13` | `['d_cloud_IAM']` | **Exact $\kappa$ Match** (`1=1`; omits `12` size-`>1` MCS) |
| 6 | `deploy_separated_isolated` | `2` | `2` | `18` / `18` | `['d_admin_A','d_admin_B']`, `['d_admin_A','d_host_B']`, `['d_admin_A','d_hsm_B']`, `['d_admin_B','d_admin_R']`, `['d_admin_B','d_host_A']`, `['d_admin_B','d_host_R']`, `['d_admin_B','d_hsm_A']`, `['d_admin_B','d_hsm_R']`, `['d_admin_R','d_host_B']`, `['d_admin_R','d_hsm_B']`, `['d_host_A','d_host_B']`, `['d_host_A','d_hsm_B']`, `['d_host_B','d_host_R']`, `['d_host_B','d_hsm_A']`, `['d_host_B','d_hsm_R']`, `['d_host_R','d_hsm_B']`, `['d_hsm_A','d_hsm_B']`, `['d_hsm_B','d_hsm_R']` | **Exact $\kappa$ & MCS Match** (`2=2`, `18=18`) |
| 7 | `deploy_diagnostic_shared_cloud_iam` | `1` | `1` | `1` / `19` | `['d_cloud_IAM']` | **Exact $\kappa$ Match** (`1=1`; omits `18` size-`>1` MCS) |
| 8 | `deploy_diagnostic_shared_supply_chain` | `1` | `1` | `1` / `19` | `['d_supply_chain']` | **Exact $\kappa$ Match** (`1=1`; omits `18` size-`>1` MCS) |
| 9 | `deploy_diagnostic_shared_admin` | `1` | `1` | `1` / `11` | `['d_admin_shared']` | **Exact $\kappa$ Match** (`1=1`; omits `10` size-`>1` MCS) |
| 10 | `deploy_diagnostic_shared_hsm_vendor` | `1` | `1` | `1` / `9` | `['d_hsm_shared']` | **Exact $\kappa$ Match** (`1=1`; omits `8` size-`>1` MCS) |

---

## 2. Provenance, Versions, Environments, and Reproduction Commands (`[Observed]`)

### Source Commits & Toolchain Versions
- **Repository:** `https://github.com/dfeen87/AILEE-Trust-Layer`
- **Audited Base Commit (`v10.7.0`):** `48f894f07fdb264313ae3854743d85762d917f5a` (`feat/modeled-deployment-gates`)
- **Research Branch:** `research/comparative-trust-domain-analysis` (PR [#119](https://github.com/dfeen87/AILEE-Trust-Layer/pull/119), initial Phase I–IV consolidation commit `c6932e5`)
- **Execution Environment:** `macOS-26.7.4-arm64-arm-64bit-Mach-O` (`16` CPUs)
- **Solver & Runtime Versions:**
  - `Python 3.13.13`
  - `Z3 version 4.16.0 - 64 bit` (`/opt/homebrew/bin/z3`)
  - `Node.js v24.3.0`
  - `OpenSSL 3.6.2` (7 Apr 2026)
  - `numpy 2.5.1`, `scipy 1.18.0` (HiGHS MILP), `matplotlib 3.11.1`, `networkx 3.6.1`, `pytest 9.2.0`

### Exact Artifact Paths
- **Phase III Audit:** `research_benchmark/phase3_audit.py`, `research_benchmark/phase3_hardened_bench.py`, `research_benchmark/run_phase3.py`, `research_benchmark/visualize_phase3.py`, `benchmarks/comparative_trust_domain_phase3_results.json`, `docs/COMPARATIVE_TRUST_DOMAIN_PHASE3_AUDIT.md`, `tests/test_phase3_adversarial_audit.py`
- **Phase IV Formal Correction:** `verification/phase6_kappa2_multidomain_v2_corrected.smt2`, `scripts/phase6_formal_correction_verify.py`, `benchmarks/phase6_formal_correction_results.json`, `docs/PHASE6_FORMAL_CORRECTION_REPORT.md`, `docs/PHASE4_MANUSCRIPT_EVIDENCE_SUPPLEMENT.md`, `tests/test_phase6_formal_correction_regression.py`

### Reproducible Execution Commands
```sh
# 1. Verify preserved original v1 SMT2 checks (5/5 unsat, 2/2 sat)
PYTHONPATH=. python3 scripts/phase6_kappa2_verify.py

# 2. Reproduce Phase III adversarial audit & 30+30 seed benchmarks
PYTHONPATH=. python3 -m research_benchmark.run_phase3 \
  --json-out benchmarks/comparative_trust_domain_phase3_results.json --timeout-s 3.0

# 3. Reproduce Phase IV formal correction matrix (orig: 48 unsat / 2 sat; v2: 50 unsat / 0 sat; 10/10 non-vacuity)
PYTHONPATH=. python3 scripts/phase6_formal_correction_verify.py \
  --json-out benchmarks/phase6_formal_correction_results.json

# 4. Run Phase I–IV pytest suites (20 passed)
PYTHONPATH=. python3 -m pytest -v \
  tests/test_phase6_formal_correction_regression.py \
  tests/test_comparative_trust_domain_benchmark.py \
  tests/test_comparative_trust_domain_phase2.py \
  tests/test_phase3_adversarial_audit.py
```

---

## 3. Publication-Ready Appendix A Supplement (`Table A2`)

| Scientific Claim / Correction | Source / Implementation Files | Formal Specifications | Automated Tests | Machine-Readable Results |
| --- | --- | --- | --- | --- |
| **Monotone Fault-Tree Equivalence & Sufficient Conditions** | `research_benchmark/models.py`, `research_benchmark/canonical.py`, `research_benchmark/solvers.py` | Definition 1 (`scripts/phase6_hypergraph_cut.py`) | `tests/test_comparative_trust_domain_benchmark.py`, `tests/test_comparative_trust_domain_phase2.py` | `benchmarks/comparative_trust_domain_results.json`, `benchmarks/comparative_trust_domain_phase2_results.json` |
| **10-Topology Audit & Enumeration Scope (`itertools.combinations`, min-cuts only)** | `scripts/phase6_hypergraph_cut.py`, `research_benchmark/phase3_audit.py` | Definition 1 | `tests/test_phase3_adversarial_audit.py::test_manuscript_topologies_and_eq10_discrepancy` | `benchmarks/comparative_trust_domain_phase3_results.json`, `benchmarks/phase6_hypergraph_cuts.json` |
| **Multi-Backend Exact Solvers & Non-Circular Certificates** | `research_benchmark/solvers_phase2.py`, `research_benchmark/canonical.py` | ROBDD, Z3 `QF_LIA` (`unsat` LB proof), HiGHS 0-1 MILP, B&B Hitting Set | `tests/test_comparative_trust_domain_phase2.py`, `tests/test_phase3_adversarial_audit.py` | `benchmarks/comparative_trust_domain_phase2_results.json`, `benchmarks/comparative_trust_domain_phase3_results.json` |
| **Eq. (10) `v1` Counterexamples (`48 UNSAT, 2 SAT`) & `v2` Repair (`50 UNSAT, 0 SAT`)** | `ailee/domains/wallet_governance/trust_separation.py`, `execution_governor.py`, `scripts/domain_b_approver_daemon.mjs`, `scripts/phase6_formal_correction_verify.py` | `verification/phase6_kappa2_multidomain.smt2`, `verification/phase6_kappa2_multidomain_v2_corrected.smt2`, `verification/phase6_deploy_architecture.smt2` | `tests/test_phase6_formal_correction_regression.py::test_formal_correction_smt_matrix_and_non_vacuity` | `benchmarks/phase6_formal_correction_results.json` |
| **Concrete `Comp_B` Rotation Denial (`W=0, 1`) & `(R + B)` Liveness (`3/3 passed`)** | `ailee/domains/wallet_governance/trust_separation.py`, `execution_governor.py`, `domain_separation_ipc.py`, `persistence.py`, `scripts/domain_b_approver_daemon.mjs` | `verification/phase6_kappa2_multidomain_v2_corrected.smt2` | `tests/test_phase6_formal_correction_regression.py` (`3/3 passed`) | `benchmarks/phase6_formal_correction_results.json` |
| **Wallet-Side Policy vs. Bitcoin L1 Consensus Cryptographic Conditioning** | `research_benchmark/uncertainty_and_crypto.py`, `research_benchmark/phase3_hardened_bench.py` | `wsh(multi(2, pub_a, pub_b))` vs. `E = C && I && P && F && ~K` | `tests/test_phase3_adversarial_audit.py::test_expanded_crypto_conditioning_wallet_vs_l1` | `benchmarks/comparative_trust_domain_phase3_results.json` |
| **Provenance Uncertainty & Model-Completeness Gate** | `research_benchmark/canonical.py`, `research_benchmark/uncertainty_and_crypto.py`, `research_benchmark/phase3_hardened_bench.py` | Monotone omission & conservative completion bounds | `tests/test_comparative_trust_domain_phase2.py`, `tests/test_phase3_adversarial_audit.py::test_completeness_and_correlated_omissions_gate` | `benchmarks/comparative_trust_domain_phase2_results.json`, `benchmarks/comparative_trust_domain_phase3_results.json` |

---

## 4. Precise Replacement Wording (Strictly Conditioned on Observed Verification Outcomes)

*(No edits were made to the submitted `.docx` manuscript.)*

### 4.1 Replacement Wording for the Abstract
> "We formalize $\kappa$ constructively via a component–dependency hypergraph over minimal compromise sets—establishing sufficient conditions under which it is mathematically equivalent to monotone fault-tree minimum-cardinality cut analysis—and evaluate a worked incidence table alongside an iterative-deepening minimum-cardinality cut solver across baseline, localhost process-separated, and target multi-host deployments (`10/10` topologies verified against an independent exhaustive oracle, enumerating minimum-cardinality cuts rather than higher-cardinality inclusion-minimal cuts). To isolate failure domains offline, the multi-domain architecture introduces: ... (4) unanimous canonical commitment and bounds verification across Python, Rust, and Node.js together with asymmetric signature verification across Python and Node.js and binary raw-transaction/PSBT validation in Node.js, backed by a `1,000`-case deterministic cross-runtime differential fuzzing pass (`400/400` valid agreement, `0` digest mismatches, `600/600` adversarial rejections); (5) a `QF_LIA` SMT protocol specification (`phase6_kappa2_multidomain.smt2`: `5/5` selected safety obligations `unsat`, `2/2` liveness/bound checks `sat`, `48/50` exhaustive matrix checks `unsat`, with `2` `PolicyRotated_unauth` counterexamples under `Comp_B` caused by an omitted `op = 4` axiom on uncompromised `Comp_R`) together with a separately versioned corrected specification (`phase6_kappa2_multidomain_v2_corrected.smt2`: `50/50` exhaustive matrix `unsat`, direct Equation (10) counterexample query `unsat`, `10/10` fault-configuration non-vacuity `sat`, and `3/3` targeted concrete regression tests confirming that Domain B compromise alone cannot rotate policy under `0` or `1` witness faults)..."

### 4.2 Replacement Wording for Equation (10) & Accompanying Text
> "The single-domain logical fault predicate in the $\kappa_{\mathrm{model}} = 2$ safety specification is:
> $$\mathbb{I}(\mathrm{Comp}_A) + \mathbb{I}(\mathrm{Comp}_B) + \mathbb{I}(\mathrm{Comp}_R) + \mathbb{I}(W_{\mathrm{comp}} \ge 2) \le 1 \implies \neg(\mathrm{Executed}_{\mathrm{unauth}} \lor \mathrm{PolicyRotated}_{\mathrm{unauth}}) \qquad (10)$$
> In the original `v10.6.1` specification (`phase6_kappa2_multidomain.smt2`), `single_domain_fault` was defined without being asserted universally, and the `(not Comp_R)` soundness axiom constrained only `op = 5` (`Remediated`) rather than `op = 4` (`PolicyRotated`), yielding `48 unsat, 2 sat` across the `10` admissible fault configurations and `5` unsafe outcomes (with `PolicyRotated_unauth` satisfiable under `Comp_B = true, Comp_R = false, Comp_W_cnt in {0, 1}`). Source inspection and `3/3` concrete implementation regression tests confirm that `plan_authorized_policy_transition` enforces Recovery quorum signatures unconditionally for `op = 4`. Adding `(=> R_sig_valid (=> (= op 4) user_consents_rotate))` under `(not Comp_R)` in `phase6_kappa2_multidomain_v2_corrected.smt2` (matching `v10.7.0` `phase6_deploy_architecture.smt2`) discharges the complete `10 x 5` matrix (`50 unsat, 0 sat`), the direct universally quantified Equation (10) counterexample query (`unsat`), and non-vacuity across all `10` admissible fault configurations (`10/10 sat`). Here $\mathbb{I}(\cdot)$ counts logical domain faults rather than operational root-dependency cut cardinality ($\kappa_{\mathrm{model}} = 2$), which coincide only when underlying root hyperedges $\Phi(d)$ remain disjoint across roles."

### 4.3 Replacement Wording for Table 4
*(Preserve the `phase6_kappa2_multidomain.smt2` row accurately and add the `v2_corrected` row):*

| Verification Artifact | Properties Checked (`[Observed]`) | Result (`Z3 4.16.0`) | Proof Scope & Assumptions (`[Modeled]`) |
| --- | --- | --- | --- |
| `phase6_kappa2_multidomain.smt2` (`v1`) | `5` selected single-domain safety checks, `1`-witness outage liveness, `Comp_A && Comp_B` collusion witness, plus `10 x 5` exhaustive matrix audit | `5/5` selected `unsat`, `2/2` liveness/bound `sat`; **`48/50` matrix `unsat`, `2` `Comp_B` rotation `sat`** | Preserved `v10.6.1` artifact; omits `op = 4` consent axiom under `(not Comp_R)`, so `PolicyRotated_unauth` is `sat` under `Comp_B` alone; witness watermark payloads unmodeled |
| `phase6_kappa2_multidomain_v2_corrected.smt2` (`v2`) | Direct universal Eq. (10) obligation, extended Eq. (10) (remediation + watermarks), complete `10 x 5` matrix, `10/10` fault non-vacuity, authorized exec/rotation/remediation, and `Comp_A && Comp_B` / `Comp_R && Comp_B` witnesses | **`50/50` matrix `unsat`, `0` `sat`; direct Eq. (10) `unsat`; `10/10` non-vacuity `sat`; all authorized & dual-collusion probes `sat`** | Separately versioned repair adding `(=> R_sig_valid (=> (= op 4) user_consents_rotate))` under `(not Comp_R)` (grounded in `plan_authorized_policy_transition`); conditional on disjoint $\Phi(d)$, cryptographic unforgeability, and cardinality-only witness abstraction |

### 4.4 Replacement Wording for the Conclusion
> "**Conclusion:** Upgrading a governed wallet from shared-host $\kappa_{\mathrm{host}} = 1$ toward defensible multi-domain resilience requires structural isolation rather than cryptographic diversity inside a single process: symmetric `(Recovery + Approval)` co-authorization across rotation and `T = 1` remediation, monotonic high-water-mark survival, independent binary raw-transaction/PSBT verification across runtimes (subject to canonical integer/float JSON normalization when policies include whole-number float rates), and Layer-1 `2-of-2` P2WSH script enforcement. Under explicit sufficient conditions, AILEE's hypergraph minimum-cut analysis is mathematically equivalent to monotone fault-tree minimum-cardinality cut analysis. Across the repaired `v2` protocol specification (`50/50` matrix `unsat`, universal Eq. (10) `unsat`, `10/10` non-vacuity `sat`) and concrete multi-process tests (`3/3 passed`), no single logical domain fault enables unauthorized execution or policy rotation within the modeled protocol boundaries; however, because local and cross-VM runs share physical infrastructure and operator control (`\kappa_host = 1`), witness watermark payloads remain unmodeled in `QF_LIA`, and protocol-compatible hardware attestation (`Gate #3`) and independent external security auditing (`Gate #6`) remain open, real-world deployed resilience (`\kappa_deploy >= 2`) remains unresolved and requires external physical, hardware, and organizational verification."

---

## 5. Final Unresolved-Claims Register & Boundary Ledger

| Axis | Claim / Aspect | Status | Tag | Precise Scope, Distinction, & Remaining Limitation |
| --- | --- | :---: | :---: | --- |
| **Mathematical Correctness** | Equivalence of Definition 1 hypergraph min-cut and monotone fault-tree min-cardinality cut | **Qualified (Sufficient Conditions)** | `[Modeled]` | Holds under 5 sufficient conditions (monotonicity, OR-of-roots, unit cost, static order-independence, flat roots); fails on `AndGate`, `ThresholdGate`, `NotGate`, and unflattened DAGs unless rejected or routed to ROBDD/SMT/MILP. |
| **Mathematical Correctness** | Logical fault count vs. operational root-compromise cardinality | **Confirmed (Distinguished)** | `[Modeled]` | `single_domain_fault <= 1` counts logical domain faults (`Comp_W_cnt >= 2` counts as `1`), matching `\kappa_model = 2` only when root hyperedges `\Phi(d)` do not cross domains; on one host `\kappa_host = 1`. |
| **Symbolic Verification** | Equation (10) single-domain safety | **Falsified in `v1`; Confirmed in `v2`** | `[Observed]` | `v1` (`phase6_kappa2_multidomain.smt2`): **`48 UNSAT, 2 SAT`** (`Comp_B` rotation counterexamples preserved). `v2` (`phase6_kappa2_multidomain_v2_corrected.smt2`): **`50 UNSAT, 0 SAT`**, direct Eq. (10) **`UNSAT`**, non-vacuity **`10/10 SAT`**. |
| **Symbolic Verification** | Witness-reported watermark payloads under `Comp_W_cnt >= 2` | **Unresolved symbolically** | `[Observed]` | `witness_quorum_reached` models witness cardinality (`>= (+ healthy_W_cnt Comp_W_cnt) 2`) only, not adversarial witness-supplied `last_tx_nonce` / `rolling_spent_sats` payloads; watermark preservation in `QF_LIA` relies on honest Domain B floors. |
| **Concrete Implementation** | `Comp_B` policy-rotation denial (`W=0, 1`) & `(R + B)` liveness | **Confirmed (Bounded)** | `[Observed]` | `tests/test_phase6_formal_correction_regression.py` (**`3/3 passed`**) confirms concrete Python + Node.js + `2-of-3` witness IPC behavior; bounded regression tests do not prove full mechanized program refinement across Python, Rust, and Node.js. |
| **Concrete Implementation** | Cross-runtime `PolicyTransitionRequest.new_policy` canonical JSON serialization | **Interoperability Limitation** | `[Observed]` | `policy_to_snapshot` whole-number floats (`max_fee_rate_sat_vb: 150.0`, `nominal_fee_rate_baseline_sat_vb: 10.0`) serialize as `150.0`/`10.0` in Python `json.dumps` vs. `150`/`10` in Node.js `JSON.stringify`, triggering `INVALID_CRYPTOGRAPHIC_SIGNATURE` when `new_policy` is non-`None` with whole-number floats. |
| **External Deployment Assurance** | Physical host/operator independence, protocol-compatible HSM attestation (`Gate #3`), model completeness, & independent third-party audit (`Gate #6`) | **Unresolved** | `[Unknown]` | Local and cross-VM runs share host hardware/operator (`\kappa_host = 1`); zero unresolved recorded edges do not establish completeness against unrecorded shared dependencies; production `\kappa_deploy >= 2` and independent external security assurance remain open. |
