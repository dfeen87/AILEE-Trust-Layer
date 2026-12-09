# AILEE — Phase III: Adversarial Verification and Scientific Hardening Audit

**Branch:** `research/comparative-trust-domain-analysis` (based on `feat/modeled-deployment-gates` at `48f894f`, `v10.7.0`)  
**Audited Manuscript:** *Cryptographic Failure Resilience and Minimum Trust-Domain Cut Analysis for Post-Quantum Hybrid Bitcoin Wallet Governance* (`docs/JCEN_DRAFT_SHARED_HOST_RESILIENCE_AND_KAPPA2_GOVERNANCE.md` and `Cryptographic Failure Resilience (3).docx`)  
**Machine-Readable Audit Data:** [`benchmarks/comparative_trust_domain_phase3_results.json`](../benchmarks/comparative_trust_domain_phase3_results.json)  
**Preserved Artifacts:** Phase I (`comparative_trust_domain_results.json`), Phase II (`comparative_trust_domain_phase2_results.json`), submitted manuscripts, historical releases, and production code remain unmodified.

Every finding is tagged **`[Observed]`**, **`[Modeled]`**, **`[Proposed]`**, or **`[Unknown]`**. Every major claim is graded **`Confirmed`**, **`Falsified`**, **`Qualified`**, or **`Unresolved`**.

---

## Executive Claim-Disposition Matrix

| Claim Under Audit | Verdict | Tag | Summary Evidence |
| --- | :---: | :---: | --- |
| Equation (10) holds across all admissible `(Comp_A, Comp_B, Comp_R, Comp_W_cnt)` in `phase6_kappa2_multidomain.smt2` | **Falsified** | `[Observed]` | Z3 returns **`sat`** for `Comp_B=True, Comp_R=False, W_cnt in {0,1}, PolicyRotated_unauth` (missing `op=4` soundness axiom on `Comp_R` in `phase6_kappa2_multidomain.smt2`; fixed later in `phase6_deploy_architecture.smt2`). |
| `phase6_hypergraph_cut.py` is an "exact branch-and-bound solver" | **Falsified** | `[Observed]` | `scripts/phase6_hypergraph_cut.py` lines 109–127 perform unpruned iterative-deepening `itertools.combinations(sorted_deps, k)`. Times out (`>3000 ms`) at `|R|=36, \kappa=5` and on `hard_symmetric_hs_n24_s3` (`|R|=24, \kappa=8`). |
| `phase6_hypergraph_cut.py` "enumerates all minimal cuts" | **Falsified** | `[Observed]` | Solver `break`s at first non-empty `k`, enumerating **only minimum-cardinality cuts** (size `\kappa`). Omits higher-cardinality inclusion-minimal cuts on 7/10 topologies (e.g., `1` vs `7` on `v10_6_localhost_ipc_full`, `1` vs `19` on `deploy_diagnostic_shared_cloud_iam`). |
| Sub-0.1 ms runtime on the 10 reference/deployment topologies | **Confirmed (bounded)** | `[Observed]` | Over 50 repeated trials per topology, medians span `0.0215–0.0844 ms` and p95 spans `0.0223–0.0931 ms`—strictly conditioned on `|C|=11, |R|<=16, \kappa<=2`. |
| All 10 original topologies satisfy Definition 1 & reported `\kappa` values | **Confirmed** | `[Observed]` | All 10 pass `validate_hitting_set_semantics` and match `IndependentExhaustiveOracle` (`\kappa=1` or `2`). |
| Python, Rust, and Node.js perform "unanimous commitment and signature verification" | **Qualified** | `[Observed]` | Complementary, not identical: Rust (`ailee_commitment_check.rs`) verifies commitments/bounds/framing only and omits asymmetric signature verification & binary PSBT parsing. |
| Hypergraph formulation yields novel mathematical expressiveness over FTA | **Falsified** | `[Modeled]` | Under Definition 1's sufficient conditions, hypergraph min-cut is mathematically equivalent to monotone fault-tree min-cardinality cut analysis; established combinatorics/FTA. |
| Phase II `verify_certificate` was non-circular | **Falsified (fixed in Phase III)** | `[Observed]` | Prior `verify_certificate` trusted solver-supplied `lower_bound_verified=True` without checking root membership or independent lower bounds; fixed in Phase III with `verify_lb_independently` & Z3 `unsat` re-execution. |
| Zero unresolved recorded edges proves deployment independence | **Falsified** | `[Observed]` | Omitting `d_hidden_supply_chain` with all *recorded* edges `OBSERVED` fooled Phase II's guard (`kappa_recorded=2` vs `kappa_true=1`); physical deployment remains `[Unknown]` without completeness & physical audits. |
| Multi-domain protocol achieves `\kappa_deploy >= 2` in production | **Unresolved** | `[Unknown]` | Local/cross-VM runs share physical host/operator (`\kappa_host=1`); physical separation, protocol-compatible HSM attestation (`Gate #3`), and external audit (`Gate #6`) remain open. |

---

## 1. Independent Mathematical Audit (`[Modeled]` / `[Observed]`)

1. **Definition 1, Minimum Hitting Set, Set Cover, and Monotone Fault-Tree Equivalence (`[Modeled]`):**
   - With $\Phi(d) = \{c \in \mathcal{C} : d \in \mathcal{S}(c)\}$, $D' \subseteq \mathcal{R}$ covers $M \in \mathcal{M}_{\mathrm{bad}}$ iff $\forall c \in M,\ D' \cap \mathcal{S}(c) \neq \emptyset$ (Minimum Hitting Set over $\{\mathcal{S}(c) : c \in M\}$, equivalently Minimum Set Cover over $\{\Phi(d) \cap M : d \in \mathcal{R}\}$).
   - Under monotone OR-of-roots failure $y_c(x) = \bigvee_{d \in \mathcal{S}(c)} x_d$ and $T(x) = \bigvee_{M \in \mathcal{M}_{\mathrm{bad}}} \bigwedge_{c \in M} y_c(x)$, $T(x(D')) = 1$ iff $D'$ hits every component of some $M \in \mathcal{M}_{\mathrm{bad}}$.
2. **Sufficient Conditions vs. Invalid Necessity (`[Modeled]`):**
   - Five conditions—(i) monotonicity, (ii) OR-of-roots component semantics, (iii) unit root weights, (iv) static order-independent failure, and (v) transitively flattened root sets—are **sufficient** for exact coincidence of $\kappa_{\mathrm{AILEE}}$ and $\min_{S \in \mathrm{MCS}(T)} |S|$. They are **not necessary** (degenerate violations such as single-input `AndGate` or 1-to-1 intermediate nodes preserve $\kappa$).
3. **Four-Way Solution Concept Distinction (`[Modeled]` & `[Observed]`):**
   - **Satisfying assignment:** Any $x \in \{0,1\}^{\mathcal{R}}$ with $T(x) = 1$. On non-monotone `counterexample_nonmonotone_bypass`, `{r_fault}` gives $T=1$ while `{r_fault, r_alarm}` gives $T=0$.
   - **Prime implicant:** Minimal cube of positive *and negative* literals forcing $T=1$ (e.g., $r_{\mathrm{fault}} \land \neg r_{\mathrm{alarm}}$).
   - **Inclusion-minimal cut (MCS):** Subset-minimal positive set forcing $T=1$ (defined for monotone $T$).
   - **Minimum-cardinality cut ($\kappa$):** Global minimum weight $\min_{T(x)=1} \|x\|_1$, which strictly subsets inclusion-minimal cuts (e.g., `1` vs `19` on `deploy_diagnostic_shared_cloud_iam`).
4. **Dependency-Omission Monotonicity & Uncertainty Bounds (`[Modeled]`):**
   - For monotone OR-of-roots models, omitting dependencies ($S'(c) \subseteq S(c)$) satisfies $T_{S'}(x) \le T_S(x)$ pointwise, guaranteeing $\kappa(S') \ge \kappa(S)$ (missing edges can only overestimate resilience).
   - Conservative completion (linking unresolved components to a shared common-mode root `d_unresolved_cm`) is sound **only** over the model family where unobserved shared causes are restricted to the flagged `PROPOSED`/`UNKNOWN` components; it does **not** bound unrecorded correlated omissions across components whose recorded edges are all marked `OBSERVED`.
5. **Established Math vs. Potentially Original Applied Engineering (`[Modeled]`):**
   - *Established mathematics:* Hypergraph duality (Berge, 1989), Minimum Hitting Set / Set Cover (Karp, 1972), monotone fault-tree minimal cut sets (Vesely et al., 1981; Rauzy, 1993), and non-transitivity of tolerance relations.
   - *Applied engineering contribution:* Domain-specific synthesis combining multi-runtime wallet governance (`Python + Rust + Node.js`), cross-domain `(R + B)` co-authorization with non-wiping `T=1` watermarks, and explicit common-mode dependency auditing separating $\kappa_{\mathrm{host}}$, $\kappa_{\mathrm{model}}$, and $\kappa_{\mathrm{deploy}}$.

---

## 2. Original Manuscript & Equation (10) Audit (`v10.6.1` / `v10.7.0`)

### 2.1 Exhaustive Audit of Equation (10) (`[Observed]`)
Equation (10) in `Cryptographic Failure Resilience (3).docx` states:
$$\mathbb{I}(\mathrm{Comp}_A) + \mathbb{I}(\mathrm{Comp}_B) + \mathbb{I}(\mathrm{Comp}_R) + \mathbb{I}(W_{\mathrm{comp}} \ge 2) \le 1 \implies \neg(\mathrm{Executed}_{\mathrm{unauth}} \lor \mathrm{PolicyRotated}_{\mathrm{unauth}}).$$

Testing **all 10 admissible `(Comp_A, Comp_B, Comp_R, Comp_W_cnt)` combinations** across 5 unsafe outcomes (`50` Z3 queries) on `verification/phase6_kappa2_multidomain.smt2` yields:
- **FALSIFIED (`sat`):** `(Comp_A=False, Comp_B=True, Comp_R=False, Comp_W_cnt=0)` + `PolicyRotated_unauth` -> **`sat`**
- **FALSIFIED (`sat`):** `(Comp_A=False, Comp_B=True, Comp_R=False, Comp_W_cnt=1)` + `PolicyRotated_unauth` -> **`sat`**
- **All remaining 48 queries:** `unsat` (including `Comp_W_cnt in {2, 3}` for `Executed`, `PolicyRotated`, `Remediated`, and watermark fields).

**Root Cause (`[Observed]`):**
1. `phase6_kappa2_multidomain.smt2` lines 79–80 constrain `(not Comp_R)` only for `op = 5` (`Remediated`), omitting `(= op 4)` (`user_consents_rotate`).
2. `single_domain_fault` (lines 117–118) is defined but **never asserted** in Checks 1–5; Check 2 tests `Comp_B` only against `Executed`, omitting `PolicyRotated`.
3. `phase6_deploy_architecture.smt2` (`v10.7.0`, line 141) adds `(=> R_sig_valid (=> (= op 4) user_consents_rotate))` and returns `unsat` across all 6 single-infrastructure-fault checks and `W_cnt = 2`.
4. **Modeling boundary (`[Observed]`):** Neither SMT2 specification models witness-reported `last_tx_nonce` / `rolling_spent_sats` payloads (`witness_quorum_reached` is purely a Boolean count), so witness-quorum watermark spoofing is not formally proved/refuted by the SMT2 model alone.

### 2.2 All 10 Original Topologies & Timing Audit (`[Observed]`)
Over 50 repeated runs per topology (`phase6_hypergraph_cut.py`):
- **10/10** satisfy Definition 1 (`def1_valid = True`) and match `IndependentExhaustiveOracle` (`\kappa = 1` or `2`).
- Medians range `0.0215–0.0844 ms` (p95 `0.0223–0.0931 ms`), confirming `< 0.1 ms` on these small instances.
- **7/10 omit higher-cardinality inclusion-minimal cuts:** `v10_5_baseline_shared_host` (`5` vs `6`), `v10_6_localhost_ipc_full` (`1` vs `7`), `diagnostic_shared_cloud_iam_collapse` (`1` vs `13`), `deploy_diagnostic_shared_cloud_iam` (`1` vs `19`), `deploy_diagnostic_shared_supply_chain` (`1` vs `19`), `deploy_diagnostic_shared_admin` (`1` vs `11`), and `deploy_diagnostic_shared_hsm_vendor` (`1` vs `9`).

---

## 3. Independent Solver & Certificate Audit (`[Observed]`)

- **Independent Exhaustive Bitmask Oracle (`IndependentExhaustiveOracle`):** Evaluates raw $2^n$ bitmasks (`0..(1<<n)-1`) without sharing solver AST/optimization logic, verifying both existence at $\kappa$ and non-existence $< \kappa$.
- **Adversarial Edge Cases (`0` crashes across all 5 solvers after hardening):**
  - During initial Phase III fuzzing, `unknown_comp_in_mset` crashed `bdd_fta_phase2`, `smt_z3`, and `milp_highs` (`KeyError`), and Phase II's `ThresholdGate(k=0)` returned `False` in `models.py` while solvers returned `0`. All bugs were fixed and verified (`0/45` solver runs crashed across 9 degenerate cases).
- **Certificate Anti-Circularity Audit (`[Observed]`):**
  - Phase II's `verify_certificate` accepted a **forged suboptimal witness** (`kappa=2` when true `kappa=1`) whenever `lower_bound_verified=True` was self-reported (`forged_suboptimal_accepted_without_independent_lb = True`).
  - Phase III's hardened `verify_certificate(..., verify_lb_independently=True)` plus `smt2_unsat_proof` re-execution rejects both forged suboptimal witnesses and bogus-root witnesses (`True`). Only `SMTZ3Solver` produces an independently re-executable external proof artifact (`smt2_unsat_proof`); `OptimizedHittingSetSolver`, `MultiOrderingBDDSolver`, and `MILPOptimizerSolver` rely on solver correctness unless checked by bounded oracle/Z3.

---

## 4. Hardened Comparative Benchmarks (`30 + 30` Seeds & Hard Instances) (`[Observed]`)

**Environment:** `macOS-26.7.4-arm64` (16 CPUs), Python `3.13.13`, `numpy 2.5.1`, `scipy 1.18.0`, `networkx 3.6.1`, `z3` CLI, timeout `3.0 s`.

### 4.1 Dev (`0..29`) vs. Held-Out (`1000..1029`) Generalization (`|C|=8, |R|=16`)

| Density `p` | Split (30 seeds) | `optimized_hitting_set` Med / IQR / p95 (ms) | `ailee_hypergraph_strict` Med / p95 (ms) | `bdd_fta_phase2` Med / p95 (ms, nodes) | `milp_highs` Med / p95 (ms) | `smt_z3` Med / p95 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.15` | Dev | `0.37` / `0.03` / `0.46` | `0.71` / `1.06` | `0.61` / `1.03` (`53`) | `9.00` / `10.15` | `23.82` / `25.54` |
| `0.15` | Held-out | `0.38` / `0.06` / `0.47` | `0.80` / `1.26` | `0.66` / `1.02` (`64`) | `9.16` / `9.58` | `23.95` / `25.29` |
| `0.35` | Dev | `0.44` / `0.06` / `0.51` | `0.38` / `1.10` | `1.72` / `2.37` (`156`) | `9.26` / `16.03` | `21.57` / `23.79` |
| `0.35` | Held-out | `0.42` / `0.05` / `0.47` | `0.38` / `1.35` | `1.61` / `2.54` (`164.5`) | `9.00` / `15.80` | `20.99` / `23.25` |
| `0.60` | Dev | `0.41` / `0.02` / `0.45` | `0.41` / `0.43` | `2.87` / `3.46` (`297.5`) | `9.73` / `13.17` | `21.31` / `21.96` |
| `0.60` | Held-out | `0.42` / `0.03` / `0.48` | `0.42` / `0.45` | `2.94` / `3.60` (`309.5`) | `9.95` / `16.39` | `21.24` / `22.65` |

### 4.2 Hard Instances Where Specific Solver Families Degrade

| Hard Instance | `ailee_hypergraph_strict` | `optimized_hitting_set` | `bdd_fta_phase2` | `milp_highs` | `smt_z3` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `hard_symmetric_hs_n18_s3` (`\|R\|=18, \kappa=6`) | `294.85 ms` | **`3.80 ms`** | `4.05 ms` (`453` nodes) | `8.91 ms` | `26.67 ms` |
| `hard_symmetric_hs_n24_s3` (`\|R\|=24, \kappa=8`) | **TIMEOUT (`>3000 ms`)** | `8.91 ms` | **`7.32 ms`** (`822` nodes) | `9.88 ms` | `27.62 ms` |
| `hard_bdd_interleaved_p7` (`\|R\|=14, \kappa=6`) | Unsupported | Unsupported | `33.79 ms` (`3,191` nodes) | **`8.23 ms`** (`50` rows) | `39.30 ms` |
| `hard_bdd_interleaved_p9` (`\|R\|=18, \kappa=8`) | Unsupported | Unsupported | **`185.22 ms` (`16,833` nodes)** | **`8.46 ms`** (`62` rows) | `89.99 ms` |

![Dev vs Held-Out and Hard Instances](../benchmarks/figures/phase3_dev_vs_heldout_and_hard.png)

---

## 5. Cryptographic Failure Conditioning: Wallet Policy vs. Bitcoin L1 (`[Observed]` / `[Modeled]`)

| Regime | Crypto Bypassed | Wallet-Side Policy $\kappa_{\mathrm{op}}$ | L1 `2-of-2` P2WSH $\kappa_{\mathrm{op}}$ |
| --- | --- | :---: | :---: |
| `all_crypto_secure` | None | `2` (`d_admin_A, d_admin_B`) | `2` (`d_admin_A, d_admin_B`) |
| `single_classical_key_compromise_A` | `c_sign_A` | `2` | `1` (`d_admin_B`) |
| `selected_classical_key_forgery_A` | `c_sign_A` | `2` | `1` (`d_admin_B`) |
| `multiple_classical_key_compromise_AB` | `c_sign_A, c_sign_B_l1` | `2` | **`0`** (`[]`) |
| `algo_wide_ecdsa_forgery_pubkeys_exposed` | `c_sign_A, c_sign_B_l1` | `2` | **`0`** (`[]`) |
| `algo_wide_ecdsa_forgery_pub_B_hidden` | `c_sign_A` | `2` | `1` (`d_admin_B`) |
| `individual_pqc_failure` | `c_pq` | `2` | `2` |
| `combined_classical_pqc_and_shared_admin` | `c_sign_A, c_sign_B_l1, c_pq` | `1` (`d_admin_shared`) | **`0`** (`[]`) |

**Key Finding:** Off-chain PQC/governor controls keep `wallet_side_kappa_op = 2`, but **cannot prevent $\kappa_{\mathrm{op}} = 0$ consensus-valid L1 spending** once both classical ECDSA keys are compromised or globally forged with revealed public keys. Keeping `pub_b` unrevealed inside an unspent P2WSH hash preserves `l1_consensus_kappa_op = 1` until spent.

![Wallet vs L1 Crypto Conditioning](../benchmarks/figures/phase3_wallet_vs_l1_crypto.png)

---

## 6. Dependency Uncertainty, Completeness & Evidence Integrity (`[Observed]`)

In `audit_completeness_and_correlated_omissions`:
- When `d_hidden_supply_chain` is omitted from the model inventory while all recorded edges are tagged `OBSERVED`, Phase II's guard returned **`True`** (`recorded_kappa = 2` vs `true_kappa = 1`).
- Phase III enforces three distinct gates: (1) zero unresolved recorded edges (`PROPOSED`/`UNKNOWN`), (2) verified external model completeness, and (3) independent physical/organizational audit (`strict_deployment_assurance_gate` -> **`False`** until all three hold).

---

## 7. Prior-Art & Originality Assessment (`[Observed]`)

Verified against primary sources cited in the repository/literature:
- **Fault-Tree Analysis & BDDs:** Vesely et al. (*NUREG-0492*, 1981) for MOCUS minimal cut sets; Rauzy (*Reliab. Eng. Syst. Saf.*, 1993) for ROBDD compilation and prime-implicant extraction.
- **Attack Trees & Graphs:** Schneier (1999); Sheyner et al. (*IEEE S&P*, 2002) for symbolic attack graphs & minimal hardening cuts; Mauw & Oostdijk (2005) for attack-tree semantics.
- **Hypergraphs & Hitting Sets:** Berge (*Hypergraphs*, 1989); Karp (1972) for NP-hardness of hitting set / set cover; Shirdel (2020) and Amburg et al. (2021) as cited in the manuscript.
- **BFT & Common-Mode Failure:** Lamport, Shostak, & Pease (1982); Castro & Liskov (1999, 2002).
- **Post-Quantum Standards:** NIST FIPS 203 (`ML-KEM`), FIPS 204 (`ML-DSA`), FIPS 205 (`SLH-DSA`) (2024).

**Assessment:** Hypergraph minimum hitting-set formulation adds **no new mathematical expressiveness** beyond monotone fault-tree analysis. The strongest defensible contribution is **applied systems engineering**: cross-runtime (`Python/Rust/Node.js`) co-authorization, non-wiping `T=1` watermarks, and explicit common-mode dependency separation between $\kappa_{\mathrm{host}}$, $\kappa_{\mathrm{model}}$, and $\kappa_{\mathrm{deploy}}$.

---

## 8. Manuscript Correction Register & Editorial-Impact Assessment

*(No edits were made to the submitted manuscript.)*

| ID | Manuscript Location | Severity | Evidence | Proposed Replacement Wording |
| --- | --- | :---: | --- | --- |
| **CR-1** | Sec. 5.1, Eq. (10) & `phase6_kappa2_multidomain.smt2` | **High** | Z3 returns `sat` for `Comp_B=True, Comp_R=False, W_cnt<=1, PolicyRotated_unauth` because `op=4` is missing from `not Comp_R` axiom; fixed in `phase6_deploy_architecture.smt2`. | Either (a) add `(=> R_sig_valid (=> (= op 4) user_consents_rotate))` to `phase6_kappa2_multidomain.smt2` and assert `single_domain_fault` directly, or (b) restrict Eq. (10) in `v10.6.1` to `Executed_unauth` and cite `v10.7.0` `phase6_deploy_architecture.smt2` for `PolicyRotated_unauth`. |
| **CR-2** | Abstract, Sec. 2.2, Sec. 3.3 | **High** | `phase6_hypergraph_cut.py` lines 109–127 use `itertools.combinations` (not branch-and-bound) and `break` at first `k` (enumerating only min-cardinality cuts, omitting higher-cardinality MCS on 7/10 topologies). | Replace *"exact branch-and-bound solver enumerates all minimal cuts"* with *"iterative-deepening combination solver enumerates all minimum-cardinality cuts (size `\kappa`), omitting higher-cardinality inclusion-minimal cuts"*. |
| **CR-3** | Abstract, Sec. 4.3 (`Eq. (9)`) | **Medium** | `ailee_commitment_check.rs` checks canonical commitments/bounds only, omitting asymmetric signatures and binary PSBT parsing. | Clarify: *"unanimous commitment and bounds agreement across Python, Rust, and Node.js, together with asymmetric signature agreement across Python and Node.js and binary PSBT verification in Node.js"*. |
| **CR-4** | Sec. 2.2 (Definition 1) | **Medium** | Hypergraph min-cut is mathematically equivalent to monotone OR-of-roots fault-tree min-cardinality cut analysis. | State explicit equivalence to monotone fault-tree minimum-cardinality cut analysis under sufficient conditions (monotonicity, OR-of-roots, unweighted, static, flattened roots). |
| **CR-5** | Sec. 5.1 Table 4 | **Low** | `phase6_kappa2_multidomain.smt2` models witness quorum as a Boolean counter without witness watermark payloads. | Note explicitly that `T=1` watermark preservation under `W_cnt >= 2` is established by runtime/Domain B floor enforcement rather than witness-payload modeling in `QF_LIA`. |

**Editorial-Impact Assessment (`[Proposed]`):**
- **Methodological corrections:** CR-1, CR-2, CR-3, CR-4 require wording/specification precision updates; **no core architectural `\kappa` thresholds change** on the 10 topologies (`10/10` `\kappa` values confirmed).
- **Additional validation recommended before final camera-ready:** Patch `op=4` in `phase6_kappa2_multidomain.smt2` (matching `phase6_deploy_architecture.smt2`), re-run `phase6_kappa2_verify.py`, and optionally swap `itertools.combinations` for `OptimizedHittingSetSolver` or `ROBDD` in `scripts/phase6_hypergraph_cut.py`.
