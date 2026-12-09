# AILEE — Comparative Structural Trust Analysis, Phase II Report

**Branch:** `research/comparative-trust-domain-analysis` (based on `feat/modeled-deployment-gates` at `48f894f`, v10.7.0)  
**Machine-Readable Results:** [`benchmarks/comparative_trust_domain_phase2_results.json`](../benchmarks/comparative_trust_domain_phase2_results.json)  
**Preserved Phase I Artifacts:** [`benchmarks/comparative_trust_domain_results.json`](../benchmarks/comparative_trust_domain_results.json) and [`docs/COMPARATIVE_TRUST_DOMAIN_BENCHMARK_REPORT.md`](COMPARATIVE_TRUST_DOMAIN_BENCHMARK_REPORT.md) remain unmodified.

---

## 1. Correctness and Semantic Validation

### 1.1 Corrected Equivalence Theorem (Sufficient Conditions, Not IFF) (`[Modeled]`)
In Phase I, Section 2.2 stated that the bijection between AILEE's Definition 1 minimum hitting set and minimum-cardinality fault-tree cut analysis holds *"if and only if"* five structural conditions hold. That necessity claim is **too strong** and is hereby corrected to **Sufficient Conditions**:

> **Theorem 1 (Sufficient Conditions for Equivalence):**  
> Let $\mathcal{H} = (\mathcal{C}, \{\Phi(d)\}_{d \in \mathcal{R}})$ with minimal compromise sets $\mathcal{M}_{\mathrm{bad}} \subseteq 2^{\mathcal{C}}$, and let $T(x) = \bigvee_{M \in \mathcal{M}_{\mathrm{bad}}} \bigwedge_{c \in M} y_c(x)$ be a Boolean fault-tree Top Event. If:  
> 1. **Monotonicity:** $T(x)$ is a positive (monotone) Boolean function (no `NotGate` / inhibitor literals),  
> 2. **OR-of-roots component semantics:** For every $c \in \mathcal{C}$, $y_c(x) = \bigvee_{d \in \mathcal{S}(c)} x_d$,  
> 3. **Unweighted unit-cost roots:** Compromise cost is cardinality $|D'|$,  
> 4. **Static timeless evaluation:** Failure semantics are order-independent, and  
> 5. **Flat root mapping:** $\mathcal{S}(c) \subseteq \mathcal{R}$ is already transitively flattened to root events,  
>
> then $\mathrm{MCS}(T)$ coincides with the globally subset-minimal hitting sets of $\{\mathcal{S}(c) : c \in M\}$ across $M \in \mathcal{M}_{\mathrm{bad}}$, and $\kappa_{\mathrm{AILEE}} = \min_{S \in \mathrm{MCS}(T)} |S|$.

**Why IFF Fails (`[Modeled]`):** Necessity does not hold because degenerate violations can coincidentally preserve $\kappa$ (e.g., an `AndGate` over a singleton $\{d_1\}$ is equivalent to `VarGate(d_1)`, or an unflattened intermediate node with 1-to-1 root mapping yields the same cut cardinality).

### 1.2 Verification of All 10 AILEE Topologies & Strict Gate Rejection (`[Observed]`)
- **All 10 original topologies** (5 from `build_reference_topologies()` + 5 from `build_deployment_gate_topologies()` in `scripts/phase6_hypergraph_cut.py`) passed `validate_hitting_set_semantics()` (`is_valid_hitting_set = True`) and achieved **100% agreement** across `ailee_hypergraph_strict`, `optimized_hitting_set`, `bdd_frequency_desc`, `smt_z3`, and `milp_highs`, with **100% valid optimality certificates**.
- **Strict rejection (`[Observed]`):** `StrictAILEEHypergraphSolver` and `OptimizedHittingSetSolver` now reject (`supported=False`) models containing `AndGate`, `ThresholdGate`, `NotGate`, `top_event_override`, or unflattened intermediate nodes, routing them instead to `MultiOrderingBDDSolver`, `SMTZ3Solver`, and `MILPOptimizerSolver`, which preserve full Boolean semantics natively.

### 1.3 Min-Cardinality Assignments vs. Prime Implicants vs. Sufficient Sets (`[Modeled]` & `[Observed]`)
- **Sufficient compromise set:** Any $D' \subseteq \mathcal{R}$ with $T(x(D')) = 1$. On non-monotone models (e.g., `counterexample_nonmonotone_bypass`: $T = (r_A \land r_B) \lor (r_{\mathrm{fault}} \land \neg r_{\mathrm{alarm}})$), `{r_fault}` is sufficient ($T=1$) while `{r_fault, r_alarm}` is **not** ($T=0$).
- **Prime implicant:** Minimal partial assignment of positive *and negative* literals forcing $T=1$ (here $r_{\mathrm{fault}} \land \neg r_{\mathrm{alarm}}$). For monotone $T$, prime implicants have no negative literals and equal Minimal Cut Sets (MCS).
- **Minimum-cardinality satisfying assignment:** Full assignment $x \in \{0,1\}^{\mathcal{R}}$ minimizing $\|x\|_1$ s.t. $T(x)=1$ (`{r_fault}`, weight `1`, with `r_alarm=False`).

---

## 2. Independent Solver Architecture & Comparative Benchmarks (`[Observed]`)

All five Phase II backends (`research_benchmark/solvers_phase2.py`) share `CanonicalCompromiseModel` (`research_benchmark/canonical.py`) and emit independently verifiable `OptimalityCertificate`s (`verify_certificate`).

### 2.1 Scaling Sweep (`|R|` = 12 to 36, `\kappa` = 2 to 5)

| Architecture | True $\kappa$ | `optimized_hitting_set` (ms) | `bdd_frequency_desc` (ms) | `milp_highs` (ms) | `smt_z3` (ms) | `ailee_hypergraph_strict` (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `scaling_c4_r12_k2` | `2` | `0.20` | `0.19` | `2.47` | `23.52` | `0.72` |
| `scaling_c6_r18_k3` | `3` | `0.27` | `0.32` | `3.16` | `24.25` | `8.15` |
| `scaling_c8_r24_k4` | `4` | `0.33` | `1.00` | `3.09` | `24.68` | `101.03` |
| `scaling_c10_r30_k5` | `5` | `0.43` | `0.92` | `3.71` | `28.09` | `1506.81` |
| `scaling_c12_r36_k5` | `5` | **`0.50`** | **`0.95`** | **`4.18`** | **`29.04`** | **TIMEOUT (`>3000 ms`)** |

![Phase II Scaling Comparison](../benchmarks/figures/phase2_scaling_comparison.png)

### 2.2 Density Sweep & ROBDD Variable Orderings (10 Seeds per Density, `|R|=16`)

| Density `p` | `optimized_hitting_set` (ms / reps) | `bdd_lexicographic` (ms / nodes) | `bdd_frequency_desc` (ms / nodes) | `bdd_min_clause_first` (ms / nodes) | `bdd_top_down_dfs` (ms / nodes) | `milp_highs` (ms) | `smt_z3` (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.15` | `0.36` / `5.6` | `0.95` / `78.5` | `0.73` / `62.1` | `0.79` / `62.8` | `0.67` / `59.1` | `9.81` | `23.64` |
| `0.35` | `0.40` / `7.4` | `2.45` / `232.0` | `1.94` / `177.7` | **`1.68` / `166.3`** | `1.84` / `178.7` | `10.30` | `22.37` |
| `0.60` | **`0.40` / `4.2`** | `3.90` / `370.9` | `3.08` / `313.0` | `3.14` / `326.9` | `3.29` / `340.8` | `11.69` | `21.96` |

![ROBDD Variable Orderings](../benchmarks/figures/phase2_bdd_orderings.png)

### 2.3 General Gate Complexity & External Literature Models (`[Observed]`)
- **10 seeded general-gate models** (`AndGate` + `ThresholdGate` + `NotGate`), **`external_nureg0492_dual_train_and_sensor`** (Vesely et al., 1981, true `\kappa=1` via shared AC bus), and **`external_rauzy1993_noncoherent_interlock`** (Rauzy, 1993, true min-weight `1`):
  - `ailee_hypergraph_strict` and `optimized_hitting_set` cleanly rejected all 12 models (`supported=False`).
  - `bdd_frequency_desc` (`0.13`–`0.52 ms`), `milp_highs` (`2.24`–`10.16 ms`), and `smt_z3` (`21.61`–`25.98 ms`) solved all 12 with **100% agreement** and **100% valid optimality certificates**.

---

## 3. Dependency Uncertainty, Provenance, and Cryptographic Conditioning (`[Observed]` / `[Modeled]`)

### 3.1 Provenance & Bounded Uncertainty (`evaluate_provenance_uncertainty`)
- **Monotonicity under omission (`[Modeled]`):** For monotone OR-of-roots models, omitting edges ($S'(c) \subseteq S(c)$) satisfies $\kappa(S') \ge \kappa(S)$—missing dependencies can only *overestimate* resilience.
- **Conservative completion (`[Observed]`):** Linking components with `PROPOSED` or `UNKNOWN` edges to a conservative shared-risk root yields $\kappa_{\mathrm{conservative}} \le \kappa_{\mathrm{nominal}} \le \kappa_{\mathrm{optimistic}}$ (`1 <= 2 <= 2` when unresolved fraction is `15%`, `35%`, or `60%`).
- **Deployment-independence guard (`[Observed]`):** `can_claim_verified_deployment_independence` returns `True` **only** at `0%` unresolved provenance and returns `False` (`Blocked`) whenever any `PROPOSED` or `UNKNOWN` edge exists.

### 3.2 Cryptographic Failure Conditioning (`evaluate_crypto_failure_conditioning`)
Separating cryptographic capability assumptions from operational roots (`d_host_*`, `d_hsm_*`, `d_admin_*`) reveals an asymmetry in AILEE's target deployment (`[Observed]`):

| Regime | Crypto-Compromised Components | Min Additional Operational Compromises (`BDD` / `SMT`) | Witness Operational Roots |
| --- | --- | :---: | --- |
| `all_crypto_secure` | None | **`2`** | `d_admin_A, d_admin_B` |
| `classical_ecdsa_forged` | `c_sign_A` | **`1`** | `d_admin_B` |
| `pqc_ml_dsa_compromised` | `c_pq` | **`2`** | `d_admin_A, d_admin_B` |
| `classical_and_pqc_compromised` | `c_pq, c_sign_A` | **`1`** | `d_admin_B` |
| `classical_forged_plus_shared_admin` | `c_sign_A` | **`1`** | `d_admin_shared` |

Because Layer-1 spend (`{c_sign_A, c_I}`) does not require `c_pq`, forging classical ECDSA reduces the remaining operational threshold to **`1`** (`d_admin_B`), whereas compromising `c_pq` alone leaves the operational threshold at **`2`**.

![Uncertainty and Crypto Conditioning](../benchmarks/figures/phase2_uncertainty_and_crypto.png)

---

## 4. Prior Work & Manuscript-Impact Assessment

### 4.1 Prior Work Context (`[Observed]`)
- **Fault-Tree & Minimal Cut-Set Analysis:** Vesely et al. (*NUREG-0492*, 1981) formalized top-down MOCUS; Rauzy (*Reliability Engineering & System Safety*, 1993) introduced ROBDD compilation and prime-implicant (`Without`) extraction for large coherent and non-coherent fault trees.
- **Attack Trees & Common-Mode Failure:** Schneier (1999) and Mauw & Oostdijk (2005) formalized attack-tree semantics; NUREG/CR-5485 / Mosleh et al. formalized Common-Cause Failure (CCF) / $\beta$-factor shared-root modeling.
- **Boolean & Hitting-Set Optimization:** Minimum hitting set / set cover (Karp, 1972) is dual to monotone CNF/DNF minimization and is routinely solved via branch-and-bound with dominance pruning, 0-1 MILP (e.g., HiGHS), or MaxSAT/SMT (`Z3`).
- **Post-Quantum Migration:** Hybrid classical+PQC custody designs (e.g., NIST FIPS 204/205 migration) distinguish cryptographic agility from operational key-custody isolation, as reflected in our conditioned cut analysis.

### 4.2 Manuscript-Impact Assessment (`[Proposed]` — No Unauthorized Edits Made)
1. **Replace *"exact branch-and-bound solver"* in the manuscript** with *"iterative-deepening combination enumeration"* (or adopt `OptimizedHittingSetSolver` / `ROBDD` in a future release).
2. **State Definition 1 equivalence as sufficient conditions** (monotone OR-of-roots, flat roots, unweighted) rather than a general novelty claim over fault-tree analysis.
3. **Add explicit semantic-validation and provenance guards** so unflattened DAGs, conjunctive/threshold gates, and `PROPOSED`/`UNKNOWN` deployment edges cannot be misclassified as verified $\kappa_{\mathrm{deploy}} \ge 2$.
4. **Highlight the classical-forgery vs. PQC-compromise asymmetry** (`\kappa_op = 1` vs `2`) in Section 2.3 / Section 6 to clarify what PQC wallet-side hardening protects vs. Layer-1 ECDSA custody.
