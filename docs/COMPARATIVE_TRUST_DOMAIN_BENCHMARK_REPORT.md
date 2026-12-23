# Comparative Structural Trust-Domain Benchmark Report

**Branch:** `research/comparative-trust-domain-analysis` (branched from `feat/modeled-deployment-gates` at `48f894f`, v10.7.0)  
**Objective:** Falsify and comparatively validate whether AILEE's hypergraph-based minimum trust-domain cut analysis (`scripts/phase6_hypergraph_cut.py`, Definition 1 of `docs/JCEN_DRAFT_SHARED_HOST_RESILIENCE_AND_KAPPA2_GOVERNANCE.md`) provides measurable mathematical, computational, representational, or engineering advantages over established dependency-graph, fault-tree (MOCUS and BDD), and common-mode failure (CMF) methodologies.

Findings are tagged throughout as **`[Observed]`** (directly measured in code inspection, solver runs, or tests), **`[Modeled]`** (formal mathematical deductions conditioned on stated axioms), or **`[Proposed]`** (future engineering recommendations).

---

## 1. Executive Summary (Falsification & Comparative Findings)

1. **Exact Mathematical Equivalence Under Monotone OR-of-Roots Semantics (`[Modeled]` & `[Observed]`):**  
   AILEE's Definition 1 minimum trust-domain cut ($\kappa$) is **mathematically identical** to minimum-cardinality Fault-Tree Cut Analysis (MOCUS and BDD shortest-path) and dependency-aware Common-Mode Failure (CMF) cut analysis whenever all components obey monotone OR-of-roots failure semantics ($y_c = \bigvee_{d \in \mathcal{S}(c)} x_d$). Across 20+20 seeded monotone instances and all 10 AILEE reference/deployment-gate topologies, all four exact solvers achieved **100.0% agreement** on both $\kappa$ and the exact set of minimum-cardinality cuts. Hypergraph duality ($\Phi(d)$ vs. $\mathcal{S}(c)$) provides no distinct expressive power over monotone fault trees.
2. **Manuscript vs. Implementation Discrepancy (`[Observed]`):**  
   `docs/JCEN_DRAFT_SHARED_HOST_RESILIENCE_AND_KAPPA2_GOVERNANCE.md` describes `scripts/phase6_hypergraph_cut.py` as an *"exact branch-and-bound solver"*. Direct inspection of `scripts/phase6_hypergraph_cut.py` (lines 109–127) shows it is **unpruned iterative-deepening combination enumeration** (`itertools.combinations(sorted_deps, k)`). At $|\mathcal{R}|=30, \kappa=5$, it took **`1105.92 ms`** compared to **`0.88 ms`** for a pure-Python ROBDD shortest-path solver (**1,250× slower**) and **`2.93 ms`** for equivalence-reduced CMF (**377× slower**).
3. **Baseline Superiority Outside Hitting-Set Assumptions (`[Observed]`):**  
   - **Non-monotone bypass/inhibitor gates (`NotGate`):** On `counterexample_nonmonotone_bypass` (true $\kappa = 1$), BDD FTA and Exhaustive Oracle found $\kappa = 1$, classical MOCUS correctly flagged `supported=False`, whereas AILEE Hypergraph and CMF silently ignored negation and falsely reported $\kappa = 2$ (**false structural independence**).
   - **Conjunctive (`AndGate`) & $k$-of-$n$ (`ThresholdGate`) components:** On `counterexample_conjunctive_threshold` (true $\kappa = 4$), BDD FTA, MOCUS, and Exhaustive Oracle found $\kappa = 4$, whereas AILEE Hypergraph and CMF treated $\mathcal{S}(c)$ as OR-of-roots and falsely reported $\kappa = 2$ (**false collapse**).
4. **Where Hypergraph/Fault-Tree Cuts Beat Pairwise Graph Clustering (`[Observed]`):**  
   Naive pairwise overlap transitive-closure clustering ($u \sim v \iff \mathcal{S}(u) \cap \mathcal{S}(v) \neq \emptyset$) produced a **100% false-collapse rate** on `non_transitive_chain_4` and a **60.0% false-collapse rate** across 20 sparse random monotone seeds, whereas exact hitting-set, BDD, MOCUS, and CMF solvers had **0.0% false collapses**.
5. **Sensitivity to Unflattened DAGs & Missing Dependencies (`[Observed]`):**  
   When fed unflattened direct dependencies on a multi-hop DAG with a hidden common-mode root (`hidden_common_mode_unflattened_20seeds`), **every** solver without transitive flattening suffered a **100.0% false-independence rate** ($\kappa > 1$ when true $\kappa = 1$). Randomly omitting 25% or 50% of dependency edges caused AILEE to miss **27.3%** (3/11) and **54.5%** (6/11) of $\kappa=1$ collapses, respectively.

---

## 2. Phase 1 — Mathematical Equivalence & Counterexamples (`[Modeled]`)

### 2.1 Equivalence Theorem
Let $\mathcal{C}$ be components, $\mathcal{R}$ be root dependencies, $\mathcal{S}(c) \subseteq \mathcal{R}$ be the root set of $c \in \mathcal{C}$, $\Phi(d) = \{c \in \mathcal{C} : d \in \mathcal{S}(c)\}$, and $\mathcal{M}_{\mathrm{bad}} \subseteq 2^{\mathcal{C}}$ be minimal compromise sets. Define Boolean variables $x_d \in \{0,1\}$ for $d \in \mathcal{R}$ and the monotone fault-tree Top Event:

$$T(x) = \bigvee_{M \in \mathcal{M}_{\mathrm{bad}}} \bigwedge_{c \in M} \left( \bigvee_{d \in \mathcal{S}(c)} x_d \right)$$

For any root subset $D' \subseteq \mathcal{R}$ with indicator $x(D')$:
$$T(x(D')) = 1 \iff \exists M \in \mathcal{M}_{\mathrm{bad}} \text{ s.t. } \forall c \in M,\ D' \cap \mathcal{S}(c) \neq \emptyset \iff \exists M \in \mathcal{M}_{\mathrm{bad}} \text{ s.t. } M \subseteq \bigcup_{d \in D'} \Phi(d).$$

Therefore:
- Every minimal cut set (MCS) of $T$ is a globally subset-minimal hitting set across $\bigcup_{M \in \mathcal{M}_{\mathrm{bad}}} \mathrm{MHS}(\{\mathcal{S}(c) : c \in M\})$.
- AILEE's $\kappa$ is **identical** to minimum-cardinality fault-tree cut: $\kappa \equiv \min_{S \in \mathrm{MCS}(T)} |S|$.

### 2.2 Equivalence Conditions
The bijection holds **if and only if** all five conditions hold:
1. **Monotonicity:** No `NOT` / inhibitor / recovery-canceling-fault gates.
2. **OR-of-roots component semantics:** Component $c$ fails if *any* $d \in \mathcal{S}(c)$ fails (no internal `AND` or $k$-of-$n$ redundancy inside $\mathcal{S}(c)$).
3. **Unweighted unit-cost roots:** All root compromises carry equal cost $1$.
4. **Static timeless evaluation:** No temporal ordering (`PAND`) or stateful repair dynamics.
5. **Transitively flattened roots:** $\mathcal{S}(c) \subseteq \mathcal{R}$ already incorporates all multi-hop intermediate dependencies.

### 2.3 Explicit Counterexamples Outside Conditions
- **Counterexample C1 (`counterexample_conjunctive_threshold`):** `c_enclave` requires $r_{\mathrm{hw}} \land r_{\mathrm{fw}}$; `c_quorum` is 2-of-3 over $\{r_{w1}, r_{w2}, r_{w3}\}$. True $\kappa = 4$ (found by Exhaustive, MOCUS, BDD); AILEE/CMF falsely return $\kappa = 2$.
- **Counterexample C2 (`counterexample_nonmonotone_bypass`):** $T = (r_A \land r_B) \lor (r_{\mathrm{fault}} \land \neg r_{\mathrm{alarm}})$. True $\kappa = 1$ (found by Exhaustive, BDD); AILEE/CMF falsely return $\kappa = 2$.
- **Counterexample C3 (`hidden_common_mode_dag` unflattened):** Direct edges hide `r_hidden_cm` behind intermediate nodes `mid_i`. Without DAG flattening, all solvers miss $\kappa = 1$.

---

## 3. Phase 2–4 — Experimental Results (`[Observed]`)

**Environment (`[Observed]`):** `macOS-26.7.4-arm64`, `arm64` (16 CPUs), Python `3.13.13`, `numpy 2.5.1`, `scipy 1.18.0`, `matplotlib 3.11.1`, `networkx 3.6.1`, `pytest 9.2.0`. Timeout: `3.0 s`. Machine-readable output: [`benchmarks/comparative_trust_domain_results.json`](../benchmarks/comparative_trust_domain_results.json).

### 3.1 Deterministic & Counterexample Scenarios (Min-Cut Task)

| Scenario | Assumptions Met? | GT $\kappa$ | Exhaustive | Fault-Tree MOCUS | BDD FTA | CMF Model | AILEE Hypergraph | Dep Graph Reachability |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `independent_n6_k3` | Yes | `3` | `3` (`1.68 ms`) | `3` (`0.36 ms`) | `3` (`0.24 ms`) | `3` (`0.52 ms`) | `3` (`2.05 ms`) | `None` (`3.20 ms`) |
| `universal_shared_n6_k3` | Yes | `1` | `1` (`0.09 ms`) | `1` (`0.13 ms`) | `1` (`0.15 ms`) | `1` (`0.09 ms`) | `1` (`0.09 ms`) | `1` (`0.36 ms`) |
| `non_transitive_chain_4` | Yes | `2` | `2` (`0.18 ms`) | `2` (`0.15 ms`) | `2` (`0.12 ms`) | `2` (`0.35 ms`) | `2` (`0.21 ms`) | `None` (false collapse) |
| `counterexample_nonmonotone_bypass` | **No** | `1` | `1` (`0.04 ms`) | Unsupported | `1` (`0.09 ms`) | `2` (false indep.) | `2` (false indep.) | `None` (false indep.) |
| `counterexample_conjunctive_threshold` | **No** | `4` | `4` (`0.18 ms`) | `4` (`0.67 ms`) | `4` (`0.19 ms`) | `2` (false collapse) | `2` (false collapse) | `None` |

### 3.2 Seeded Architecture Families (20 Deterministic Seeds Each)

| Family (20 seeds) | AILEE / BDD / MOCUS / CMF $\kappa$ Match | Dep-Graph $\kappa$ Match | Dep-Graph False Collapse | Unflattened False Indep. | Mean Runtime (ms): AILEE / BDD / CMF |
| --- | :---: | :---: | :---: | :---: | :---: |
| `sparse_random_monotone` | **100%** | 25% | **60%** | 0% | `0.43` / `0.84` / `0.44` |
| `dense_random_monotone` | **100%** | 95% | **5%** | 0% | `0.19` / `2.31` / `0.17` |
| `hidden_common_mode_unflattened` | **0%** | 0% | 0% | **100%** | `0.28` / `0.07` / `0.37` |
| `hidden_common_mode_flattened` | **100%** | 100% | 0% | 0% | `0.13` / `0.07` / `0.13` |
| `nested_dag_flattened` | **100%** | 100% | 0% | 0% | `0.12` / `0.32` / `0.12` |

![Accuracy and Failure Modes](../benchmarks/figures/accuracy_and_failure_modes.png)

### 3.3 Minimum-Cut Scaling & Representation Size (`[Observed]`)

| Architecture | True $\kappa$ | BDD FTA (ms / nodes) | CMF Model (ms / classes) | Bounded MOCUS (ms / cuts) | AILEE Combinations (ms / hyperedges) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `scaling_c4_r12_k2` | `2` | `0.17 ms` / `17` | `0.30 ms` / `4` | `0.22 ms` / `9` | `0.52 ms` / `12` |
| `scaling_c6_r18_k3` | `3` | `0.27 ms` / `29` | `0.58 ms` / `6` | `0.54 ms` / `27` | `5.95 ms` / `18` |
| `scaling_c8_r24_k4` | `4` | `0.46 ms` / `44` | `1.20 ms` / `8` | `1.52 ms` / `81` | `77.77 ms` / `24` |
| `scaling_c9_r27_k5` | `5` | `0.87 ms` / `62` | `3.42 ms` / `9` | `6.01 ms` / `243` | `648.88 ms` / `27` |
| `scaling_c10_r30_k5` | `5` | `0.88 ms` / `62` | `2.93 ms` / `10` | `6.09 ms` / `243` | **`1105.92 ms`** / `30` |

![Runtime Scaling](../benchmarks/figures/runtime_scaling_min_cut.png)
![Representation Size](../benchmarks/figures/representation_size_comparison.png)

### 3.4 Sensitivity to Incomplete Dependency Specification (`[Observed]`)

| Edge Drop Probability | $\kappa$ Overestimate Rate (20 seeds) | Missed $\kappa=1$ Collapse Rate |
| :---: | :---: | :---: |
| `10%` | `0.0%` (0/20) | `0.0%` (0/11) |
| `25%` | `15.0%` (3/20) | `27.3%` (3/11) |
| `50%` | `45.0%` (9/20) | `54.5%` (6/11) |

![Sensitivity to Missing Dependencies](../benchmarks/figures/sensitivity_missing_deps.png)

---

## 4. Conclusions & Engineering Recommendations (`[Proposed]`)

1. **No Novelty from Hypergraph Formulation Alone:** Under AILEE's monotone OR-of-roots assumptions, hypergraph minimum hitting set is mathematically equivalent to minimum-cardinality Fault-Tree Analysis. The manuscript should frame Definition 1 as a specialized **domain application of monotone fault-tree / hitting-set analysis** rather than a new mathematical primitive.
2. **Adopt BDD-Based FTA (or True Branch-and-Bound) for Scaling & Expressiveness (`[Proposed]`):** A pure-Python ROBDD solves both monotone and non-monotone/conjunctive/threshold fault trees, runs **1,250× faster** than `scripts/phase6_hypergraph_cut.py` at $|\mathcal{R}|=30, \kappa=5$, and extracts all minimal cut sets via Rauzy's algorithm when needed.
3. **Require Explicit Transitive DAG Flattening (`[Proposed]`):** Any static trust-domain cut tool must transitively resolve intermediate service/library layers to root dependencies before computing $\Phi(d)$, or it will suffer 100% false independence on hidden common-mode roots.
4. **Update Manuscript Wording (`[Proposed]`):** Correct the description of `scripts/phase6_hypergraph_cut.py` from *"exact branch-and-bound solver"* to *"exact iterative-deepening combination enumeration"*.
