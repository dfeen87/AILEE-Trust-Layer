> **Working draft · Not peer reviewed**
>
> This is an earlier working draft of the manuscript. It does not reflect the latest revisions. The analysis, interpretation, and conclusions are provisional and may change. The AILEE Trust Layer v10.6.0 DOI identifies the software release, not this manuscript. When a revised preprint is available, its link and manuscript DOI will be added here.

# Cryptographic Failure Resilience and Minimum Dependency-Cut Analysis for Post-Quantum Hybrid Bitcoin Wallet Governance

**Author:** Don Michael Feeney Jr.  
**Repository:** `https://github.com/dfeen87/AILEE-Trust-Layer` (Releases `v10.5.0`, `v10.6.0`, `v10.6.1`, `v10.6.2`, `v10.7.0`; Archive DOI: `https://doi.org/10.5281/zenodo.23093176`)  
**Manuscript Status:** Working manuscript prepared for the *Journal of Cryptographic Engineering*; analyzes an offline wallet-governance research prototype only (simulated `REGTEST`/`TESTNET` networks, zero live funds or mainnet transactions, and no Bitcoin Layer-1 consensus modification).

---

## Abstract

Software-level policy guards in cryptocurrency wallet architectures frequently rely on logically distinct program modules or multiple signature algorithms executing within a single operating-system host process. When evaluated under a dependency-hypergraph cut model—representing overlapping operating-system kernels, process memory, cryptographic libraries, storage volumes, and administrative recovery authorities without assuming artificial pairwise independence—such shared-host deployments collapse to a minimum compromise cut of $\kappa_{\mathrm{host}} = 1$, regardless of post-quantum cryptographic diversity. We present a structural resilience audit and multi-domain strengthening architecture for the AILEE Trust Layer wallet-governance subsystem comparing its pre-remediation validation baseline (`v10.4.2` validation branch) and cryptographic failure resilience release (`v10.5.0`) to an isolated multi-domain prototype (`v10.6.0`–`v10.6.1`). While `v10.5.0` enforces a conjunctive wallet-side authorization invariant $E = C \land I \land P \land F \land \neg K$ with NIST FIPS 204 (`ML-DSA`) and FIPS 205 (`SLH-DSA`) approval quorums, enrolled-key pinning, context-bound hybrid signing, transaction input commitments, monotonic timestamps, threshold witnesses, and two-phase integrity remediation, dependency analysis demonstrates it remains $\kappa_{\mathrm{host}} = 1$ and exhibits unilateral recovery-quorum rotation and integrity-fault ledger reset gaps. We formalize $\kappa$ constructively via a component–dependency hypergraph over minimal compromise sets—showing exact equivalence to Minimum Hitting Set—and evaluate both a worked incidence table and an exact branch-and-bound solver across baseline, localhost process-separated, and multi-host target deployments. To isolate failure domains offline, the multi-domain architecture introduces: (1) process-isolated `2-of-3` continuity witnesses and an independent approval/binary raw-transaction and PSBT parser daemon across distinct runtimes; (2) mandatory cross-domain (`Recovery + Approval`) co-authorization on policy rotation and integrity remediation preserving monotonic high-water marks; (3) a hardware-ready custody interface; (4) unanimous commitment and signature verification across Python, Rust, and Node.js backed by a `1,000`-case deterministic cross-runtime differential fuzzing pass (`400/400` valid agreement, `0` digest mismatches, `600/600` adversarial rejections); (5) a `QF_LIA` SMT protocol model discharging `5/5` single-domain safety properties (`unsat`), proving dual-compromise tightness at modeled bound $\kappa_{\mathrm{model}} = 2$, and confirming `7/7` direct observed multi-process state transitions; and (6) a network-disabled Bitcoin Core `v30.2.0` regtest `2-of-2` P2WSH script demonstration. We explicitly separate $\kappa_{\mathrm{model}} = 2$ under disjoint protocol axioms from localhost process limits ($\kappa_{\mathrm{host}} = 1$), distinguish wallet-side controls from Layer-1 Bitcoin Script rules, and specify the remaining physical separation, hardware attestation, and independent third-party audit gates required for deployed $\kappa_{\mathrm{deploy}} \ge 2$.

**Keywords:** Cryptographic Engineering; Wallet Governance; Post-Quantum Hybrid Signatures; Dependency Hypergraphs; Minimal Hitting Sets; Cross-Runtime Verification; Formal SMT Verification; Bitcoin PSBT

---

## 1. Introduction

Software execution governors for cryptocurrency wallets aim to enforce defense-in-depth authorization invariants so that compromising a single signing key or policy check cannot trigger an unauthorized spend. Earlier work on AILEE wallet governance formalized the conjunctive authorization condition:

$$E(x, t) = C(x, t) \land I(x, t) \land P(x, t) \land F(x, t) \land \neg K(x, t)$$

where $C(x,t)$ verifies classical (`secp256k1` ECDSA) and post-quantum (`ML-DSA`, `SLH-DSA`) transaction signatures, $I(x,t)$ verifies an independently signed quorum intent token, $P(x,t)$ checks operational spend caps, rolling velocity limits, address reuse policies, and key allowlists, $F(x,t)$ enforces freshness, UTXO input commitments, and monotonic state continuity, and $K(x,t)$ represents a fail-closed containment latch ($K = 1 \implies E = 0$) decoupled from strictly advisory anomaly telemetry.

A recurring pitfall in cryptographic systems engineering is conflating *distinct logical modules* or *distinct cryptographic schemes* with *independent fault domains*. Combining classical ECDSA and post-quantum `ML-DSA` inside one memory space, storing primary and backup state on the same filesystem, or permitting a recovery quorum to unilaterally replace primary intent approvers leaves single points of failure intact.

### 1.1 Contributions and Classification Discipline

We organize our analysis using explicit evidentiary tags throughout: `[Observed]` for facts established directly from source inspection, solver runs, or local test executions; `[Modeled]` for formal hypergraph and SMT deductions conditioned on explicit assumptions; and `[Proposed]` for architectural deployments beyond localhost software isolation. Unknown production deployment conditions are explicitly marked `unknown`. Reference traceability to commits, source files, scripts, and archived benchmark JSONs is consolidated in **Appendix A**.

1. **Dependency-Hypergraph Cut Formalism & Worked Audit:** Rather than relying on pairwise dependency overlap—which fails transitivity and does not define a valid partition—we formalize minimum compromise cuts via a component–dependency hypergraph and apply it concretely to show why shared-host `v10.5.0` collapses to $\kappa_{\mathrm{host}} = 1$ (both via shared host kernel/memory and unilateral recovery key rotation).
2. **Symmetric Multi-Domain Protocol (`v10.6.0`):** We harden operational governance by isolating continuity witnesses (`2-of-3`) and an independent approval/binary transaction parser across separate OS processes and distinct runtimes (Python, Rust, and Node.js), enforcing mutual `(Recovery + Approval)` co-authorization on both policy rotation and integrity-fault remediation while preserving monotonic nonce/velocity high-water marks, and binding funds on Bitcoin Layer 1 via `2-of-2` P2WSH scripts.
3. **Scope-Separated Formal Bounds, Cross-Parser Differential Fuzzing & External Gates:** Using Z3 (`QF_LIA`), we verify five single-domain safety obligations (`unsat`), two reachability/bound witnesses (`sat`), and seven direct multi-process observed state transitions (`[sat, unsat]`), proving tightness at modeled bound $\kappa_{\mathrm{model}} = 2$; additionally, we execute a deterministic `1,000`-case cross-runtime differential fuzzing pass over SegWit raw transactions, BIP-174 PSBTs, canonical JSON, signatures, and safe-integer bounds across Python, Rust, and Node.js—while transparently documenting remaining physical isolation ($\kappa_{\mathrm{host}} = 1$ locally), hardware custody (`NIST P-256` local enclave mismatch), and independent external audit gates for $\kappa_{\mathrm{deploy}} \ge 2$.

---

## 2. Threat Model, Dependency Hypergraph, and Related Work

### 2.1 Why Pairwise Component Grouping Fails

Let $\mathcal{C}$ denote the finite set of logical wallet-governance components, and let $\mathcal{R}$ denote the set of underlying operational, software, cryptographic, and administrative root dependencies (physical OS kernel and RAM, user privileges, filesystem volumes, cryptographic runtime libraries, key stores, human operators, and recovery authorities). Each component $c \in \mathcal{C}$ relies on a non-empty dependency subset $\mathcal{S}(c) \subseteq \mathcal{R}$.

Grouping components by non-empty dependency intersection ($u \sim v \iff \mathcal{S}(u) \cap \mathcal{S}(v) \neq \emptyset$) is mathematically unsound for computing fault cuts. While $\sim$ is reflexive and symmetric, it is **not transitive**: if $\mathcal{S}(u) = \{d_1\}$, $\mathcal{S}(v) = \{d_1, d_2\}$, and $\mathcal{S}(w) = \{d_2\}$, then $u \sim v$ and $v \sim w$ yet $\mathcal{S}(u) \cap \mathcal{S}(w) = \emptyset$. Thus $\sim$ is only a tolerance relation and induces no valid partition; conversely, taking its transitive closure over-collapses components $u$ and $w$ that share no common single-point failure.

### 2.2 Dependency Hypergraph and Minimal Covering Cut ($\kappa$)

We therefore model overlapping dependencies, common-mode failures, and asymmetric administrative authority using a **dependency hypergraph** $\mathcal{H} = (\mathcal{C}, \mathcal{E})$ generated by underlying root dependencies $d \in \mathcal{R}$:

$$\Phi(d) = \{ c \in \mathcal{C} : d \in \mathcal{S}(c) \}, \qquad \mathcal{E} = \{ \Phi(d) : d \in \mathcal{R},\ \Phi(d) \neq \emptyset \}$$

Each hyperedge $\Phi(d)$ represents the exact blast radius of failing or compromising root dependency $d$. Let $\mathcal{M}_{\mathrm{bad}} \subseteq 2^{\mathcal{C}}$ denote the family of **minimal compromise sets** (minimal cut sets of the authorization/lifecycle gate [8]) whose combined subversion suffices to authorize an unintended spend or unilateral governance takeover. A subset of root failures $D' \subseteq \mathcal{R}$ induces system compromise iff its combined blast radius covers some $M \in \mathcal{M}_{\mathrm{bad}}$. Define the **minimum dependency cut** $\kappa$ as:

$$\kappa = \min \Big\{ |D'| : D' \subseteq \mathcal{R},\ \exists M \in \mathcal{M}_{\mathrm{bad}} \text{ such that } M \subseteq \bigcup_{d \in D'} \Phi(d) \Big\}$$

By hypergraph duality, for any fixed target set $M \in \mathcal{M}_{\mathrm{bad}}$, the covering condition $M \subseteq \bigcup_{d \in D'} \Phi(d)$ holds iff $\forall c \in M,\ D' \cap \mathcal{S}(c) \neq \emptyset$. Computing $\kappa$ is therefore equivalent to solving **Minimum Hitting Set** over the component-dependency hyperedges $\{\mathcal{S}(c) : c \in M\}$ (equivalently Minimum Set Cover), which is NP-hard in general [12]. For practical wallet-governance topologies where $|\mathcal{C}| \lesssim 15$ and $|\mathcal{R}| \lesssim 25$, however, exact branch-and-bound or SMT enumeration computes minimal cuts in milliseconds.

To prevent conflating protocol design with host assumptions, we distinguish three cut quantities throughout:
- **Shared-Host Cut ($\kappa_{\mathrm{host}}$):** Effective cut when all active processes share one workstation OS kernel, user account, or disk.
- **Modeled Protocol Cut ($\kappa_{\mathrm{model}}$):** Conditional cut proven in SMT under idealized domain-isolation axioms.
- **Deployed Cut ($\kappa_{\mathrm{deploy}}$):** Operational cut realized only when physical hosts, HSMs, and administrative organizations instantiate disjoint hyperedges $\Phi(d)$ in production (`unknown` from static repository inspection alone).

### 2.3 Separating Wallet-Side Governance from Bitcoin Layer-1 Consensus

Wallet-side enforcement and Bitcoin Layer-1 consensus enforce fundamentally different rules:
- **Wallet-side governed path (`[Observed]`):** Verifies `C && I && P && F && ~K`, hybrid `ML-DSA`/`SLH-DSA` + ECDSA signatures bound to policy epoch and intent digest, spend/velocity bounds, UTXO input commitments, monotonic timestamps, and witness continuity. Software governance alone *cannot* stop an external adversary who already holds consensus-valid Layer-1 spend keys from broadcasting directly to the Bitcoin network (`prevents_onchain_exposed_key_spend = False`).
- **Bitcoin Layer-1 consensus (`[Observed]`):** Validates only Bitcoin Script execution. Encoding a `2-of-2` P2WSH script (`wsh(multi(2, pub_a, pub_b))`) forces Layer-1 consensus itself to reject single-signer transactions even if host wallet software is bypassed, while post-quantum approval checks, daily velocity limits, and epoch rules remain strictly wallet-side controls.

### 2.4 Related Work: Fault Trees, Attack Graphs, BFT Custody, and Hypergraphs

System reliability engineering characterizes systemic vulnerabilities via **Fault Tree Analysis (FTA)** and **minimal cut sets (MCS)**—identifying smallest combinations of basic failures inducing a top failure event, alongside dual minimal path sets [8]. **Attack graphs** extend reachability analysis to multi-step adversarial privilege escalation using symbolic state exploration and minimal defense-hardening cuts [9]. Both formalisms demonstrate that common-cause dependencies collapse apparent multi-gate redundancy to cut size $1$. In distributed protocols, **Byzantine Fault Tolerance (BFT)**—originating with Lamport, Shostak, and Pease [10] and operationalized with proactive recovery in PBFT [11]—bounds safety and liveness under independent replica failures ($n \ge 3f + 1$), yet fails silently when replicas share common-mode OS kernels, C libraries, or unguarded recovery keys. **Hypergraph combinatorics** [12] and **hypergraph resilience / hitting-set recovery** [13, 14] generalize pairwise graphs to multi-component shared infrastructure hyperedges, matching the structural cut analysis required for multi-domain wallet custody.

---

## 3. Baseline Resilience Audit & Worked Hypergraph Cut Analysis

### 3.1 Evolution from Pre-Remediation Baseline (`v10.4.2` Stack) to `v10.5.0` (`[Observed]`)

Comparing the earlier validation baseline against the `v10.5.0` cryptographic failure resilience (CFR) release clarifies what software hardening accomplished and what single-host/governance cuts remained:

- **Pre-CFR Validation Baseline (`[Observed]`):** Introduced matched latency/conformance evaluations, an abstract safety SMT model (`15/15` safety obligations, `3/3` nonvacuity checks, `11/11` trace matches), and single-wallet regtest PSBT dry runs. However, intent and recovery quorums defaulted to classical `Ed25519`/`secp256k1`, unpinned post-quantum keys were accepted unless explicitly allowlisted, a single witness file could brick recovery under primary-store integrity fault (`T=1`), and all verification executed in one Python process.
- **`v10.5.0` CFR Release (`[Observed]`):** Hardened in-process software verification across six dimensions: (1) FIPS 204/205 post-quantum quorums with non-downgrade locks; (2) enrolled signing-key allowlist pinning; (3) context-bound hybrid signatures binding network, transaction commitments, algorithms, hashed keys, policy epoch, and intent digest; (4) full UTXO input commitments and monotonic explicit caller clocks; (5) `M-of-N` witness quorums plus two-phase integrity remediation (`T=1 -> 0` while holding containment `K=1`); and (6) an extended CFR SMT model (`9/9` safety `unsat`, `4/4` liveness `sat`).

Despite these gains, source inspection of `v10.5.0` identified **three structural governance weaknesses** alongside single-host execution:
1. **Unilateral Recovery Takeover (`Domain R`):** The recovery quorum could unilaterally rotate active intent approvers and trigger `T=1` integrity remediation without co-authorization from the operational approval domain (`I`).
2. **Watermark Reset Risk under `T=1` Corruption:** If the primary JSON ledger was missing or corrupt upon reopening (`T=1`), remediation could reset `last_nonce` and `rolling_spent_sats` to zero when witness checkpoints lacked persisted high-water marks.
3. **Unchecked Quorum Witness Configuration:** Witness quorum initialization checked distinct paths rather than distinct integrity keys, and factory validation did not recursively inspect child witnesses inside composite quorums.

### 3.2 Worked Hypergraph Cut Example Across Architectures (`[Modeled]` / `[Observed]`)

To make Definition 1 concrete rather than axiomatic, let the component universe be:

$$\mathcal{C} = \{ c_{\mathrm{sign},A},\, c_{\mathrm{pq}},\, c_{\mathrm{gov}},\, c_{\mathrm{led},A},\, c_I,\, c_{\mathrm{parser},B},\, c_{\mathrm{led},B},\, c_{W_1},\, c_{W_2},\, c_{W_3},\, c_R \}$$

representing classical/custody Signer A ($c_{\mathrm{sign},A}$), PQ tx co-signer ($c_{\mathrm{pq}}$), execution governor ($c_{\mathrm{gov}}$), primary ledger ($c_{\mathrm{led},A}$), intent approver ($c_I$), independent binary PSBT parser ($c_{\mathrm{parser},B}$), secondary ledger ($c_{\mathrm{led},B}$), three continuity witnesses ($c_{W_1..W_3}$), and recovery authority ($c_R$). Minimal compromise sets for unauthorized spend, unilateral key rotation, or `T=1` watermark rollback are:
- In **`v10.5.0`**: $\mathcal{M}_{\mathrm{bad}}^{(10.5)} = \{ \{c_{\mathrm{gov}}\},\ \{c_{\mathrm{sign},A}, c_{\mathrm{pq}}, c_I\},\ \{c_R\},\ \{c_{\mathrm{led},A}, c_{W_1}, c_{W_2}\} \}$ (note `{c_R}` is a singleton takeover set and `{c_gov}` bypasses in-process verification).
- In **`v10.6.0` Multi-Domain Design**: $\mathcal{M}_{\mathrm{bad}}^{(10.6)} = \{ \{c_{\mathrm{gov}}, c_I\},\ \{c_R, c_I\},\ \{c_{\mathrm{led},A}, c_{\mathrm{led},B}\} \}$ (governor + Domain B approval for spend; Recovery + Domain B for rotation; both primary + secondary ledgers for silent watermark reset, while `{c_W1, c_W2, c_ledA}` alone is still blocked on Domain B floors).

Table 1 lists the exact dependency sets $\mathcal{S}(c)$, resulting hyperedges $\Phi(d)$, and computed minimum cuts across three configurations:

| Component $c \in \mathcal{C}$ | Baseline `v10.5.0` Dependencies $\mathcal{S}_{10.5}(c)$ | Prototype `v10.6.0` (Localhost) $\mathcal{S}_{10.6\text{-loc}}(c)$ | Target Separated Deployment $\mathcal{S}_{\mathrm{deploy}}(c)$ |
| --- | --- | --- | --- |
| $c_{\mathrm{sign},A}$ (Signer A) | $\{d_{\mathrm{host}},\, d_{\mathrm{py\_lib}},\, d_{\mathrm{key},A}\}$ | $\{d_{\mathrm{ws}},\, d_{\mathrm{ipc\_sigA}},\, d_{\mathrm{key},A}\}$ | $\{d_{\mathrm{host},A},\, d_{\mathrm{hsm},A},\, d_{\mathrm{admin},A}\}$ |
| $c_{\mathrm{pq}}$ (PQ Signer) | $\{d_{\mathrm{host}},\, d_{\mathrm{py\_lib}},\, d_{\mathrm{key},pq}\}$ | $\{d_{\mathrm{ws}},\, d_{\mathrm{ipc\_sigPQ}},\, d_{\mathrm{key},pq}\}$ | $\{d_{\mathrm{host},A},\, d_{\mathrm{hsm},A},\, d_{\mathrm{admin},A}\}$ |
| $c_{\mathrm{gov}}, c_{\mathrm{led},A}$ (Domain A) | $\{d_{\mathrm{host}},\, d_{\mathrm{py\_lib}},\, d_{\mathrm{disk}}\}$ | $\{d_{\mathrm{ws}},\, d_{\mathrm{proc},A}\}$ *(+ Rust cross-check)* | $\{d_{\mathrm{host},A},\, d_{\mathrm{admin},A}\}$ *(+ Rust verifier)* |
| $c_I, c_{\mathrm{parser},B}, c_{\mathrm{led},B}$ (Domain B) | $\{d_{\mathrm{host}},\, d_{\mathrm{py\_lib}},\, d_{\mathrm{key},I}\}$ *(no off-host parser)* | $\{d_{\mathrm{ws}},\, d_{\mathrm{proc},B},\, d_{\mathrm{key},B}\}$ *(Node.js)* | $\{d_{\mathrm{host},B},\, d_{\mathrm{hsm},B},\, d_{\mathrm{admin},B}\}$ |
| $c_{W_k}$ ($k=1,2,3$) | $\{d_{\mathrm{host}},\, d_{\mathrm{disk}},\, d_{\mathrm{wit\_key},k}\}$ *(non-distinct key allowed)* | $\{d_{\mathrm{ws}},\, d_{\mathrm{proc},W_k},\, d_{\mathrm{hmac},k}\}$ | $\{d_{\mathrm{host},W_k},\, d_{\mathrm{hmac},k}\}$ |
| $c_R$ (Recovery Quorum) | $\{d_{\mathrm{key},R},\, d_{\mathrm{admin},R}\}$ | $\{d_{\mathrm{key},R},\, d_{\mathrm{admin},R}\}$ | $\{d_{\mathrm{hsm},R},\, d_{\mathrm{admin},R}\}$ |

Evaluating $\Phi(d) = \{c \in \mathcal{C} : d \in \mathcal{S}(c)\}$ both analytically and via our exact branch-and-bound solver (verifying the non-transitivity counterexample $u \sim v \land v \sim w \not\implies u \sim w$ and enumerating all minimal cuts in `< 0.1 ms` per topology) yields the solved minimum cut constructively in each regime:

1. **Baseline `v10.5.0` ($\kappa_{\mathrm{host}} = 1$, `5` size-1 cuts, solved in `0.0243 ms`):**  
   Multiple single-root hyperedges cover minimal compromise sets directly—$\Phi(d_{\mathrm{host}})$ covers `9` components including $c_{\mathrm{gov}}$ and $c_I$, while $\Phi(d_{\mathrm{key},R}) = \{c_R\} \in \mathcal{M}_{\mathrm{bad}}^{(10.5)}$. Thus $\kappa_{\mathrm{host}} = 1$.
2. **Localhost `v10.6.0` Prototype ($\kappa_{\mathrm{host}} = 1$ over $\mathcal{R}_{10.6\text{-loc}}$; $\kappa_{\mathrm{model}} = 2$ over pruned $\mathcal{R}'$):**  
   Process isolation eliminates shared Python heap/parser hyperedges ($\Phi(d_{\mathrm{proc},A}) \cap \{c_I, c_{\mathrm{parser},B}, c_{\mathrm{led},B}\} = \emptyset$) and joint co-auth eliminates $\{c_R\}$ from $\mathcal{M}_{\mathrm{bad}}$. Over the full localhost dependency set $\mathcal{R}_{10.6\text{-loc}}$, however, the shared workstation kernel root $d_{\mathrm{ws}}$ still induces a singleton cut ($\Phi(d_{\mathrm{ws}}) \supseteq \{c_{\mathrm{gov}}, c_I\}$), giving $\kappa_{\mathrm{host}} = 1$. Pruning only the shared workstation root ($\mathcal{R}' = \mathcal{R}_{10.6\text{-loc}} \setminus \{d_{\mathrm{ws}}\}$) leaves no singleton cover in $\mathcal{R}'$ and yields exact minimal cuts of cardinality $2$ (such as $\{d_{\mathrm{proc},A}, d_{\mathrm{proc},B}\}$ and $\{d_{\mathrm{key},R}, d_{\mathrm{proc},B}\}$), confirming $\kappa_{\mathrm{model}} = 2$.
3. **Target Separated Deployment & Extended Infrastructure Controls ($\kappa_{\mathrm{deploy}} = 2$ `[Modeled]` vs. Common-Mode Collapse `1`):**  
   Replacing $d_{\mathrm{ws}}$ with distinct physical hosts, HSM/TEE custody roots (`d_hsm_A`, `d_hsm_B`, `d_hsm_R`), and independent organizational administrators (`d_admin_A`, `d_admin_B`, `d_admin_R`) computes $\kappa_{\mathrm{deploy}} = 2$ constructively (`18` size-2 cuts across `15` infrastructure roots, even when also including out-of-protocol Layer-1 dual-key extraction $\{c_{\mathrm{sign},A}, c_I\}$). Under these separation assumptions, the extended deployment hypergraph reaches $\kappa_{\mathrm{deploy}} = 2$; injecting any single common-mode infrastructure root—shared cloud IAM (`d_cloud_IAM`), shared software supply chain (`d_supply_chain`), a shared administrator (`d_admin_shared`), or a shared unverified HSM vendor/firmware root (`d_hsm_shared`)—immediately collapses the solved minimum cut back to **`1`**.

---

## 4. Multi-Domain Strengthening Architecture (`v10.6.0`)

To realize $\kappa_{\mathrm{model}} = 2$ in software offline and prepare for $\kappa_{\mathrm{deploy}} \ge 2$ while keeping Layer-1 Bitcoin semantics explicit, `v10.6.0` implements four architectural mechanisms alongside the `v10.5.0` CFR controls:

```mermaid
flowchart LR
    U["Human / Policy Operators"] --> DA
    U --> DB
    U --> DR

    subgraph DA["Domain A: Coordinator & Signer A"]
      GOV["Execution Governor (Multi-Domain Policy)"]
      SA["Isolated Signer Boundary A (IPC)"]
      L1A["Regtest Wallet A (priv_a, pub_b)"]
    end

    subgraph DB["Domain B: Independent Node.js Daemon (IPC)"]
      PSBT["Binary SegWit Raw-Tx & BIP-174 PSBT Parser"]
      LED_B["Independent Domain B Ledger (nonce, spent, epoch)"]
      SIGN_B["ML-DSA-65 / Ed25519 Keys + Regtest Wallet B"]
    end

    subgraph DW["Domain W: 2-of-3 Process Witnesses (IPC)"]
      W1["Witness 1 (hmac_1)"]
      W2["Witness 2 (hmac_2)"]
      W3["Witness 3 (hmac_3)"]
    end

    subgraph VER["Cross-Runtime Consensus Check"]
      PY["Python Verifier"]
      RS["Pure-Rust Verifier"]
      JS["Node.js Verifier"]
    end

    DR["Domain R: Recovery Quorum"] -->|Co-Auth w/ Domain B| GOV
    DB -->|QuorumIntent + Co-Auth| GOV
    DA <--> VER
    DB <--> VER
    DA <--> DW
    L1A -->|"Partial PSBT A"| L1C["Bitcoin Core Regtest (-networkactive=0): 2-of-2 P2WSH"]
    DB -->|"Partial PSBT B"| L1C
```

### 4.1 OS-Process Witness & Approval/Parser Isolation
- **Witness Quorum Isolation:** Each witness checkpoint (`W_1..W_3`) runs inside an independent subprocess accessible solely via permissioned Unix domain sockets (`0o600`), preventing the coordinator from directly inspecting witness HMAC keys or files. Composite quorum construction rejects shared integrity keys across child leaves, and factory validation recursively enforces directory separation outside primary state and key distinctness.
- **Independent Domain B & Binary Parsing:** Domain B runs in an independent Node.js daemon maintaining its own atomic persistent ledger (`nonce`, `rolling_spent_sats`, `seen_request_ids`, signed `policy_epoch` history to prevent equivocation). Rather than trusting JSON summaries generated by Domain A, Domain B independently parses binary SegWit raw transactions and BIP-174 PSBTs (decoding Bech32/Bech32m output scripts and checking `witness_utxo` input values) so destination or amount spoofing fails immediately (`RAW_TX_OUTPUT_MISMATCH`).

### 4.2 Symmetric Cross-Domain Co-Authorization & Non-Wiping `T=1` Floors
- **Non-Downgrade Policy Locks:** Multi-domain policies lock mandatory cross-domain checks on both policy rotation and `T=1` remediation; both Python validation and the Node.js Domain B daemon reject proposals attempting to relax either lock.
- **Domain-Separated Joint Signatures:** Policy rotations and `T=1` integrity remediation verify domain-separated Recovery quorum (`R`) signatures **together with** domain-separated Approval (`B`) co-signatures. Unilateral Recovery-only rotation or remediation fails closed.
- **Monotonic High-Water-Mark Continuity:** Continuity witness checkpoints persist `last_tx_nonce` and `rolling_spent_sats`. During `T=1` remediation after primary state corruption, recovery computes monotonic ceilings $\max(\text{in-memory},\, \text{surviving witnesses},\, \text{Domain B attested floors})$ and Domain B refuses to co-sign any regressive floor below its observed ledger watermarks.

### 4.3 Hardware-Ready Signer Boundary & Cross-Runtime Unanimity
- **Signer Custody Protocol:** Spending keys live inside an isolated signing process behind an HSM/enclave-compatible digest-signing boundary whose metadata explicitly reports `hardware_rooted = False` until backed by physical hardware. A companion macOS CryptoKit capability check confirms Secure Enclave APIs support `NIST P-256 ECDSA` only (not current `secp256k1` / `ML-DSA-65` wallet-governance algorithms) with no hardware attestation performed—leaving certified hardware custody explicitly open.
- **Unanimous Cross-Runtime Consensus:** Before finalizing execution, the cross-runtime verifier requires unanimous agreement across Python, a pure-Rust commitment/bounds binary (built with `--locked` crates `sha2` and `serde_json` and clean under strict Rust linting), and Node.js (`--verify-only`) on canonical JSON serialization, double-SHA256 transaction commitments, input/output digests, satoshi conservation, policy velocity bounds, and cryptographic signatures—with standards crypto fallbacks (`cryptography`, OpenSSL $\ge 3.5$, pure-Python `ecdsa`, and portable `Ed25519`).

---

## 5. Formal Verification, Bounded Trace Conformance, and Experimental Results

### 5.1 Z3 Protocol Safety, Liveness, and Verification Scope (`[Observed]` / `[Modeled]`)

We formalize the multi-domain state machine in Z3 `QF_LIA` (`v10.6.0` multi-domain SMT specification), explicitly modeling fault flags for Domain A (`Comp_A`), Domain B (`Comp_B`), Recovery (`Comp_R`), and compromised witness count (`Comp_W_cnt` $\in \{0..3\}$), alongside domain soundness axioms (`uncompromised` domains refuse unauthorized consent and watermark regression).

Two verification boundaries must be stated transparently:
- **Conditioned protocol cut ($\kappa_{\mathrm{model}} = 2$) vs. shared-host cut ($\kappa_{\mathrm{host}} = 1$):** The `5/5` safety proofs verify $\kappa_{\mathrm{model}} = 2$ *given* the hyperedge separation encoded in Table 1's target configuration; whenever components share an OS root ($d_{\mathrm{ws}}$), Section 3.2 constructively recovers $\kappa_{\mathrm{host}} = 1$.
- **Bounded differential trace conformance vs. full refinement:** Concrete conformance scripts project observed runtime state tuples (containment, fault status, sequence counters, epochs, nonces, rolling spend) onto SMT transitions via an explicit state abstraction map $\alpha$ across the earlier containment (`11/11`) and hardened CFR (`6/6`) models **as well as directly across `7` live multi-process transitions (`7/7` `[sat, unsat]`) matching the multi-domain $\kappa_{\mathrm{model}} = 2$ SMT model** (nominal spend, 1-of-3 witness daemon termination, unilateral Recovery rotation denial, primary-store corruption latching `T=1`, joint `(R + B)` `T=1` remediation preserving `txn_nonce=2` and `spent=150000`, Phase 2 containment recovery, and authorized `(R + B)` epoch rotation). Bounded trace conformance demonstrates that observed multi-domain executions satisfy the symbolic specification rather than proving general mechanized program refinement across Python, Rust, and Node.js.

| Verification Model / Trace | Properties Verified (`[Observed]`) | Z3 `4.16.0` Outcome | Scope & Assumptions (`[Modeled]`) |
| --- | --- | --- | --- |
| Containment Model | Initiation, inductive invariant, denial non-mutation, containment lock, advisory non-interference | `15/15` `unsat`, `3/3` `sat` | Symbolic transition relation assuming atomic commit |
| Hardened CFR Model | Classical break vs. PQ quorums/pinning, hybrid/UTXO/clock binding, two-phase `T=1` remediation & recovery | `9/9` `unsat`, `4/4` `sat` | Abstract symbolic model isolating classical break from PQ quorums |
| Multi-Domain $\kappa_{\mathrm{model}} = 2$ Model | Single-domain compromises (`Comp_A`, `Comp_B`, `Comp_R`, `Comp_W_cnt=1`), watermark preservation on `T=1`, `1`-witness outage liveness, and `Comp_A && Comp_B` collusion witness | `5/5` safety `unsat`, `2/2` liveness/bound `sat` | Proves $\kappa_{\mathrm{model}} = 2$ *conditionally* on disjoint domain separation and signature unforgeability |
| Deployment-Gate Architecture Model ($\kappa_{\mathrm{deploy}} = 2$) | Separate physical hosts (`host_A/B/R/W1..3`), HSM/TEE vertices (`hsm_A/B/R`), org admins (`admin_A/B/R`), raw L1 key non-extraction across enforced HSMs, and 4 single-root common-mode collapses (`cloud_IAM`, `supply_chain`, `shared_admin`, `shared_hsm_vendor`) | `3/3` safety `unsat`, `7/7` witness/collapse `sat` (`5/5` hypergraph cuts) | `[Modeled]`, not proven in production: under stated isolation axioms the design reaches $\kappa_{\mathrm{deploy}} = 2$; any single common-mode root collapses cut to `1` |
| Multi-Domain Observed Trace Checker | Live multi-process governor + Node Domain B + `2-of-3` witness + isolated signer transitions projected via $\alpha$ vs. multi-domain SMT model (`7/7`), plus earlier containment (`11/11`) and CFR (`6/6`) traces | `7/7`, `11/11`, & `6/6` exact (`sat, unsat`) | Bounded trace conformance; preserves `txn_nonce=2`, `spent=150000` under 1-witness outage and `T=1` primary corruption |

### 5.2 Cross-Runtime Differential Fuzzing & Parser Hardening (`[Observed]`)

To test whether independent parser implementations introduce subtle divergence or silent acceptance bugs beyond hand-written unit fixtures, we ran a deterministic `1,000`-case cross-runtime differential fuzzing pass (`seed = 10601`) streaming NDJSON test batches simultaneously through Python, the pure-Rust binary (`--batch`), and the Node.js Domain B verifier (`--verify-only --batch`) in `20.299 s`:

- **Parser Bugs Identified & Fixed Prior to Benchmarking (`[Observed]`):** Constructing malformed fuzz cases uncovered two silent permissive behaviors in the initial Node.js binary parser: (1) Node's `Buffer.from(hex, "hex")` silently truncated on non-hex suffixes (`deadbeefzz`) rather than throwing; and (2) BIP-174 `witness_utxo` extraction converted `u64` amounts via `Number(lowAmount)` without asserting `Number.isSafeInteger`, creating a float64 rounding risk above $2^{53} - 1$. Both checks were hardened fail-closed (alongside `vin/vout >= 1` checks and strict hex/base64 validation).
- **Seeded Corpus Breakdown (`1,000` cases):** `400` randomly generated valid transactions (`1..4` inputs, `1..4` outputs mixing Bech32 `v0` P2WPKH/P2WSH and Bech32m `v1` P2TR addresses, split evenly across SegWit raw transactions and BIP-174 base64 PSBTs, plus ASCII/escaped-quote/BMP/astral Unicode request strings) achieved **`400/400` unanimous agreement** and **`0` digest mismatches** across all three runtimes.
- **Adversarial Mutations (`600` cases, `50` per family across `12` families):** Covered satoshi conservation tampering, tx/input/output/intent commitment tampering, `secp256k1` and `Ed25519` signature bitflips, binary raw-tx output amount and scriptPubKey address substitution, PSBT `witness_utxo` tampering, malformed binary/hex/base64 truncation, and $> 2^{53} - 1$ integer overflows. All **`600/600` mutated inputs were rejected (`0` silent false accepts)** under cross-runtime verification (`50/50` across all three runtimes on the `5` commitment/conservation families and integer overflow; `50/50` across Python and Node.js on the `2` asymmetric signature families cleanly omitted from the Rust commitment binary; and `50/50` caught by Node.js's binary parser on the `4` raw-tx/PSBT families).

### 5.3 Offline Regtest `2-of-2` P2WSH & Full Test Suite Results (`[Observed]`)

Running the isolated regtest demonstration against a fresh, network-disabled Bitcoin Core `v30.2.0` daemon (`-regtest -networkactive=0`) using separate single-key descriptor wallets (`signer_a` holding only key A, `signer_b` holding only key B, and watch-only `coord` holding `wsh(multi(2, pub_a, pub_b))`) established:
- Domain B rejected a spoofed output against the real BIP-174 PSBT (`RAW_TX_OUTPUT_MISMATCH`).
- Signing by `signer_a` alone or `signer_b` alone produced incomplete PSBTs (`complete: false`).
- Following unanimous cross-runtime agreement and multi-domain governor authorization over a `2-of-3` witness quorum, combining both partial PSBTs finalized cleanly (`combined_2of2_complete: true`) and passed `testmempoolaccept` (`allowed: true`) with zero network broadcast, empty mempool, unchanged UTXO state, and full temporary-directory cleanup.

Table 2 summarizes local `v10.6.1` verification runs (`Python 3.13.13`, `Rust 1.93.1 --locked`, `Z3 4.16.0`, `Node v24.3.0`, `OpenSSL 3.6.3`, `CMake/AppleClang`):

| Verification Suite | Outcome | Scope / Notes |
| --- | --- | --- |
| Multi-domain prototype & `v10.6.1` empirical suites | **`10 passed, 0 skipped`** | Covers OpenSSL/ECDSA fallbacks, composite witness guards, cross-process IPC + Rust + Node (`ML-DSA-65` and portable `Ed25519`), `(R + B)` rotation/`T=1` watermarks, Z3 models/traces, regtest `2-of-2` P2WSH, hypergraph cut solver, Node edge cases, `180`-case pytest fuzz subset, and `7`-step Phase 6 trace |
| Rust core & verifier (`v10.6.1`) | **`40 passed, 0 failed`** | `cargo fmt --check`, strict `clippy -D warnings`, `--locked` build with `--batch` mode, and `28 + 7 + 5` tests |
| Metadata & v9.3 governance suites | **`17 passed` (`1 + 16`), `1 skipped`** | Verifies `10.6.1` version parity across runtimes; `FastAPI` route test skipped locally |
| Full repository Python suite | **`1423 passed, 16 skipped, 0 failed`** | Local `miniforge3` environment lacks `cryptography` (`13` guarded skips exercised via GitHub Actions `cryptography>=45.0.0`, plus `3` optional integration skips) |
| C++ provenance build & test | **`1/1 passed`** | `CMake` / `CTest` at `VERSION 10.6.1` |
| Cross-runtime `1,000`-case fuzzer & `bitcoind` smoke checks | **`1000/1000` & `allowed: true, broadcast: false`** | Deterministic fuzzer (`400` valid, `600` mutated, `0` false accepts) + isolated `bitcoind v30.2.0` single-node and `2-of-2` P2WSH dry-runs |

Note on latency measurements (`[Observed]`): in archived Phase 5D matched-control measurements, in-process `v10.5.0` witness evaluation recorded `6.092 ms` median vs. `5.687 ms` baseline across 210 local observations (`Darwin arm64`); localhost subprocess IPC adds daemon communication overhead excluded from comparative latency claims because localhost sockets do not represent distributed production networks.

---

## 6. Residual Limitations, Open External Gates, and Conclusion

1. **Acceptance Criteria & $\kappa_{\mathrm{host}}$ vs. $\kappa_{\mathrm{model}}$ Disposition:** Within the modeled protocol and offline multi-runtime testbed ($\kappa_{\mathrm{model}} = 2$), no single logical domain compromise (`Comp_A`, `Comp_B`, `Comp_R`, or `1-of-3` witness fault) enables unauthorized spends, lock relaxation, or watermark erasure, while `(R + B)` remediation followed by `R` recovery safely restores operations after primary-store corruption. On one local workstation sharing an OS root ($d_{\mathrm{ws}}$), execution remains $\kappa_{\mathrm{host}} = 1$.
2. **Physical Host, Cloud, and Administrative Separation (`Proposed / Modeled`; protocol cross-VM `Observed`, production realization `unknown`):** Both our extended dependency-hypergraph model (`deploy_separated_isolated`: $\kappa_{\mathrm{deploy}} = 2$) and infrastructure SMT specification (`3/3` safety `unsat`, `7/7` witness/collapse `sat`) establish conditionally that *under stated physical-host, HSM/TEE custody, and independent-administrator isolation axioms*, the design reaches $\kappa_{\mathrm{deploy}} = 2$ (`Modeled`, not proven), while any single common-mode root (`d_cloud_IAM`, `d_supply_chain`, `d_admin_shared`, `d_hsm_shared`) collapses the cut to `1`. Furthermore, upgrading witness/signer/Domain B IPC from localhost `AF_UNIX` to mutual TLS (`>= 1.2`) + monotonic `HMAC-SHA256` network sockets yielded **`[Observed]`** cross-OS execution (`Darwin-arm64` host Domain A + 2 witnesses ↔ `Linux aarch64` VM Domain B + Witness 3: `3/3` auth negative rejections, `7/7` SMT trace matches, `20` valid + `10` spoofed network Domain B checks, and cross-runtime fuzzing). Because a single workstation running a local hypervisor/VM still shares physical hardware and one administrator (`same_physical_hypervisor_and_operator = True`), cross-VM execution demonstrates network protocol operation across hosts rather than $\kappa_{\mathrm{deploy}} \ge 2$ (`proves_kappa_deploy_ge_2 = False`), which depends on external organizational and key-ceremony separation.
3. **Protocol-Compatible Hardware Custody & Attestation (`Proposed / Modeled`; device-local P-256 `Observed`, `Gate #3` open):** The deployment SMT model explicitly incorporates distinct `HSM`/`TEE` failure vertices (`fail_hsm_A`, `fail_hsm_B`, `fail_hsm_R`), proving that raw Layer-1 spend keys remain unextractable even under dual software host compromise (`deploy_dual_host_fault_blocked_from_raw_l1_key_extraction`: `unsat`) *when* enforced distinct HSMs hold custody—whereas losing HSM enforcement or sharing a vendor vulnerability (`fail_shared_hsm_vendor`) collapses custody to size `1`. On Apple Silicon macOS, `SecureEnclaveP256Signer` implements `SignerAdapterProtocol` against real non-exportable `SecureEnclave.P256` hardware (`hardware_rooted = True`, DER signature verification passed and tampered digests rejected). However, this observation applies solely to that single local device, operates only on `NIST P-256` (incompatible with Bitcoin L1 `secp256k1` and Phase 5C `ML-DSA`/`SLH-DSA`/`Ed25519`), and provides no CA-chained remote manufacturer attestation (`remote_hardware_attestation_verified = False`). Production `Gate #3` therefore still requires certified HSMs, smartcards, or attested TEEs matching target protocol algorithms with verifiable remote attestation.
4. **Artifact Reproducibility vs. External Security Audit (`Gate #6`):** `v10.6.1` packages one-command parity checking (`scripts/reproduce_empirical.sh`), pinned Python dependencies (`requirements-repro.txt`), and a digest- and SHA-256-pinned multi-architecture container (`Dockerfile`, executing end-to-end with `--network=none`) alongside automated GitHub Actions jobs (`kappa2-multidomain` and `reproducible-container`) so any reviewer or clean-room runner can replicate all Z3, hypergraph, fuzzing, trace, and offline regtest measurements. While clean-room execution closes artifact reproducibility, the design, threat model, and verification scripts remain author-developed; achieving independent production assurance for $\kappa_{\mathrm{deploy}} \ge 2$ still requires an external third-party security audit of protocol boundaries, key/recovery ceremonies, and multi-runtime parser implementations.
5. **Bitcoin Layer-1 Consensus Boundary:** Local `ML-DSA`/`SLH-DSA` checks do not modify mainnet or regtest Bitcoin Script rules; long-term on-chain post-quantum security requires consensus-level upgrades (e.g., `BIP-360` P2MR or soft-forked PQ opcodes).

**Conclusion:** Elevating wallet governance from shared-host $\kappa_{\mathrm{host}} = 1$ to defensible multi-domain resilience requires structural hypergraph separation rather than algorithmic diversity inside one process: independent raw-transaction verification across runtimes, symmetric `(Recovery + Approval)` co-authorization across rotation and fault remediation, witness-backed high-water marks, Layer-1 `2-of-2` script enforcement, and explicit accounting of the physical, hardware, differential-fuzzing, and audit boundaries that govern real-world $\kappa_{\mathrm{deploy}}$.

---

## Declarations

- **Competing Interests & Funding:** Open-source research released under the `MIT` License; institutional/funding disclosures to be added upon submission.
- **Safety & Ethics Statement:** All experiments used strictly disposable offline regtest fixtures (`-networkactive=0`, `MAINNET_FORBIDDEN`); zero live Bitcoin nodes, production keys, or real assets were accessed.

---

## Acknowledgments
I thank Marcel Krüger for his careful reading of an earlier draft and for his influence on the geometric research that preceded this study. He identified that sharing a dependency is not, in general, a transitive relation, and suggested a hypergraph formulation to represent overlapping dependencies without forcing them into a partition. His feedback helped clarify the distinction between cryptographic diversity and structural independence, and sharpened the boundary between what the formal model establishes and what the prototype demonstrates. I’m grateful for the rigor and generosity he brought to the review. The final formulation, interpretation, and any remaining errors are my responsibility.

---

## AI Use Declaration

Microsoft Copilot was used in Microsoft Word to format tables and improve the clarity of author-written text. The research use of Google Antigravity and OpenAI’s ChatGPT is described below.

Google Antigravity assisted with development of the AILEE wallet prototype and with running the simulations reported in this study. OpenAI’s ChatGPT (Dot) served as a sounding board for examining threat-model assumptions, considering alternative interpretations, and clarifying the limits of the findings. The security claims are based on the stated assumptions, formal model, and recorded evaluation results. Claims about structural independence apply to the model and should not be read as evidence that the shared-host prototype demonstrated operational independence. The author made the final methodological and interpretive decisions, reviewed the final manuscript, and takes responsibility for the reported findings, accuracy, interpretation, and conclusions.

---

## Appendix A: Artifact Traceability and Reproducibility Mapping

All source files, formal models, archived JSON results, and Git references correspond to `dfeen87/AILEE-Trust-Layer` release `v10.7.0` (extending `v10.6.2` at `3b0866c`, `v10.6.1`, and merged `v10.6.0` at `3b7f5933f5b34b90dd288190dd2928c3676408af`), audited against `v10.5.0` (`d549711087006d459f8375061052377e64ed2052` / PR #113 `a43b32679ca11a687d1e64ebebb65d2411c1f124`) and PR #111 (`f375276b1fc5938a4dbfb608056d7575592725c2`).

| Paper Concept | Repository Artifact / Identifier (`v10.7.0`) |
| --- | --- |
| **Core Contracts, Pinning, & Advisory Non-Interference** | `ailee/domains/wallet_governance/contracts.py` (`WalletPolicyConfig`, `require_cross_domain_policy_transition`, `require_cross_domain_remediation`, `compute_inputs_commitment_hex`), `layers.py` (`Secp256k1EcdsaVerifier`, `check_enrolled_signing_keys`, `allow_geometric_veto = False`), `pqc_hybrid.py` (`StandardsPQVerifier`, `HybridBindingContext`) |
| **Governor, Policy Factory, & Composite Witness Checks** | `ailee/domains/wallet_governance/execution_governor.py` (`IndependentExecutionGovernor`, `create_kappa2_hardened_policy`, `simulate_external_consensus_broadcast`, `remediate_integrity_with_quorum`, `_validate_phase5c_witness`) |
| **Witness Quorum, Checkpoints, & Watermark Remediation** | `ailee/domains/wallet_governance/persistence.py` (`ContinuityCheckpoint.last_tx_nonce`, `.rolling_spent_sats`, `QuorumContinuityWitness.__init__`, `_remediate_governed_integrity`) |
| **Cross-Domain Co-Auth & Policy Locks** | `ailee/domains/wallet_governance/trust_separation.py` (`PHASE6_POLICY_COAUTH_DOMAIN`, `PHASE6_REMEDIATION_COAUTH_DOMAIN`, `plan_authorized_policy_transition`, `KAPPA2_CROSS_DOMAIN_LOCK_CANNOT_BE_RELAXED`) |
| **IPC Daemons, Custody Adapter, & Unanimous Verifier** | `ailee/domains/wallet_governance/domain_separation_ipc.py` (`ProcessWitnessDaemon`, `ProcessWitnessClient`, `DomainBProcessHandle`, `EphemeralMtlsBundle`, `SignerAdapterProtocol`, `ProcessIsolatedSigner`, `SecureEnclaveP256Signer`, `CrossRuntimeVerifier`) |
| **Node.js Domain B & Binary Raw-Tx / PSBT Parser** | `scripts/domain_b_approver_daemon.mjs` (`DOMAIN_B_REFUSES_POLICY_DOWNGRADE`, `DOMAIN_B_REFUSES_WATERMARK_REGRESSION`, `RAW_TX_OUTPUT_MISMATCH`, `DAILY_VELOCITY_LIMIT_EXCEEDED`, `--verify-only --batch`, `--tcp-host`/`--tls-*` mTLS+HMAC transport, safe-integer & hex/base64 checks) |
| **Pure-Rust Verifier** | `src/bin/ailee_commitment_check.rs` (`Cargo.toml` / `Cargo.lock` v10.7.0; `decode_hex` using `as_chunks::<2>()`, `--batch` NDJSON streaming) |
| **Hypergraph Solver, Fuzzer, Z3 Models & Trace Scripts** | `scripts/phase6_hypergraph_cut.py`, `scripts/phase6_differential_fuzz.py`, `verification/phase5e_containment.smt2` (`phase5e_check_model.py`, `phase5e_implementation_trace.py`), `verification/phase5f_cfr_hardened.smt2` (`phase5f_verify_cfr.py`, `phase5f_implementation_trace.py`), `verification/phase6_kappa2_multidomain.smt2` (`phase6_kappa2_verify.py`, `phase6_implementation_trace.py`), `verification/phase6_deploy_architecture.smt2` (`scripts/phase6_deploy_verify.py`), `scripts/phase6_cross_host_verify.py` |
| **Regtest Demos & Hardware Probe / Signer** | `scripts/phase6_isolated_regtest_smoke.py`, `scripts/phase6_regtest_multisig_demo.py`, `scripts/phase6_secure_enclave_capability.swift`, `scripts/phase6_secure_enclave_signer.swift` |
| **Archived Benchmark JSONs** | `benchmarks/phase5f_cfr_hardened_results.json`, `benchmarks/phase6_kappa2_multidomain_results.json`, `benchmarks/phase5f_observed_transition_results.json`, `benchmarks/phase6_regtest_2of2_multisig.json`, `benchmarks/phase6_hypergraph_cuts.json`, `benchmarks/phase6_deployment_modeled_results.json`, `benchmarks/phase6_cross_host_network_results.json`, `benchmarks/phase6_differential_fuzz_results.json`, `benchmarks/phase6_observed_transition_results.json` |
| **One-Command & Pinned Container Reproducibility** | `scripts/reproduce_empirical.sh`, `scripts/reproduce_empirical.py`, `requirements-repro.txt`, `Dockerfile` (`ubuntu:24.04` digest, SHA-256 Z3 `4.16.0` / Node `v24.3.0` / Bitcoin Core `v30.2`, Rust `1.93.1 --locked`, offline `--network=none` execution) |
| **Test Suites & CI Workflow** | `tests/test_kappa2_multidomain_prototype.py`, `tests/test_v10_6_1_empirical_validation.py`, `tests/test_release_metadata.py`, `tests/test_governance_v1.py`, `.github/workflows/ci.yml` (`kappa2-multidomain`, `reproducible-container`) |

### Reproducibility Commands
```sh
cargo fmt --all -- --check && cargo clippy --all-targets --all-features --locked -- -D warnings
cargo build --bin ailee_commitment_check --locked && cargo test --all-targets --locked --quiet
PYTHONPATH=. python3 -m pytest -v tests/test_kappa2_multidomain_prototype.py tests/test_v10_6_1_empirical_validation.py tests/test_release_metadata.py
PYTHONPATH=. python3 scripts/phase6_hypergraph_cut.py
PYTHONPATH=. python3 scripts/phase6_deploy_verify.py
PYTHONPATH=. python3 scripts/phase6_cross_host_verify.py --mode loopback-tls
PYTHONPATH=. python3 scripts/phase6_differential_fuzz.py --valid-cases 400 --mutations-per-family 50
PYTHONPATH=. python3 scripts/phase6_kappa2_verify.py
PYTHONPATH=. python3 scripts/phase6_implementation_trace.py
PYTHONPATH=. python3 scripts/phase6_regtest_multisig_demo.py
swift scripts/phase6_secure_enclave_capability.swift
```

---

## References

## References

1. Feeney Jr., D.M.: AILEE Trust Layer, v10.6.0 (commit `3b7f593`). Zenodo (2026). [https://doi.org/10.5281/zenodo.24985044](https://doi.org/10.5281/zenodo.24985044). GitHub release: [v10.6.0](https://github.com/dfeen87/AILEE-Trust-Layer/releases/tag/v10.6.0). Source repository: [AILEE Trust Layer](https://github.com/dfeen87/AILEE-Trust-Layer) (repository DOI: [https://doi.org/10.5281/zenodo.23271770](https://doi.org/10.5281/zenodo.23271770)).

2. Krüger, M., Feeney, D.: Cryptanalysis of Aperiodic Cut-and-Project Window Maps as Candidate One-Way Functions, Version 1. Zenodo (2026). [https://doi.org/10.5281/zenodo.20450437](https://doi.org/10.5281/zenodo.20450437).

3. Vesely, W.E., Goldberg, F.F., Roberts, N.H., Haasl, D.F.: Fault Tree Handbook (NUREG-0492). U.S. Nuclear Regulatory Commission, Washington, DC (1981).

4. Feeney Jr., D.M.: AILEE Trust Layer, v10.5.0 (audited baseline, commit `d549711`). Zenodo (2026). [https://doi.org/10.5281/zenodo.23093176](https://doi.org/10.5281/zenodo.23093176). This DOI is cited only as the archived record of the v10.5.0 baseline, not for v10.6.0.

5. Sheyner, O., Haines, J., Jha, S., Lippmann, R., Wing, J.M.: Automated generation and analysis of attack graphs. In: Proceedings of the 2002 IEEE Symposium on Security and Privacy (2002).

6. Lamport, L., Shostak, R., Pease, M.: The Byzantine generals problem. ACM Trans. Program. Lang. Syst. (1982).

7. Castro, M., Liskov, B.: Practical Byzantine fault tolerance. In: Proceedings of the USENIX Symposium on Operating Systems Design and Implementation (1999); Practical Byzantine fault tolerance and proactive recovery. ACM Trans. Comput. Syst. (2002).

8. Berge, C.: Hypergraphs: Combinatorics of Finite Sets. North-Holland Mathematical Library. North-Holland, Amsterdam (1989).

9. Shirdel, G.H.: Determining the robustness of an interdependent network with a hypergraph model. Electron. J. Graph Theory Appl. 8(1), 120–132 (2020).

10. Amburg, I., Kleinberg, J., Benson, A.R.: Planted hitting set recovery in hypergraphs. J. Phys. Complex. 2(3), 035004 (2021).

11. National Institute of Standards and Technology: FIPS 204: Module-Lattice-Based Digital Signature Standard (ML-DSA). NIST, Gaithersburg, MD (2024). [https://doi.org/10.6028/NIST.FIPS.204](https://doi.org/10.6028/NIST.FIPS.204).

12. National Institute of Standards and Technology: FIPS 205: Stateless Hash-Based Digital Signature Standard (SLH-DSA). NIST, Gaithersburg, MD (2024). [https://doi.org/10.6028/NIST.FIPS.205](https://doi.org/10.6028/NIST.FIPS.205).

13. de Moura, L., Bjørner, N.: Z3: an efficient SMT solver. In: Ramakrishnan, C.R., Rehof, J. (eds.) Tools and Algorithms for the Construction and Analysis of Systems (TACAS 2008). Lecture Notes in Computer Science, vol. 4963, pp. 337–340. Springer, Berlin (2008). Version 4.16.0 with `QF_LIA` logic, invoked via `z3 -smt2`.

14. Bitcoin Core developers: Bitcoin Core, v30.2.0 (`bitcoind`, `bitcoin-cli`): descriptor wallets, partially signed Bitcoin transactions (BIP-174) and `wsh(multi(2,...))` scripts. [https://bitcoincore.org](https://bitcoincore.org).

15. `BIP360_P2MR_SIMULATED`: script target referenced in the AILEE Phase 3–5 wallet-governance contracts. See [1].

16. National Institute of Standards and Technology: FIPS 203: Module-Lattice-Based Key-Encapsulation Mechanism Standard (ML-KEM). NIST, Gaithersburg, MD (2024). [https://doi.org/10.6028/NIST.FIPS.203](https://doi.org/10.6028/NIST.FIPS.203).
