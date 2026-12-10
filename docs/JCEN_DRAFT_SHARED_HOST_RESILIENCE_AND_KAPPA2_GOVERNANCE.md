> Not peer-reviewed. For citation and scholarly reference, please consult the authoritative archived version available through Zenodo:
>https://doi.org/10.5281/zenodo.25031027

# Cryptographic Failure Resilience and Minimum Trust-Domain Cut Analysis for Post-Quantum Hybrid Bitcoin Wallet Governance

**Author:** Don Michael Feeney Jr.  
**Repository:** https://github.com/dfeen87/AILEE-Trust-Layer (repository DOI: https://doi.org/10.5281/zenodo.23271770)  
**Release:** AILEE Trust Layer v10.8.0 (published December 9, 2026; commit fe3ee4b; GitHub release: https://github.com/dfeen87/AILEE-Trust-Layer/releases/tag/v10.8.0; DOI: https://doi.org/10.5281/zenodo.25015276). Provenance for earlier releases (v10.5.0 through v10.7.0) is given in Appendix A, Table A4.  
**Manuscript Status:** Prepared for submission to the *Journal of Cryptographic Engineering*; offline research prototype only — not a production custody system and not a Bitcoin Layer-1 consensus proposal.

**Affiliation:** Independent Researcher, Warrington, Pennsylvania, U.S.A.  
**Corresponding author:** dfeen87@gmail.com  
**ORCID:** 0009-0003-1350-4160

## Acknowledgments

I thank Marcel Krüger for his careful reading of an earlier draft and for his influence on the geometric research that preceded this study. He identified that sharing a dependency is not, in general, a transitive relation, and suggested a hypergraph formulation to represent overlapping dependencies without forcing them into a partition. His feedback helped clarify the distinction between cryptographic diversity and structural independence, and sharpened the boundary between what the formal model establishes and what the prototype demonstrates. I’m grateful for the rigor and generosity he brought to the review. The final formulation, interpretation, and any remaining errors are my responsibility.

## Abstract

Software-level policy guards in cryptocurrency wallets often rely on distinct modules or key registries inside one host process. Modeling shared kernels, memory, libraries, storage, and recovery authorities as common-mode dependencies in a dependency hypergraph, we define a minimum trust-domain cut κ (equivalent to Minimum Hitting Set and, under stated conditions, to monotone fault-tree cut analysis; an application of established techniques, not a novel combinatorial primitive) and show that shared-host designs collapse to κ<sub>host</sub> = 1 regardless of algorithmic or post-quantum diversity. Solving worked incidence tables exactly for the AILEE Trust Layer, release v10.5.0 remains at κ<sub>host</sub> = 1 despite FIPS 204 (ML-DSA) and FIPS 205 (SLH-DSA) quorums, with governance gaps in recovery-quorum rotation and watermark preservation. An offline multi-domain prototype adds cross-process witnesses, an independent Node.js PSBT parser, and mandatory cross-domain co-authorization. An adversarial audit of its Z3 specification exposed two symbolic counterexamples to the single-domain safety property, Eq. (10); a separately versioned corrected specification returns unsat for all 50 expanded queries and supports a conditional κ<sub>model</sub> = 2. Seven live transitions match the model under bounded trace conformance, and a 1,000-case differential fuzzing pass (400/400 valid cases in agreement; 600/600 mutations rejected) was reproduced in external container runs, which establishes computational reproducibility, not independent replication. A deployment-gate model (*Modeled*) reaches κ = 2 only under stated isolation axioms and collapses to κ = 1 under any of four common-mode roots. Modeled resilience is not verified operational resilience, wallet-side post-quantum authorization does not establish Bitcoin Layer-1 post-quantum security, and κ<sub>deploy</sub> ≥ 2 requires physical separation, hardware attestation, and independent audit.

**Keywords:** Wallet Governance; Post-Quantum Hybrid Signatures; Dependency Hypergraphs; Minimum Hitting Set; Formal SMT Verification; Bitcoin PSBT

## 1. Introduction

Software execution governors for Bitcoin wallets aim to enforce defense-in-depth authorization invariants so that compromising a single signing credential does not suffice to spend funds. Prior AILEE Trust Layer [1] development (v10.4.2 through v10.5.0) formalized the conjunctive wallet-side authorization invariant:

| | *E*(*x*, *t*) = *C*(*x*, *t*) ∧ *I*(*x*, *t*) ∧ *P*(*x*, *t*) ∧ *F*(*x*, *t*) ∧ ¬*K*(*x*, *t*) | \(1\) |
|---|---|---|

where *C*(*x*, *t*) verifies classical (secp256k1 ECDSA) and post-quantum (ML-DSA, SLH-DSA) transaction signatures, *I*(*x*, *t*) verifies an independently signed quorum intent token, *P*(*x*, *t*) checks operational spending caps, daily velocity, address hygiene, and allowlisted keys, *F*(*x*, *t*) enforces transaction/intent freshness, input digests, and durable monotonic state continuity, and *K*(*x*, *t*) represents an independent fail-closed containment latch (K = 1 =\> E = 0) paired with strictly non-authorizing advisory telemetry (allow_geometric_veto = False).

A central engineering mistake in security evaluations of such middleware is conflating *distinct logical modules* or *distinct cryptographic schemes* with *independent fault domains*. In cryptographic engineering, combining two signature algorithms inside one memory space, checking two JSON policy ledgers on one local disk, or giving a secondary recovery quorum unilateral authority to rotate primary intent keys leaves single points of failure intact.

Earlier work by Krüger and Feeney found no measurable advantage for an aperiodic cut-and-project construction over its matched baseline under the tested conditions [2]. That study examined a candidate cryptographic primitive; the present work examines whether safeguards in a wallet remain effective when they share a failure domain.

### 1.1 Contributions and Classification Discipline

This manuscript makes three bounded engineering contributions, maintaining explicit italicized classification labels throughout: *Observed* for facts established directly from repository source inspection, git history, solver output, or test executions; *Modeled* for formal fault-domain and SMT deductions conditioned on stated axioms; and *Proposed* for architectural designs not implemented or tested in the local offline prototype. Facts concerning real production deployments not determinable from repository artifacts are explicitly marked *unknown*. Reference traceability to commits, source files, scripts, and archived benchmark JSONs is consolidated in Appendix A.

1.  **Shared-Host Resilience Audit (PR #111 vs PR #113 / main):** We record exact provenance across the Phase 5D–6 validation branch (f375276b) and v10.5.0 (d5497110), formulate component dependencies via a dependency hypergraph that handles overlapping common-mode failures without invalid partition assumptions, show that upstream main is NOT SUPPORTED for multi-domain resilience (κ<sub>host</sub> = 1), and identify three concrete governance asymmetries (Domain R unilateral intent-key rotation, unrecursed child validation in \_validate_phase5c_witness and duplicate-key admission in QuorumContinuityWitness.\_\_init\_\_, and T=1 high-water-mark loss when primary state is unreadable). We make the cut concrete with worked incidence tables, solved exactly, for the baseline, localhost, and multi-host target deployments (Section 3.3).

2.  **Offline Multi-Domain Strengthening Architecture & Cross-Runtime Implementation:** Within the strengthened release [3] (v10.6.0, PR #114, commit 3b7f593 on main), we close those software gaps, decouple 2-of-3 witnesses and Domain B approval/binary PSBT parsing into separate OS processes via AF_UNIX IPC, require unanimous acceptance across complementary verification responsibilities (commitment and bounds verification in all three runtimes, asymmetric signature verification in Python and Node.js, and binary transaction and PSBT parsing in Node.js) from Python, pure Rust, and Node.js/OpenSSL 3.6.3, enforce cross-domain (R + B) co-authorization on policy rotation and T=1 remediation, and verify a network-disabled Bitcoin Core v30.2.0 regtest 2-of-2 P2WSH script binding.

3.  **Conditional κ<sub>model</sub> = 2 Formal Verification, Differential Fuzzing & Boundary Accounting:** We report Z3 QF_LIA obligations for single-domain compromise of Domain A, Domain B, Domain R, or 1-of-3 witnesses; an adversarial audit of the original specification found two symbolic counterexamples to the unrestricted safety property of Eq. (10), which a separately versioned corrected specification [4] resolves within its stated assumptions (Section 5.1); and we confirm seven live multi-process state transitions against the original v10.6.1 symbolic model (7/7). A deterministic 1,000-case cross-runtime differential fuzzing pass over SegWit raw transactions, BIP-174 PSBTs, canonical JSON, signatures, and safe-integer bounds across Python, Rust, and Node.js found no disagreement on valid inputs and no silent false accepts on mutated inputs. We explicitly distinguish modeled protocol resilience from shared-host localhost limits (κ<sub>host</sub> = 1), hardware-rooted HSM attestation (NIST P-256 local enclave mismatch), and independent external validation (κ<sub>deploy</sub> ≥ 2). The v10.7.0 release [5] adds a deployment-gate model (*Modeled*), authenticated TLS and HMAC cross-host communication (*Observed*), and a device-local Apple Secure Enclave P-256 signer (*Observed*); none of these establishes κ<sub>deploy</sub> ≥ 2.

## 2. Threat Model and Definition of Trust-Domain Cut (κ)

Let 𝒞 denote the finite set of logical wallet-governance components (signing verification, intent approval, witness storage *W*<sub>1</sub>, *W*<sub>2</sub>, *W*<sub>3</sub>, recovery quorum *R*, execution governor, and Bitcoin Layer-1 signers), and let ℛ denote the set of underlying operational, software, cryptographic, and administrative root dependencies (physical host OS kernel and RAM, user accounts, filesystem volumes, C cryptographic libraries, credential stores, human/organizational operators, and lifecycle recovery authorities). Each component *c* ∈ 𝒞 relies on a non-empty dependency subset 𝒮(*c*) ⊆ ℛ.

A naive approach attempts to define trust domains by grouping components via pairwise dependency overlap (*u* ∼ *v* ⟺ 𝒮(*u*) ∩ 𝒮(*v*) ≠ ∅). However, non-empty intersection is reflexive and symmetric **without being transitive**: if 𝒮(*u*) = {*d*<sub>1</sub>}, 𝒮(*v*) = {*d*<sub>1</sub>, *d*<sub>2</sub>}, and 𝒮(*w*) = {*d*<sub>2</sub>}, then *u* ∼ *v* and *v* ∼ *w* while 𝒮(*u*) ∩ 𝒮(*w*) = ∅. Consequently, ∼ is a tolerance relation rather than an equivalence relation and does not directly induce a valid partition; forcing a partition via transitive closure over-collapses components *u* and *w* that share no common single-point failure.

To capture overlapping dependencies, common-mode failures, and asymmetric authorities without assuming artificial independence or transitivity, we model fault propagation with a **dependency hypergraph** (equivalently, a bipartite incidence mapping between ℛ and 𝒞). Let ℳ<sub>bad</sub> ⊆ 2<sup>𝒞</sup> denote the family of minimal compromise sets (equivalent to minimal cut sets of the authorization fault tree [6]) whose simultaneous subversion permits an unauthorized spend or unilateral governance takeover. The blast radius of a root dependency *d* is the hyperedge Φ(*d*), as defined in Eq. (2), and the dependency hypergraph is *H* = (𝒞, ℰ):

| | *Φ*(*d*) = { *c* ∈ 𝒞 : *d* ∈ 𝒮(*c*) }, ℰ = { *Φ*(*d*) : *d* ∈ ℛ, *Φ*(*d*) ≠ ∅ } | \(2\) |
|---|---|---|

**Definition 1 (Dependency-Hypergraph Minimum Cut κ).** A root dependency *d* ∈ ℛ compromises every component in its blast radius Φ(*d*). The minimum trust-domain cut κ, given by Eq. (3), is the smallest number of root dependencies whose combined blast radii contain a minimal compromise set *M* ∈ ℳ<sub>bad</sub>:

| | κ = min { \|*D*′\| : *D*′ ⊆ ℛ, ∃ *M* ∈ ℳ<sub>bad</sub> such that *M* ⊆ ⋃<sub>*d* ∈ *D*′</sub> *Φ*(*d*) } | \(3\) |
|---|---|---|

The cut has an equivalent dual form. For a fixed *M* ∈ ℳ<sub>bad</sub>, *M* ⊆ ⋃<sub>*d* ∈ *D*′</sub> Φ(*d*) holds if and only if *D*′ ∩ 𝒮(*c*) ≠ ∅ for every *c* ∈ *M*. Computing κ therefore amounts to a Minimum Hitting Set problem on the family {𝒮(*c*) : *c* ∈ *M*} (equivalently, a Minimum Set Cover over {Φ(*d*) ∩ *M*}), minimized over *M* ∈ ℳ<sub>bad</sub>. Both problems are NP-hard in general [7], but the instances arising in wallet governance are small: the topologies analyzed in Section 3.3 have 11 components, and an exact iterative-deepening combination-enumeration solver enumerates all minimum-cardinality cuts at cardinality κ, not all inclusion-minimal cuts (higher-cardinality inclusion-minimal cuts are outside its enumeration scope); timings are reported in Section 3.3. Under sufficient conditions (static evaluation, monotone compromise propagation, OR-of-roots component semantics, unit-cost root compromises, and transitively resolved root dependencies), this formulation is mathematically equivalent to minimum-cardinality monotone fault-tree cut analysis.

Because the cut is defined over root dependencies rather than over pairwise component overlap, it does not rely on a transitive equivalence between components. Naming two Python objects differently or mixing classical secp256k1/Ed25519 with post-quantum ML-DSA/SLH-DSA does not increase κ if both share the same host process, filesystem root, or recovery override, because a single root dependency then lies in 𝒮(*c*) for both. We distinguish three scopes of the cut, summarized in Eq. (4):

| | κ<sub>host</sub> = 1 (shared OS/user), κ<sub>model</sub> = 2 (conditional; disjoint SMT axioms), κ<sub>deploy</sub> ≥ 2 (target deployment objective; actual threshold unknown) | \(4\) |
|---|---|---|

1.  **Observed Shared-Host Cut (κ<sub>host</sub> = 1):** Effective cut when components execute under one OS kernel, user account, or shared workstation. Both v10.5.0 and our local workstation IPC runs fall into κ<sub>host</sub> = 1 under a host-root adversary.

2.  **Modeled Protocol Cut (κ<sub>model</sub> = 2):** Conditional cut whose complete safety implication, Eq. (10), is attributed to the separately versioned corrected specification (Section 5.1); the original selected obligations in phase6_kappa2_multidomain.smt2 are historical evidence only. The cut holds under explicit axioms that isolate Domain A, Domain B, Domain R, and each witness *W<sub>i</sub>* into non-overlapping failure vertices (Φ(*d*) intersects at most one domain role). The bound κ<sub>model</sub> = 2 is established conditionally by separate lower- and upper-bound arguments (Section 5.1), not by the numerical correctness of the hypergraph solver, and logical fault cardinality in Eq. (10) is distinct from operational root-compromise cardinality.

3.  **Target Deployment Cut (κ<sub>deploy</sub> ≥ 2):** Target deployment objective, not an established operational result; the actual deployment threshold is *unknown*. It is achievable *only* when real deployments realize disjoint hyperedges across physical hosts/HSMs, independent human/organizational operators, and audited parsers. This is currently *unknown* in repository artifacts and is verified only through external gates.

Five notions must be kept distinct in what follows. (1) The **shared-host structural cut**, κ<sub>host</sub> = 1, holds under the stated host-root compromise model (*Observed* / *Modeled*). (2) The **hypergraph structural threshold** is the minimum compromise cardinality calculated for the supplied dependency incidence tables and the declared compromise targets ℳ<sub>bad</sub> (*Modeled*); the numerical correctness of the solver, reproduced across all ten original topologies, does not show that the declared targets exhaust every possible protocol failure path. (3) The **protocol safety guarantee** depends on the completeness and correctness of the symbolic specification and its verification obligations (Section 5.1; *Modeled*). (4) The **target deployment threshold**, κ = 2, holds only under the stated architectural isolation assumptions (*Modeled*). (5) The **actual production deployment threshold** is *unknown* and not independently established. Complete provenance classification of the recorded dependencies also does not establish completeness of the dependency inventory: undiscovered shared administrative, hardware, infrastructure, or software supply-chain dependencies can invalidate an apparent independence guarantee.

Table 1 summarizes how representative adversary capabilities map onto the three scopes of the cut, using the dependency sets of Section 3.3 and the verification results of Section 5.

Table 1. Adversary capabilities and outcomes across the three cut scopes

| **Adversary capability** | **Baseline v10.5.0** | **Localhost v10.6.0** | **Target separated deployment (Modeled)** |
|---|---|---|---|
| Host-root or same-user adversary on the shared workstation | Spend succeeds (κ<sub>host</sub> = 1) | Spend succeeds (κ<sub>host</sub> = 1; shared workstation root *d*<sub>ws</sub>) | Confined to one host; not sufficient alone |
| Domain A only (governor and primary ledger) | Spend succeeds (size-1 cut {*c*<sub>gov</sub>}) | Blocked; Domain B approval required | Blocked |
| Domain R only (recovery quorum) | Unilateral intent-key rotation (size-1 cut {*c*<sub>R</sub>}) | Blocked; (R + B) co-authorization required | Blocked |
| Domain B only (approver and PSBT parser) | No off-host parser; intent approval shares the host runtime | Blocked for unauthorized execution (governor compromise also required); Domain B alone is insufficient for unauthorized policy rotation, which additionally requires overcoming Recovery authorization | Blocked |
| One of three witnesses failed or compromised | Quorum tolerates up to *N* − *M* witness faults | 2-of-3 quorum holds; liveness preserved | Same |
| Primary-store wipe (*T* = 1) | Nonce and spend watermarks can reset | Watermarks preserved by witness checkpoints and Domain B floors | Same |
| Domains A and B together | Not applicable (already κ<sub>host</sub> = 1) | Satisfiable; bounds κ<sub>model</sub> = 2 | Requires two independent hosts and administrators |
| Shared cloud IAM or supply-chain root | Not modeled | Not modeled | Collapses the cut to size 1 |

Note on Table 1: unauthorized execution and unauthorized policy rotation involve distinct authorization requirements; under the corrected model, Domain B compromise alone is insufficient, and unauthorized policy rotation additionally requires overcoming Recovery authorization. Entries in the target column are *Modeled* outcomes under the stated isolation assumptions, not evidence of actual production behavior, which is *unknown*. Entries for the localhost prototype reflect the selected protocol checks and bounded traces of Section 5.1 and the structural tables of Section 3.3, not a comprehensive proof over every failure path, and the shared-host row reflects κ<sub>host</sub> = 1.

### 2.1 Separating Wallet-Side Enforcement from Bitcoin Layer-1 Consensus

Following v10.5.0 [1] threat boundary F3 (contracts.py, pqc_hybrid.py, V10_5_0_CFR_REMEDIATION.md), wallet governance must be analyzed strictly separately from Bitcoin Layer-1 consensus:

- **Wallet-side governed path (*Observed*):** Enforces C && I && P && F && ~K, hybrid ML-DSA/SLH-DSA + secp256k1 signatures bound via HybridBindingContext, spend/velocity limits, UTXO input commitments, monotonic wall-clock checks, and continuity witness checkpoints. prevents_onchain_exposed_key_spend is explicitly False.

- **Bitcoin Layer-1 consensus (*Observed*):** Bitcoin Layer-1 consensus enforces the applicable transaction validity and script conditions rather than the additional off-chain wallet governance predicates. A local Python/Rust/Node policy reject cannot stop an external adversary who already holds consensus-valid Layer-1 signing keys for a single-signature UTXO from broadcasting directly to peers (simulate_external_consensus_broadcast in execution_governor.py). Conversely, encoding wsh(multi(2, pub_a, pub_b)) on Layer 1 forces consensus itself to reject single-party spends lacking both classical ECDSA signatures, while post-quantum (ML-DSA-65) authorization and governor epoch/velocity invariants remain strictly wallet-side controls.

### 2.2 Related Work: Fault Trees, Attack Graphs, BFT Custody, and Hypergraphs

Classical reliability and safety engineering formalizes catastrophic system events via **fault tree analysis** and **minimal cut sets**: minimal combinations of basic faults sufficient to trigger an undesirable top event, alongside dual minimal path sets [6]. **Attack graphs** generalize this view to multi-step adversary privilege escalation using symbolic state-space exploration and minimal hardening sets [8]. Both traditions highlight that common-cause dependencies create size-1 cut sets even when logical gates look redundant. In distributed systems, **Byzantine fault tolerance**, from Lamport, Shostak, and Pease [9] to Practical BFT with proactive recovery [10], bounds safety and liveness using *n* ≥ 3*f* + 1 thresholds under independent replica failure assumptions, yet threshold arguments collapse if replicas share common-mode OS or software stacks or unchecked recovery paths. **Hypergraph combinatorics** [11] and **hypergraph-based infrastructure resilience and minimal hitting-set models** [12, 13] resolve pairwise graph limitations by representing multi-component resource sharing as hyperedges and minimal compromise or protection strategies as hitting sets or covers. This is the mathematical structure needed to audit multi-domain cryptocurrency governance without conflating algorithmic diversity with domain independence. The hypergraph formulation used here is an application of established mathematical techniques to cryptographic wallet governance, not a claim of a novel combinatorial primitive.

## 3. Baseline Resilience Review: PR #111 vs PR #113 (v10.5.0)

### 3.1 Provenance Comparison (*Observed*)

- **Historical Baseline — PR #111 (f375276b1fc5938a4dbfb608056d7575592725c2, head b424fbbb53f4715517dc289750b6bca39b24b03d):** Merged validation artifacts (28 files, +5,432 lines onto research/phase5c-persistent-wallet-governance) stacked over PR #109 (46571ced / 227e111) and PR #110 (29acbb8c). Introduced Phase 5D matched control comparisons (70/70 Phase 5C vs witness-equipped Phase 5B parity in PHASE5D_IMPLEMENTATION_RESULTS.md), Phase 5E Z3 abstraction (verification/phase5e_containment.smt2, 15/15 unsat, 3/3 sat, 11/11 exact trace matches), and single-wallet regtest/Secure Enclave checks. Under PR #111 defaults, intent/recovery quorums used classical Ed25519/secp256k1, unpinned PQ pubkeys could pass if enrolled_pq_pubkeys was empty, a single FileContinuityWitness could brick operations upon T=1 corruption, and evaluate() ran purely inside one Python runtime.

- **Merged main — PR #113 (d549711087006d459f8375061052377e64ed2052, tree equal to a43b32679ca11a687d1e64ebebb65d2411c1f124, tag v10.5.0):** Consolidated PRs #109–#112 (be66dbe, 2b981ab, a43b326) across 67 files and added software remediation for cryptographic failure modes:

  - **F1:** Standardized PQ intent, recovery, and policy quorums [14, 15] (ML-DSA-44/65/87, SLH-DSA-SHA2-128s/128f), blocking classical rollback once require_pq_approvers=True.

  - **F2:** Enrolled pubkey pinning (check_enrolled_signing_keys) failing closed (UNENROLLED_SIGNING_KEY) when empty or unmatched under enforce_enrolled_pubkeys=True.

  - **F4-Witness / Bounds:** M-of-N QuorumContinuityWitness tolerating up to N - M witness faults, plus strict byte-length/timeout limits in StandardsPQVerifier.

  - **F5:** Enforced HybridBindingContext (compute_governed_signing_message) tying network, tx digest, classical_alg, pq_alg, hashed pubkeys, policy_epoch, and intent digest.

  - **F6:** Full UTXO compute_inputs_commitment_hex (require_bound_inputs) and monotonic caller timestamps (require_explicit_eval_time, monotonic_eval_time_ms).

  - **F7 & F8:** Hardened Z3 model verification/phase5f_cfr_hardened.smt2 (9/9 safety unsat, 4/4 liveness sat) and two-phase remediate_integrity_with_quorum (T=1 -\> 0 while preserving K=1).

### 3.2 Trust-Domain Mapping & Structural Findings on v10.5.0

Table 2 maps each architectural role of v10.5.0 to its enforcement symbols, observed code boundary, and modeled dependency, and marks the real-deployment status as *unknown* where repository artifacts cannot determine it.

Table 2. Trust-domain mapping and structural findings on v10.5.0

| **Architectural Role** | **v10.5.0 Enforcement Symbols** | **Observed Code Boundary (*Observed*)** | **Effective Dependency / Cut (*Modeled*)** | **Real Deployment** |
|---|---|---|---|---|
| Signing & Tx Crypto (C) | Secp256k1EcdsaVerifier, StandardsPQVerifier, HybridDualAuthorizer (layers.py#L89-L125) | In-process Python calls into shared cryptography / OpenSSL C libraries; Secp256k1EcdsaVerifier falls back to pure-Python ecdsa | Shares host OS, process memory, & C crypto stack with governor | *unknown* |
| Intent Approval (I) | AsymmetricIntentApprover, QuorumIntentVerifier (trust_separation.py#L851) | Disjoint public-key verification logic inside Python; main has no off-host binary PSBT parser verifying output scriptPubKeys | Cryptographic isolation of keys *if* externally held; in-repo runs share verification host/runtime | *unknown* |
| Governance & Containment (P, F, K) | IndependentExecutionGovernor, PersistentWalletSimulator (execution_governor.py#L971) | Enforces C && I && P && F && ~K, atomic state commits, file locking, and allow_geometric_veto = False | Host root/RAM compromise directly controls policy flags, ledger updates, and evaluate() return values (κ<sub>host</sub> = 1) | *unknown* |
| Continuity Witnesses (W) | FileContinuityWitness, QuorumContinuityWitness (persistence.py#L202-L445) | main checks distinct paths across FileContinuityWitness, **not** distinct \_integrity_keys; \_validate_phase5c_witness skips recursion into QuorumContinuityWitness | Local files under shared host root unless mounted/hosted remotely; same-key quorum configuration passes factory checks in main | *unknown* |
| Recovery & Policy Lifecycle (R) | QuorumRecoveryVerifier, plan_authorized_policy_transition, remediate_integrity_with_quorum | Domain R alone can rotate intent_approvers or remediate T=1; \_remediate_governed_integrity falls back to empty self.ledger when bundle is None | Unilateral Domain R compromise can replace intent quorums; T=1 primary wipe can zero last_nonce and rolling_spent_sats | *unknown* |

### 3.3 Worked Hypergraph Cut Example Across Architectures (*Modeled* / *Observed*)

To make Definition 1 concrete rather than axiomatic, let the component universe be 𝒞 = {*c*<sub>sign,A</sub>, *c*<sub>pq</sub>, *c*<sub>gov</sub>, *c*<sub>led,A</sub>, *c*<sub>I</sub>, *c*<sub>parser,B</sub>, *c*<sub>led,B</sub>, *c*<sub>W1</sub>, *c*<sub>W2</sub>, *c*<sub>W3</sub>, *c*<sub>R</sub>}, representing the classical/custody Signer A, the post-quantum transaction co-signer, the execution governor, the primary ledger, the intent approver, the independent binary PSBT parser, the secondary ledger, the three continuity witnesses, and the recovery authority. The minimal compromise sets for unauthorized spend, unilateral key rotation, or T=1 watermark rollback are:

- **v10.5.0:** ℳ<sub>bad</sub><sup>(10.5)</sup> = {{*c*<sub>gov</sub>}, {*c*<sub>sign,A</sub>, *c*<sub>pq</sub>, *c*<sub>I</sub>}, {*c*<sub>R</sub>}, {*c*<sub>led,A</sub>, *c*<sub>W1</sub>, *c*<sub>W2</sub>}}. The set {*c*<sub>R</sub>} is a singleton takeover set, and {*c*<sub>gov</sub>} bypasses in-process verification.

- **v10.6.0 multi-domain design:** ℳ<sub>bad</sub><sup>(10.6)</sup> = {{*c*<sub>gov</sub>, *c*<sub>I</sub>}, {*c*<sub>R</sub>, *c*<sub>I</sub>}, {*c*<sub>led,A</sub>, *c*<sub>led,B</sub>}}: governor plus Domain B approval for spend, Recovery plus Domain B for rotation, and both primary and secondary ledgers for a silent watermark reset. The set {*c*<sub>W1</sub>, *c*<sub>W2</sub>, *c*<sub>led,A</sub>} alone remains blocked by the Domain B floors.

Table 3 lists the dependency sets 𝒮(*c*) for the three configurations. The hyperedges Φ(*d*) and the minimum cuts below were computed both analytically and by an exact iterative-deepening combination-enumeration solver, which also verifies the non-transitivity counterexample of Section 2 and enumerates minimum-cardinality cuts (scope as stated in Section 2), in under 0.1 ms per topology. A subsequent Phase III audit, with 50 repeated trials per topology on the ten original topologies, measured median runtimes of 0.0215 to 0.0844 ms and 95th-percentile runtimes of 0.0223 to 0.0931 ms; these measurements apply only to the tested configurations. Subsequent comparative verification reproduced the original minimum-cardinality thresholds across all ten reference and deployment-gate topologies:

Table 3. Dependency sets 𝒮(*c*) for the worked hypergraph example

| **Component *c* ∈ 𝒞** | **Baseline v10.5.0** | **Localhost v10.6.0** | **Target separated deployment** |
|---|---|---|---|
| *c*<sub>sign,A</sub> (Signer A) | {*d*<sub>host</sub>, *d*<sub>py_lib</sub>, *d*<sub>key,A</sub>} | {*d*<sub>ws</sub>, *d*<sub>ipc_sigA</sub>, *d*<sub>key,A</sub>} | {*d*<sub>host,A</sub>, *d*<sub>hsm,A</sub>, *d*<sub>admin,A</sub>} |
| *c*<sub>pq</sub> (PQ signer) | {*d*<sub>host</sub>, *d*<sub>py_lib</sub>, *d*<sub>key,pq</sub>} | {*d*<sub>ws</sub>, *d*<sub>ipc_sigPQ</sub>, *d*<sub>key,pq</sub>} | {*d*<sub>host,A</sub>, *d*<sub>hsm,A</sub>, *d*<sub>admin,A</sub>} |
| *c*<sub>gov</sub>, *c*<sub>led,A</sub> (Domain A) | {*d*<sub>host</sub>, *d*<sub>py_lib</sub>, *d*<sub>disk</sub>} | {*d*<sub>ws</sub>, *d*<sub>proc,A</sub>} (+ Rust cross-check) | {*d*<sub>host,A</sub>, *d*<sub>admin,A</sub>} (+ Rust verifier) |
| *c*<sub>I</sub>, *c*<sub>parser,B</sub>, *c*<sub>led,B</sub> (Domain B) | {*d*<sub>host</sub>, *d*<sub>py_lib</sub>, *d*<sub>key,I</sub>} (no off-host parser) | {*d*<sub>ws</sub>, *d*<sub>proc,B</sub>, *d*<sub>key,B</sub>} (Node.js) | {*d*<sub>host,B</sub>, *d*<sub>hsm,B</sub>, *d*<sub>admin,B</sub>} |
| *c*<sub>Wk</sub> (*k* = 1, 2, 3) | {*d*<sub>host</sub>, *d*<sub>disk</sub>, *d*<sub>wit_key,k</sub>} (non-distinct key allowed) | {*d*<sub>ws</sub>, *d*<sub>proc,Wk</sub>, *d*<sub>hmac,k</sub>} | {*d*<sub>host,Wk</sub>, *d*<sub>hmac,k</sub>} |
| *c*<sub>R</sub> (Recovery quorum) | {*d*<sub>key,R</sub>, *d*<sub>admin,R</sub>} | {*d*<sub>key,R</sub>, *d*<sub>admin,R</sub>} | {*d*<sub>hsm,R</sub>, *d*<sub>admin,R</sub>} |

1.  **Baseline v10.5.0 (κ<sub>host</sub> = 1, five size-1 cuts).** Several single roots cover a minimal compromise set directly. The shared host root *d*<sub>host</sub> lies in 𝒮(*c*) of every component except *c*<sub>R</sub> and covers {*c*<sub>gov</sub>}; the Python library root *d*<sub>py_lib</sub> and the disk root *d*<sub>disk</sub> also cover it; and *d*<sub>key,R</sub> and *d*<sub>admin,R</sub> each cover {*c*<sub>R</sub>}. Hence κ<sub>host</sub> = 1.

2.  **Localhost v10.6.0 (κ<sub>host</sub> = 1 over the full root set; κ<sub>model</sub> = 2 over the pruned set).** Process isolation removes the shared Python heap and parser hyperedges, and joint co-authorization removes {*c*<sub>R</sub>} from ℳ<sub>bad</sub>. Over the full localhost root set, however, the shared workstation root *d*<sub>ws</sub> still covers {*c*<sub>gov</sub>, *c*<sub>I</sub>}, so κ<sub>host</sub> = 1. Pruning only *d*<sub>ws</sub> leaves no singleton cover and yields minimal cuts of cardinality 2, such as {*d*<sub>proc,A</sub>, *d*<sub>proc,B</sub>} and {*d*<sub>key,R</sub>, *d*<sub>proc,B</sub>}, confirming κ<sub>model</sub> = 2.

3.  **Target separated deployment (κ = 2 under stated isolation assumptions, *Modeled*) and diagnostic control.** Replacing *d*<sub>ws</sub> with distinct physical hosts, HSMs, and operators gives a modeled target threshold of κ = 2 (not an established deployment property), for example {*d*<sub>host,A</sub>, *d*<sub>host,B</sub>}. Adding a single shared cloud IAM root *d*<sub>cloud_IAM</sub> to the dependency sets of Domains A and B immediately collapses the cut to size 1, which shows that the formulation exposes hidden common-mode infrastructure. The v10.7.0 deployment-gate model [5] (*Modeled*) extends this example with separate physical hosts for Domain A, Domain B, Recovery, and each witness, HSM/TEE custody vertices, independent administrators, and out-of-protocol extraction of both Layer-1 signing keys. Under these isolation axioms κ = 2 (5/5 hypergraph cuts; Z3 3/3 unsat and 7/7 sat), and each of four single-root common-mode dependencies (shared cloud IAM, shared software supply chain, shared administrator, shared HSM vendor) collapses κ to 1. These results are conditional on the isolation axioms and do not show that any real deployment achieves κ<sub>deploy</sub> ≥ 2.

**Scope of the structural results (*Modeled*).** The cuts above are minimum compromise cardinalities for the supplied dependency incidence tables and the declared compromise targets. Their numerical reproduction across all ten original topologies establishes the solver’s correctness on those inputs; it does not show that the declared targets exhaust every protocol failure path (Section 5.1) or that the recorded dependency inventory is complete. Provenance classification of each recorded dependency does not reveal dependencies that were never recorded, and an undiscovered shared administrative, hardware, infrastructure, or software supply-chain dependency would reduce the cut below the calculated value. The shared-host cut κ<sub>host</sub> = 1 and the modeled target threshold κ = 2 are therefore distinct from the actual production threshold, which is *unknown*.

**Reconciliation of original and recomputed cuts (*Modeled*).** Table A3 (Appendix A) reconciles the original and recomputed minimum compromise thresholds for all ten reference and deployment-gate topologies and reports exact agreement in every case. This is agreement on the supplied mathematical inputs and declared compromise targets; it does not validate the completeness of the actual operational dependencies or of the protocol failure model. Solver scope and runtimes are as stated in Sections 2 and 3.3.

### 3.4 Verdict on Baseline main (v10.5.0)

**Verdict: NOT SUPPORTED for κ<sub>deploy</sub> ≥ 2 (*Observed* / *Modeled*: shared-host cut κ<sub>host</sub> = 1).**  
Upstream v10.5.0 explicitly documents its shared-host boundary (F4-Host in V10_5_0_CFR_REMEDIATION.md) as κ<sub>host</sub> = 1. Even ignoring physical single-host co-location, main lacked symmetric (R + B) co-authorization on intent-key rotation, lacked last_tx_nonce / rolling_spent_sats persistence across ContinuityCheckpoint, did not recurse into QuorumContinuityWitness children inside \_validate_phase5c_witness, and did not provide off-host runtime or process isolation in the codebase.

## 4. Strengthened Multi-Domain Prototype Design (#1–#6)

To realize κ<sub>model</sub> = 2 in software offline and prepare for κ<sub>deploy</sub> ≥ 2 while keeping Layer-1 Bitcoin semantics explicit, v10.6.0 [3] implements four architectural mechanisms (#1–#4, Sections 4.1–4.4) alongside the v10.5.0 CFR controls (Fig. 1); the formal verification and Layer-1 regtest checks (#5 and #6) are reported in Section 5.

Development of the prototype and the simulation runs reported in this study were AI-assisted, as documented in the AI Use Declaration.

To evaluate what software, formal, and Layer-1 script evidence is achievable locally, while preserving every v10.5.0 metadata and backward-compatibility invariant and keeping synchronized multi-runtime metadata (Python, Rust, C++, TypeScript, CITATION.cff, CHANGELOG.md) and GitHub Actions CI (kappa2-multidomain plus Python 3.9–3.11), we implemented the strengthened prototype, released as v10.6.0 on main (PR #114, commit 3b7f593):

### 4.1 Cross-Process Separation & Witness Hardening (#1)

- Implemented ProcessWitnessDaemon and ProcessWitnessClient (domain_separation_ipc.py) running separate OS subprocesses over 0o600 AF_UNIX sockets; Domain A receives only a protocol proxy and never accesses witness HMAC keys or files directly.

- Updated QuorumContinuityWitness.\_\_init\_\_ (persistence.py) to reject shared \_integrity_key values across FileContinuityWitness leaves.

- Updated \_validate_phase5c_witness (execution_governor.py) to recursively enforce directory isolation (outside state_dir) and key separation on QuorumContinuityWitness child witnesses as well as IPC socket_path attributes.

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

Fig. 1. Multi-domain wallet governance architecture implemented in AILEE Trust Layer v10.6.0. Domain A comprises the execution governor and primary ledger; Domain B provides independent Node.js authorization and binary PSBT verification. The architecture incorporates a recovery quorum (R), three process-isolated continuity witnesses operating under a 2-of-3 quorum, and authenticated local interprocess communication (AF_UNIX IPC). Execution requires unanimous acceptance across complementary verification responsibilities, meaning that all applicable runtime checks succeed; it does not imply identical verification operations. Python performs applicable commitment and bounds verification and asymmetric signature verification. Rust performs applicable commitment, canonical framing, and bounds verification, with no asymmetric signature verification or binary PSBT parsing. Node.js performs applicable commitment and bounds verification, asymmetric signature verification, and independent binary transaction and PSBT parsing. Transaction authorization is additionally constrained by a 2-of-2 P2WSH script evaluated on an isolated Bitcoin Core regtest node. Despite logical and process-level separation, shared-host dependencies retain κ<sub>host</sub> = 1. The modeled threshold κ<sub>model</sub> = 2 remains conditional upon the stated domain-isolation axioms and does not establish physical or administrative independence.

### 4.2 Symmetric Cross-Domain Co-Authorization & T=1 Watermark Floors (#2)

- **Policy Lock Flags:** Added require_cross_domain_policy_transition and require_cross_domain_remediation to WalletPolicyConfig (contracts.py), persisted deterministically in policy_to_snapshot / policy_from_snapshot (persistence.py), and enabled via create_kappa2_hardened_policy(...) (execution_governor.py). Both Python plan_authorized_policy_transition (KAPPA2_CROSS_DOMAIN_LOCK_CANNOT_BE_RELAXED) and Node.js domain_b_approver_daemon.mjs (DOMAIN_B_REFUSES_POLICY_DOWNGRADE) refuse disabling these locks once set.

- **Domain-Separated Co-Authorization:** Added PHASE6_POLICY_COAUTH_DOMAIN ("ailee-phase6-policy-coauth/v1") and PHASE6_REMEDIATION_COAUTH_DOMAIN ("ailee-phase6-remediation-coauth/v1") in trust_separation.py, verifying both Recovery quorum signatures (R) and Intent quorum co-signatures (Domain B) during transition_policy and remediate_integrity_with_quorum. Node’s Domain B additionally tracks signed_policy_epochs to block equivocation across the same expected_policy_epoch.

- **Watermark Continuity Across T=1:** Extended ContinuityCheckpoint with last_tx_nonce: int = 0 and rolling_spent_sats: int = 0 (persistence.py), enforced monotonic bounds in \_is_non_monotonic_checkpoint and \_check_witness_consistency, and updated \_remediate_governed_integrity (persistence.py) to compute max(...) across in-memory ledger, surviving witness checkpoints, and Domain B-attested floors (min_last_tx_nonce_floor, min_rolling_spent_sats_floor).

The integrity-containment invariant and the 2-of-3 witness quorum condition are given in Eq. (5), in which witness participation is represented through Boolean and cardinality conditions (see Section 5.1):

| | (*T* ⟹ *K*) ∧ ( Quorum<sub>W</sub> ⟺ (*W*<sub>healthy</sub> + *W*<sub>comp</sub> ≥ 2) ∧ (0 ≤ *W*<sub>healthy</sub> ≤ 3 − *W*<sub>comp</sub>) ) | \(5\) |
|---|---|---|

Cross-domain policy rotation (op = 4) and T=1 remediation (op = 5) are authorized only under the conditions of Eqs. (6a) and (6b), respectively:

| | PolicyRotated ⟺ (op = 4) ∧ ¬*T* ∧ *R*<sub>sig</sub> ∧ *B*<sub>coauth</sub><sup>pol</sup> ∧ non<sub>downgrade</sub> ∧ (Comp<sub>A</sub> ∨ commit<sub>A</sub>) ∧ Quorum<sub>W</sub> | (6a) |
|---|---|---|
| | Remediated ⟺ (op = 5) ∧ *T* ∧ *R*<sub>sig</sub> ∧ *B*<sub>coauth</sub><sup>rem</sup> ∧ ack<sub>T</sub> ∧ (*n*<sub>floor</sub> ≥ *n*<sub>tx</sub>) ∧ (*v*<sub>floor</sub> ≥ *v*<sub>spent</sub>) ∧ (*r*′ \> *r*) ∧ (Comp<sub>A</sub> ∨ commit<sub>A</sub>) ∧ Quorum<sub>W</sub> | (6b) |

The transaction-nonce and rolling-spend watermarks update monotonically according to Eq. (7):

| | *n*′<sub>tx</sub> = *n*<sub>req</sub> if Executed; *n*<sub>floor</sub> if Remediated; *n*<sub>tx</sub> otherwise. *v*′<sub>spent</sub> = *v*<sub>spent</sub> + Δ<sub>amt</sub> if Executed; *v*<sub>floor</sub> if Remediated; *v*<sub>spent</sub> otherwise. | \(7\) |
|---|---|---|

### 4.3 Custody Boundary & macOS Hardware Capability Status (#3)

- Implemented SignerAdapterProtocol and ProcessIsolatedSigner (domain_separation_ipc.py), keeping secp256k1 and ML-DSA-65 private keys inside an isolated daemon process behind a digest-signing interface. Its attestation_metadata() explicitly reports hardware_rooted: false, attestation_type: "software_process_isolation_only", and hsm_protocol_compatible: true.

- Re-verified phase6_secure_enclave_capability.swift (*Observed*): CryptoKit confirms secure_enclave_api_available: true on NIST P-256 ECDSA, while matches_current_phase5c_intent_algorithms and independent_hardware_attestation_performed remain false. True HSM/TEE custody remains an open external gate. In v10.7.0, SecureEnclaveP256Signer implements SignerAdapterProtocol with a non-exportable Secure Enclave P-256 key and performs device-local hardware-backed digest signing (*Observed*; Section 5.7); remote attestation remains unverified.

### 4.4 Cross-Runtime Verification & Independent Binary Parsing (#4)

To reduce exposure to particular common-mode Python implementation defects, verification responsibilities are distributed across independently implemented runtimes:

1.  **Rust Canonical Commitment & Bounds Binary:** ailee_commitment_check.rs compiles cleanly under cargo clippy --all-targets --all-features --locked -- -D warnings and cargo build --bin ailee_commitment_check --locked with existing crate dependencies (sha2, serde_json). It independently serializes Python-equivalent canonical ASCII JSON (sort_keys=True), computes double-SHA256 transaction commitments, input/output digests, QuorumAuthenticatedIntent digests, and length-prefixed HybridBindingContext digests, and, within its applicable commitment, canonical-framing, and bounds verification, enforces checked satoshi conservation and policy bounds. It does not perform asymmetric signature verification or binary PSBT parsing.

2.  **Node.js v24.3.0 Domain B Approver & Raw-Tx/PSBT Parser:** domain_b_approver_daemon.mjs persists an independent monotonic ledger (domain_b_state.json), signs Ed25519/secp256k1 natively via node:crypto and ML-DSA/SLH-DSA via OpenSSL \>= 3.5 CLI, and parses binary SegWit raw transactions and BIP-174 PSBTs (0x70736274ff header, global unsigned tx, witness_utxo amounts, and Bech32/Bech32m output scriptPubKey decoding) so a tampered Domain A payload cannot disguise destination addresses or amounts. Node.js is the only runtime that performs this independent binary transaction and PSBT parsing, and, together with Python, it performs asymmetric signature verification.

3.  **Python Standards Crypto Fallback & CI Portability:** pqc_hybrid.py, trust_separation.py, and domain_separation_ipc.py support cryptography priority with OpenSSL \>= 3.5 SPKI DER (ML-DSA-44/65/87, Ed25519) and pure-Python ecdsa fallbacks. The test file tests/test_kappa2_multidomain_prototype.py includes Python 3.9+ compatible guards and test_portable_cross_runtime_ed25519_rust_node_coauth, so Ubuntu 24.04 CI runners without OpenSSL 3.5 still exercise live IPC witnesses, Rust, Node.js Domain B, co-authorization, and T=1 watermark preservation.

4.  **Unanimous Multi-Runtime Quorum (CrossRuntimeVerifier):** Requires python_ok && rust_ok && node_ok with zero violations before execution proceeds in prototype tests (domain_separation_ipc.py). Each flag reports acceptance of the checks applicable to that runtime (commitment and bounds verification in all three runtimes, asymmetric signature verification in Python and Node.js, and binary transaction and PSBT parsing in Node.js), so unanimity combines complementary rather than identical verification operations. Because the runtimes are implemented independently, this reduces exposure to particular common-mode implementation defects; it does not eliminate them.

The context-bound hybrid signing message is computed as in Eq. (8), where lp(·) denotes 4-byte big-endian length-prefixed framing:

| | *m*<sub>hybrid</sub> = SHA256( lp( "ailee-btc-hybrid-auth/v1", net, *c*<sub>tx</sub>, alg<sub>c</sub>, alg<sub>pq</sub>, SHA256(pk<sub>c</sub>), SHA256(pk<sub>pq</sub>), epoch<sub>64</sub>, *d*<sub>intent</sub> ) ) | \(8\) |
|---|---|---|

Execution requires unanimous acceptance across the complementary verification responsibilities of the three runtimes, as stated in Eq. (9), where each ok term denotes acceptance by that runtime of the checks applicable to it rather than identical operations:

| | Agreed(*x*) = ok<sub>Py</sub>(*x*) ∧ ok<sub>Rust</sub>(*x*) ∧ ok<sub>Node</sub>(*x*) ∧ (violations(*x*) = ∅) | \(9\) |
|---|---|---|

## 5. Formal Verification, Bounded Trace Conformance, and Regtest L1 Results (#5, #6)

### 5.1 Z3 Formal Safety, Liveness, and Conditional κ<sub>model</sub> = 2 Bounds (*Observed* / *Modeled*)

We extended AILEE’s SMT-LIB (QF_LIA) verification suite with phase6_kappa2_multidomain.smt2 (phase6_kappa2_verify.py), explicitly modeling worst-case compromise predicates Comp_A, Comp_B, Comp_R, and Comp_W_cnt (0..3), plus domain soundness axioms. Table 4 summarizes the Z3 [16] 4.16.0 model-checking and concrete trace results executed after our final source edit, together with the subsequent Phase III audit and corrected-specification evaluation disclosed below.

The intended single-domain safety property for the κ<sub>model</sub> = 2 analysis is given by Eq. (10); as disclosed below, the original verification obligations did not establish it, whereas a separately versioned corrected specification does within its stated assumptions:

| | 𝕀(Comp<sub>A</sub>) + 𝕀(Comp<sub>B</sub>) + 𝕀(Comp<sub>R</sub>) + 𝕀(*W*<sub>comp</sub> ≥ 2) ≤ 1 ⟹ ¬( Executed<sub>unauth</sub> ∨ PolicyRotated<sub>unauth</sub> ) | \(10\) |
|---|---|---|

In Eq. (10), 𝕀(*W*<sub>comp</sub> ≥ 2) counts compromise of the witness quorum as one logical fault, which occurs only when at least two of the three witnesses are compromised. Individual witness compromises (*W*<sub>comp</sub> ≤ 1) are not counted as separate faults, because the 2-of-3 quorum tolerates one. The bound therefore concerns logical faults, not the number of compromised witnesses. Logical fault cardinality and operational root-compromise cardinality are accordingly not necessarily identical, even under disjoint dependency assumptions: compromise of two or more witnesses counts as one logical quorum fault in Eq. (10), yet may require multiple independent operational root compromises.

**Original verification, expanded audit, and corrected specification (*Observed* / *Modeled*).** The historical results of the original phase6_kappa2_multidomain.smt2 are preserved unchanged: five selected safety obligations returned unsat and two liveness/bound checks returned sat. These five selected obligations do not establish the complete Eq. (10) property. An expanded audit of the original specification (Phase III), covering ten admissible logical fault configurations against five unsafe outcomes in 50 Z3 queries, returned 48 unsat and two sat results. The two satisfiable results are counterexamples to Eq. (10) concerning unauthorized policy rotation under Comp_A = False, Comp_B = True, Comp_R = False, and Comp_W_cnt = 0 or 1. They are attributable to an omitted Recovery-authority soundness constraint governing policy rotation (op = 4), although a corresponding constraint was present for remediation (op = 5); in addition, the complete single_domain_fault predicate was defined but not directly asserted across the original safety checks. They are symbolic specification counterexamples, not a demonstrated vulnerability in the concrete Python, Rust, or Node.js implementation. The separately versioned corrected specification, phase6_kappa2_multidomain_v2_corrected.smt2, adds the policy-rotation soundness constraint (=\> R_sig_valid (=\> (= op 4) user_consents_rotate)) under an uncompromised Recovery authority. This constraint assumes cryptographic unforgeability and that an uncompromised Recovery authority does not authorize unauthorized requests; source inspection and bounded implementation regression tests support this modeling assumption. Evaluated with Z3 4.16.0, the corrected specification returned 50 unsat and zero sat across the expanded safety queries, including the two previously satisfiable configurations. A direct Eq. (10) counterexample query returned unsat, and an extended safety query including remediation and modeled watermark regression also returned unsat. Non-vacuity held for all ten admissible fault configurations (10/10 sat); authorized execution, policy rotation, remediation, and applicable witness-outage liveness remain satisfiable, as do the relevant dual-domain compromise witnesses. These results establish the intended safety implication of Eq. (10) within the corrected symbolic model and its stated cryptographic, authorization, and isolation assumptions. They do not establish physical deployment independence or production-level security assurance. The original results are retained as historical evidence. The corrected specification is documented at verification/phase6_kappa2_multidomain_v2_corrected.smt2 in AILEE Trust Layer v10.8.0 [4] (Appendix A); v10.8.0 DOI: https://doi.org/10.5281/zenodo.25015276.

**Conditional minimum threshold (*Modeled*).** The modeled threshold is established by two separate arguments. Lower bound: κ<sub>model</sub> ≥ 2 follows conditionally from the corrected symbolic safety property of Eq. (10) together with the assumption that a single operational root compromise cannot span multiple logical fault domains. Upper bound: κ<sub>model</sub> ≤ 2 follows from an admissible two-root compromise witness (for example, the satisfiable dual-domain compromise Comp_A && Comp_B) under the same modeled threat assumptions and compromise objectives. Together these establish κ<sub>model</sub> = 2 for the corresponding modeled architecture and objectives. The numerical correctness of the hypergraph solver (Section 3.3) does not by itself establish completeness of the underlying protocol failure model, and the result remains conditional on the stated isolation axioms.

**Phase IV regression evidence (*Observed*).** The Phase IV regression suite reported three tests passed in 4.14 seconds, comprising one formal verification regression test and two concrete implementation regression tests. test_formal_correction_smt_matrix_and_non_vacuity verifies the formal matrix, the direct safety query, and the non-vacuity and liveness conditions. test_concrete_comp_b_cannot_rotate_policy_without_recovery_with_0_or_1_witness_fault demonstrates fail-closed rejection of missing Recovery signatures accompanying Domain B co-authorization under zero and one witness outage, and of forged Recovery signatures with no witness outage. test_concrete_legitimate_cross_domain_rotation_with_0_and_1_witness_outage demonstrates successful legitimate policy rotation under zero and one witness outage, advancing the policy epoch from 1 to 2 and subsequently from 2 to 3. A witness outage is an availability condition and is not arbitrary Byzantine witness compromise; the symbolic compromise results (Comp_W_cnt) are reported separately above. These are bounded regression tests and do not constitute a full mechanized program refinement proof.

**Witness model and watermark preservation (*Modeled* / *Observed*).** The SMT witness model represents witness participation only through quorum cardinality (for example, Comp_W_cnt and the 2-of-3 threshold of Eq. (5)) and does not model arbitrary adversarial witness-reported watermark payloads. The corrected symbolic safety results therefore remain conditional on the encoded state representation and on the applicable Domain B watermark-floor soundness assumptions. The observed implementation traces support watermark preservation in the tested scenarios, but they are bounded evidence and do not constitute comprehensive Byzantine witness-payload verification. This is a bounded trace conformance result, not a full program refinement proof. In particular, the evidence reported here does not establish how witness-reported watermark values are filtered before the max(...) of Section 4.2 is applied. A single compromised but correctly authenticated witness (Comp_W_cnt = 1, tolerated by the 2-of-3 quorum for safety) that reported an inflated last_tx_nonce or rolling_spent_sats could, absent quorum filtering of those values, raise the restored floor and so cause legitimate requests to be rejected. That would be an availability effect rather than an unauthorized-spend path, and it is outside the safety property of Eq. (10). Whether the implementation bounds it (for example by requiring 2-of-3 agreement or using a second-highest value) is not claimed here and is listed as an open item in Section 6.

To distinguish formal symbolic bounds from implementation equivalence, we state two verification boundaries:

- **Modeled cut (κ<sub>model</sub> = 2) vs. shared-host cut (κ<sub>host</sub> = 1):** The κ<sub>model</sub> = 2 bound, attributed to the corrected specification above, holds *only* under the model’s assumption that the underlying hyperedges Φ(*d*) isolate Comp_A, Comp_B, Comp_R, and *W<sub>i</sub>*. Any shared host OS or user credential (a single root dependency *d*<sub>host</sub> whose blast radius Φ(*d*<sub>host</sub>) contains components of Domain A, Domain B, and the witnesses *W<sub>i</sub>*) collapses the cut back to κ<sub>host</sub> = 1. The worked example in Section 3.3 recovers κ<sub>host</sub> = 1 constructively whenever components share a workstation root. Here “safe” means that the unauthorized outcomes (unauthorized execution and unauthorized policy rotation) are unsatisfiable under each single-domain compromise assumption; the compromise itself is assumed, not refuted, and remains satisfiable.

- **Bounded trace conformance vs. full refinement:** phase5e_implementation_trace.py (11/11) and phase5f_implementation_trace.py (6/6) establish bounded differential conformance under an explicit state-abstraction map α, which projects concrete Python ledger, epoch, and containment tuples onto SMT (K, T, S, P_epoch, K_epoch, txn_nonce, rec_nonce, spent) states. In v10.6.1, phase6_implementation_trace.py applies the same projection directly to seven live multi-process transitions against phase6_kappa2_multidomain.smt2 (7/7 \[sat, unsat\]): nominal spend, termination of one of three witness daemons, denial of unilateral Recovery rotation, primary-store corruption latching T=1, joint (R + B) T=1 remediation preserving txn_nonce=2 and spent=150000, Phase 2 containment recovery, and authorized (R + B) epoch rotation. These checks show that observed executions do not falsify the symbolic specification; they are not a full mechanized program refinement proof across Python, Rust, and Node.js.

Table 4. Z3 model-checking and concrete trace results

| **Verification Artifact** | **Properties Checked (*Observed*)** | **Verification Result** | **Proof Scope & Assumptions (*Modeled*)** |
|---|---|---|---|
| phase5e_containment.smt2 | Initiation, inductive invariant, denial non-mutation, containment persistence, advisory non-interference | 15/15 unsat, 3/3 sat (all_expected: true) | Symbolic transition relation; assumes atomic commit & honest host execution |
| phase5f_cfr_hardened.smt2 | C_c break vs PQ quorums/pinning, hybrid/UTXO/clock binding, two-phase T=1 remediation & recovery | 9/9 unsat, 4/4 sat (all_expected: true) | Separates classical compromise from PQ invariants within abstract model |
| phase6_kappa2_multidomain.smt2 | Single-domain compromises (Comp_A, Comp_B, Comp_R, Comp_W_cnt=1), watermark preservation on T=1, 1-witness outage liveness, and Comp_A && Comp_B collusion witness | 5/5 safety unsat, 2/2 liveness/bound sat (all_passed: true) | Historical original verification (5 selected safety obligations unsat; 2 liveness/bound checks sat); superseded by the corrected specification (Section 5.1) |
| Phase III adversarial audit of the Phase 6 specification (subsequent analysis) | Ten admissible logical fault configurations against five unsafe outcomes (50 queries); the two counterexamples concern unauthorized policy rotation with Comp_A = False, Comp_B = True, Comp_R = False, and Comp_W_cnt = 0 or 1 | 48 unsat, 2 sat (Z3 CLI; exact version not recorded in the original Phase III machine-readable results. The consolidated research environment subsequently reports Z3 4.16.0 (64-bit).) | Symbolic specification counterexamples, not a demonstrated implementation vulnerability; the omission is addressed by the corrected specification (next row) |
| phase6_kappa2_multidomain_v2_corrected.smt2 (separately versioned corrected specification; subsequent analysis) | The 50 expanded safety queries, including the two previously satisfiable configurations; a direct counterexample query for Eq. (10); an extended safety query including remediation and modeled watermark regression; satisfiability of the ten admissible fault configurations; authorized-operation liveness; dual-domain compromise witnesses | Z3 4.16.0 (64-bit), explicitly recorded in benchmarks/phase6_formal_correction_results.json: 50 unsat, 0 sat; Eq. (10) counterexample query unsat; extended safety query unsat; 10/10 non-vacuity sat; liveness and dual-domain witnesses sat | Adds the op = 4 Recovery-authority constraint, assuming cryptographic unforgeability and an uncompromised Recovery authority. Establishes Eq. (10) only within the corrected symbolic model and its stated assumptions (Section 5.1); not physical deployment independence |
| Phase IV regression suite (one formal and two concrete tests) | Formal matrix, direct safety query, non-vacuity and liveness; fail-closed rejection of missing Recovery signatures with Domain B co-authorization at 0 and 1 witness outage, and of forged Recovery signatures with no witness outage (witness outage is not Byzantine compromise); legitimate cross-domain rotation at 0 and 1 witness outage (policy epoch 1 to 2, then 2 to 3) | 3 passed in 4.14 s (formal verification reproduced with Z3 4.16.0) | Bounded regression evidence, not a full mechanized program refinement proof. Historical Phase IV observation (see Appendix A) |
| phase6_implementation_trace.py | Live multi-process governor, Node Domain B, 2-of-3 witness, and isolated-signer transitions projected via α vs. the Phase 6 SMT model | 7/7 exact (sat, unsat) | Bounded trace conformance; preserves txn_nonce=2, spent=150000 under 1-witness outage and T=1 primary corruption |
| phase5e_implementation_trace.py | Concrete Python governor states vs Phase 5E SMT relation | 11/11 exact_matches (sat, unsat) | Bounded trace conformance via state abstraction α; not general program equivalence |
| phase5f_implementation_trace.py | Hardened CFR F1/F6/F8 Python trace + 1-of-3 witness fault + T=1 remediation watermark preservation | 6/6 all_matched: true (sat, unsat) | Bounded trace conformance preserving txn_nonce=1, spent=100000 across primary wallet_state.json wipe |

### 5.2 Cross-Runtime Differential Fuzzing and Parser Hardening (*Observed*)

To test whether independent verification and parser implementations diverge or silently accept malformed input beyond hand-written fixtures, we ran a deterministic 1,000-case cross-runtime differential fuzzing pass [17] (seed = 10601). It streamed newline-delimited JSON batches simultaneously through Python, the pure-Rust binary (--batch), and the Node.js Domain B verifier (--verify-only --batch) in 20.299 s:

- **Parser bugs found and fixed before benchmarking:** constructing malformed cases exposed two silent permissive behaviors in the initial Node.js binary parser. First, Buffer.from(hex, "hex") silently truncated on a non-hex suffix (deadbeefzz) instead of throwing. Second, BIP-174 witness_utxo extraction converted u64 amounts with Number(lowAmount) without asserting Number.isSafeInteger, which risks float64 rounding above 2<sup>53</sup> − 1. Both checks now fail closed, together with vin/vout \>= 1 checks and strict hex and base64 validation.

- **Valid corpus (400 cases):** randomly generated transactions with 1–4 inputs and 1–4 outputs mixing Bech32 v0 P2WPKH/P2WSH and Bech32m v1 P2TR addresses, split evenly between SegWit raw transactions and BIP-174 base64 PSBTs, with ASCII, escaped-quote, BMP, and astral-plane Unicode request strings. All 400/400 cases reached unanimous agreement with 0 digest mismatches across the three runtimes, each evaluating the checks applicable to it.

- **Adversarial mutations (600 cases, 50 per family across 12 families):** satoshi-conservation tampering; transaction, input, output, and intent commitment tampering; secp256k1 and Ed25519 signature bit flips; binary raw-transaction output amount and scriptPubKey substitution; PSBT witness_utxo tampering; truncated binary, hex, and base64; and integers above 2<sup>53</sup> − 1. All 600/600 mutated inputs were rejected, with 0 silent false accepts. The five commitment and conservation families and the integer-overflow family were rejected by all three runtimes; the two asymmetric signature families were rejected by Python and Node.js, since the Rust commitment binary omits signature checks; and the four raw-transaction and PSBT families were caught by the Node.js binary parser.

This pass is seeded, finite, and author-run, so it supports the absence of observed divergence rather than a proof of parser equivalence; independent replication remains part of the external audit gate (Section 6).

### 5.3 Isolated Offline Regtest 2-of-2 P2WSH & Prototype Suite Verification (*Observed*)

Running phase6_regtest_multisig_demo.py against a fresh, disposable Bitcoin Core [18] v30.2.0 node (-regtest -networkactive=0 -listen=0 -connect=0) with separate descriptor wallets (signer_a holding private key A only, signer_b holding private key B only, and key-less watch-only coord holding wsh(multi(2, pub_a, pub_b))) established:

- Submitting a spoofed destination output against the real unsigned BIP-174 PSBT was rejected by Node.js Domain B (RAW_TX_OUTPUT_MISMATCH).

- Single-wallet signing by either signer_a alone or signer_b alone produced incomplete PSBTs (finalizepsbt returned complete: false).

- Following unanimous CrossRuntimeVerifier agreement and IndependentExecutionGovernor (create_kappa2_hardened_policy) authorization over a 2-of-3 process witness quorum, combining both partial PSBTs finalized cleanly (combined_2of2_complete: true) and passed testmempoolaccept (allowed: true) with zero transaction broadcast, empty mempool, unchanged UTXO, and full temporary-directory cleanup.

Complete local verification ledger on the v10.6.1 workspace (Python 3.13.13, Cargo 1.93.1 --locked, Z3 4.16.0, Node v24.3.0, OpenSSL 3.6.3, CMake/AppleClang), summarized in Table 5:

Table 5. Post-edit verification suite results (v10.6.1) [17]

| **Verification Suite** | **Outcome** | **Scope / Notes** |
|---|---|---|
| tests/test_kappa2_multidomain_prototype.py & tests/test_v10_6_1_empirical_validation.py | **10 passed, 0 skipped** | Covers OpenSSL ML-DSA/SLH-DSA/Ed25519 + ecdsa, portable Ed25519 Rust+Node+IPC co-authorization, witness checks, Z3 models/traces, regtest 2-of-2 P2WSH, the hypergraph cut solver, Node edge cases, a 180-case pytest fuzz subset, and the 7-step Phase 6 trace |
| tests/test_release_metadata.py & tests/test_governance_v1.py | **17 passed (1 + 16), 1 skipped** | Verifies 10.6.1 version parity across Python, Rust, C++, TypeScript, CITATION.cff, README.md, and CI; skips the optional FastAPI route test locally |
| Full pytest -q | **1423 passed, 16 skipped, 0 failed** | Local miniforge3 Python 3.13 lacks the cryptography wheel (13 cryptography-guarded skips, exercised by the kappa2-multidomain CI job with cryptography\>=45.0.0, plus 3 optional integration skips) |
| cargo fmt --all -- --check && cargo clippy --all-targets --all-features --locked -- -D warnings && cargo test --all-targets --locked | **40 passed, 0 failed** | Zero clippy/fmt warnings (ailee_trust_core v10.6.1, 28 + 7 + 5 + 0); locked build with --batch mode |
| cmake -S . -B /tmp/ailee-cpp-build && cmake --build ... && ctest | **1/1 passed** | CMake / CTest at VERSION 10.6.1 |
| Cross-runtime 1,000-case fuzzer & isolated bitcoind smoke checks | **1000/1000 & allowed: true, broadcast: false** | Deterministic fuzzer (400 valid, 600 mutated, 0 false accepts) plus isolated bitcoind v30.2.0 single-node and 2-of-2 P2WSH dry-runs |

Note on OpenSSL versions (*Observed*): the local ledger above was recorded with OpenSSL 3.6.3, whereas the v10.6.2 reproducibility container used for the external runs in Section 5.4 uses OpenSSL 3.5.0, the minimum release that provides ML-DSA and SLH-DSA. Both runs satisfy the \>= 3.5 requirement; see Appendix A.

Note on performance measurements (Observed): in v10.5.0’s archived Phase 5D matched control study (PHASE5D_IMPLEMENTATION_RESULTS.md), in-process Phase 5C evaluation measured 6.092 ms median vs 5.687 ms for witness-equipped Phase 5B across 210 local observations (Darwin arm64). The IPC prototype in this study introduces subprocess and CLI verification latency intentionally omitted from comparative runtime ranking because localhost daemon communication is not representative of distributed wide-area deployment latency.

### 5.4 External Container Reproduction (*Observed*)

After the author-run experiments reported above, the v10.6.2 reproducibility framework [19] (commit 3b0866cb68b5c67c03a713536a432d7e19f25142) was executed in two network-isolated container runs on externally hosted x86-64 Linux CI runners on December 8, 2026: one for the main branch (Azure-based runner, 76.316 s) and one for the release tag (AWS-based runner, 61.693 s). Both executions completed all 24 verification stages and all 10 experimental parity checks, and all 14 release CI jobs passed. The reproduced evidence matches Sections 5.1–5.3: 1,000 differential fuzzing cases with 400/400 valid cases in unanimous agreement, 600/600 adversarial mutations rejected across 12 fault families, 0 digest mismatches, and 0 silent false accepts; 15/15 Phase 5E and 9/9 Phase 5F safety obligations with 3/3 Phase 5E non-vacuity checks; observed-trace conformance of 11/11 (Phase 5E), 6/6 (Phase 5F), and 7/7 (Phase 6); dependency-hypergraph verification; and the isolated Bitcoin Core regtest and 2-of-2 P2WSH demonstrations. The dedicated Phase 5–6 CI suite additionally recorded 49 passed and 3 skipped. The execution records are GitHub Actions run 48177191107 (job 147870238476, main branch) and run 48177346544 (job 147870780573, release tag; Phase 6 verification job 147870780465), the latter being the complete release CI workflow; URLs are listed in Appendix A. GitHub Actions logs are subject to a retention policy and are not guaranteed to be permanent, so the immutable source commit and the archived release [19] remain the durable references.

These runs establish computational reproducibility beyond the author’s local workstation under the stated experimental conditions. Because the methodology and verification artifacts remain author-developed, and the runners executed the author’s own workflow, they do not replace independent replication by unaffiliated researchers or an external security audit (Section 6). The Phase III specification audit, the corrected-specification evaluation, and the comparative solver verification are reported here as author-run results and are not described as externally reproduced. No clean-room container execution of the v10.8.0 release commit is reported in this manuscript, so the correction evidence lacks the external CI record that the v10.6.2 and v10.7.0 releases have; this is an open gate (Section 6), and the procedure proposed for closing it is given in Appendix A.

The v10.7.0 reproducibility framework [5] successfully completed two network-isolated container executions on externally hosted Linux x86-64 infrastructure on December 8, 2026: the main branch on an Azure-based runner (123.427 s) and the release tag on an AWS-based runner (95.659 s). Both executions completed all 26 verification stages, satisfied all 12 experimental parity checks, and passed all 14 CI jobs. Both runs evaluated the identical source commit (3deba610ef5b44a4c097660f8f2c13c95ef2a17b), establishing consistent computational reproduction across distinct externally hosted execution environments under the specified experimental conditions. The release-tag run additionally recorded full Python regression testing with 1,440 passed and 16 skipped tests, with no failures, on each of Python 3.9, 3.10, and 3.11; these are repeated runs of one suite, not distinct tests. It also recorded 40 Rust tests, 178 TypeScript tests, 1 C++ (CTest) test, and 51 passed and 3 skipped focused Phase 5–6 tests, with no failures. Table 5 remains the v10.6.1 local ledger; these per-suite v10.7.0 totals come from the external release-tag run. The execution records are listed in Appendix A.

The v10.7.0 evidence has three tiers. *Externally reproduced* on the CI runner: the deployment-gate model (3/3 unsat, 7/7 sat, 5/5 hypergraph cuts), authenticated loopback TLS with certificate, HMAC, and replay rejection (3/3), 7/7 live trace conformance, and the 1,000-case differential fuzzing (400/400 valid agreement, 600/600 mutations rejected, 0 silent false accepts). *Author-observed* only: the Darwin ARM64 and Linux AArch64 cross-VM interoperability and the physical Secure Enclave signing. The recorded CI output states cross_os_vm_executed: false, proves_kappa_deploy_ge_2: false, and the Secure Enclave adapter as neither available nor executed. *Not established*: independent physical custody, remote hardware attestation, and independent third-party security assurance. These runs show externally hosted computational reproducibility within the stated boundaries, not independent scientific replication or production-level security certification.

### 5.5 Deployment-Gate Formal Model (*Modeled*)

The v10.7.0 release [5] extends the dependency-hypergraph and Z3 infrastructure to the target deployment of Section 3.3. The model assigns separate physical hosts to governance, approval, recovery, and witness domains, places HSM/TEE custody boundaries and independent administrators under each domain, and includes out-of-protocol extraction of both Layer-1 signing keys. It also includes four single-root common-mode dependencies: shared cloud IAM, shared software supply chain, a shared administrator, and a shared HSM vendor. Z3 verification/phase6_deploy_architecture.smt2 (run by scripts/phase6_deploy_verify.py) discharges 3/3 safety obligations (unsat) and 7/7 witness and collapse conditions (sat), and the deployment hypergraph verifies 5/5 cuts (benchmarks/phase6_deployment_modeled_results.json). The deployment-gate model already contains the corresponding op = 4 Recovery-authority constraint. Its infrastructure-root fault representation differs from the logical fault representation of Eq. (10), so its safety checks are reported here separately and the two models are not claimed to be universally equivalent. Under the stated isolation axioms the isolated deployment reaches κ = 2, and each of the four common-mode roots reduces the minimum compromise threshold to κ = 1. This is *Modeled* evidence conditional on those axioms; it does not show that a real deployment realizes disjoint hyperedges. Its verdicts also depend on the completeness of the modeled dependency inventory and compromise targets and on the completeness of its safety obligations (Section 5.1): the hypergraph cuts verify only the supplied incidence tables, and undiscovered shared administrative, hardware, infrastructure, or software supply-chain dependencies would not appear in them.

### 5.6 Authenticated Cross-Host Communication (*Observed*)

v10.7.0 extends the witness, signer, and Domain B IPC from local AF_UNIX sockets to authenticated TCP channels with mandatory mutual certificate authentication (TLS 1.2 or later), HMAC-SHA256 message authentication, and monotonic per-frame sequencing with replay rejection (domain_separation_ipc.py, scripts/domain_b_approver_daemon.mjs). Experiments ran over loopback TLS and across virtual machines, connecting a Darwin ARM64 host with Linux AArch64 Ubuntu VM containers (scripts/phase6_cross_host_verify.py, benchmarks/phase6_cross_host_network_results.json). The recorded results were: 3/3 certificate, HMAC, and replay rejection checks; 7/7 live implementation-to-SMT trace conformance; 20/20 valid and 10/10 tampered network Domain B test cases handled as expected; matched cross-runtime differential fuzz parity; and demonstrated cross-operating-system interoperability. The cross-VM runs were executed by the author; the external CI run reproduced only the loopback TLS mode (Section 5.4).

These runs show authenticated network protocol operation and the tested rejection properties. The experimental environments share physical hardware and administrative control, so they do not establish independent operational custody or κ<sub>deploy</sub> ≥ 2. The v10.7.0 reproduction pipeline reports 12/12 experimental parity checks, but hardware-specific and cross-VM experiments need compatible environments and are not reproduced by the container; Section 5.4 states which results the external run reproduced.

### 5.7 Device-Local Secure Enclave Signing (*Observed*)

SecureEnclaveP256Signer (scripts/phase6_secure_enclave_signer.swift) implements SignerAdapterProtocol on Apple Silicon using non-exportable Secure Enclave NIST P-256 private keys. It performed hardware-backed digest signing, and the DER-encoded signatures verified. This supports device-local hardware-backed signing only. The adapter does not support Bitcoin-native secp256k1 signing, compatibility with the Phase 5C post-quantum signing path is not established, remote hardware attestation is not verified, and independent organizational custody is not established. This signing was observed by the author on a local device and was not reproduced by the external CI run, which reported the adapter as not available and not executed. This is a wallet-side custody observation and does not bear on Bitcoin Layer-1 transaction validity.

## 6. Residual Limitations, Open External Gates, and Conclusion

1.  **Acceptance Criteria & κ<sub>host</sub> vs. κ<sub>model</sub> Disposition:** At the *modeled protocol, cross-runtime, and Layer-1 regtest script level*, within the verification scope of Section 5.1, our prototype is reported against two offline acceptance criteria (κ<sub>model</sub> = 2): (i) no single logical domain compromise (Comp_A, Comp_B, Comp_R, or a 1-of-3 witness daemon) permits unauthorized spends, policy-flag relaxation, or watermark resets, and (ii) authorized recovery (R + B followed by R) restores operations after simulated primary-store loss. Because all localhost daemons share one OS kernel and user on the test workstation, localhost execution remains κ<sub>host</sub> = 1.

2.  **Physical Host and Administrative Separation (*Modeled* / *Observed* / *unknown*):** Reaching κ<sub>deploy</sub> ≥ 2 in production requires deploying Domain A, Domain B, each witness daemon, and Domain R across physically distinct hosts/VMs, independent administrative accounts, and separate human signers, so that every hyperedge Φ(*d*) remains bounded within a single operational role. Deployments must also be audited for common-mode operational hyperedges such as shared cloud IAM control planes, software supply-chain signing keys, shared administrators, or shared HSM vendors, which the worked example in Section 3.3 shows can collapse the cut to size 1. The v10.7.0 deployment-gate model reaches κ = 2 under these isolation axioms (Section 5.5, *Modeled*), and authenticated TLS and HMAC communication was observed between a Darwin ARM64 host and Linux AArch64 VMs (Section 5.6, *Observed*). Because those runs share physical hardware and one administrator, physical separation, independent administration, and production realization remain *unknown*. Actual deployment assurance requires evidence of (i) model completeness, including a complete dependency inventory and compromise-target set, since complete provenance classification of recorded dependencies does not establish inventory completeness and undiscovered shared administrative, hardware, infrastructure, or software supply-chain dependencies can invalidate an apparent independence guarantee; (ii) physical and organizational isolation; (iii) protocol-compatible hardware custody; and (iv) independent security assessment. The actual production deployment threshold is therefore *unknown* and not independently established, and the structural cut calculation, including the reproduced hypergraph thresholds, does not by itself show that the declared compromise targets exhaust every protocol failure path.

3.  **Protocol-Compatible Hardware Custody and Attestation (*Observed* / *Proposed*):** v10.7.0 demonstrates device-local, non-exportable NIST P-256 signing through SignerAdapterProtocol on Apple Silicon (*Observed*). It does not support secp256k1, compatibility with Phase 5C post-quantum signing is not established, and remote hardware attestation and independent custody are not established. True non-extractable key storage for the protocol algorithms (secp256k1, Ed25519, or audited FIPS 204/NIST P-256 extensions) still requires certified HSMs, smartcards, or attested TEEs behind SignerAdapterProtocol with verifiable remote attestation (*Proposed*).

4.  **Independent Third-Party Audit and Cross-Artifact Equivalence:** Although v10.6.1 adds seeded cross-runtime differential fuzzing and direct 7/7 Phase 6 trace conformance, and v10.6.2 [19] adds a one-command, digest-pinned container pipeline that reproduces the artifacts offline in a clean-room environment (Section 5.4 and Appendix A), all verification artifacts to date remain author-developed. Clean-room artifact replication shows that the reported results can be regenerated from the repository; it is not independent assurance. Achieving independent production assurance for κ<sub>deploy</sub> ≥ 2 requires remote GitHub Actions validation of .github/workflows/ci.yml (kappa2-multidomain Ubuntu 24.04 job plus the Python 3.9–3.11 bare matrix) and an external, independent security review of the protocol boundaries, key and recovery ceremonies, and the multi-runtime parser implementations. The v10.7.0 release was additionally executed on externally hosted CI (Section 5.4), but with the author’s own workflow, so it does not change this conclusion. A clean-room container execution of v10.8.0 (commit fe3ee4ba38b4340b6065fb4fb317da1769b6a203), which would extend the same offline pipeline to the Phase III and Phase IV evidence, has not been performed and remains *Proposed* (Appendix A).

5.  **Bitcoin Layer-1 Consensus Boundary (F3):** Local post-quantum signatures (ML-DSA-65, SLH-DSA) do not alter Bitcoin Script rules on mainnet or regtest; long-term on-chain resistance against cryptanalytically relevant quantum computers requires Bitcoin consensus upgrades (e.g., BIP-360 P2MR [20], a draft proposal that mitigates long-exposure attacks only, or soft-forked PQ opcodes). Wallet-side post-quantum authorization is an off-chain control; it does not provide consensus-level post-quantum security and does not change Bitcoin Layer-1 transaction validity.

6.  **Key Establishment and Transport Confidentiality (Out of Scope):** The audited controls and the cut analysis concern signature-based authorization (ML-DSA, SLH-DSA, secp256k1) and fail-closed containment, captured by the invariant *E* in Eq. (1). Post-quantum key encapsulation (ML-KEM, FIPS 203 [21]) is referenced in the repository only for supporting transport channels (pqc_hybrid.py) and is not part of *E*. The key-establishment and confidentiality properties of those channels are therefore neither modeled in the dependency hypergraph nor verified in the SMT models, and no claim is made about them. A deployment would need to evaluate them separately, including their dependence on the same shared-host root dependencies.

7.  **Witness-Payload Filtering and Remediation Liveness (*unknown* / *Proposed*):** Section 4.2 computes the restored *T* = 1 watermarks as a maximum over the in-memory ledger, surviving witness checkpoints, and Domain B-attested floors. The SMT model represents witnesses by quorum cardinality only (Section 5.1), and no reported test injects an authenticated checkpoint with an inflated watermark from a single witness. It is therefore not established whether one faulty witness within the 2-of-3 fault budget can permanently stall nonce or spend progression after remediation. Resolving this requires either an implementation argument and regression test showing that witness values are quorum-filtered before the maximum is taken, or a change that does so (*Proposed*), together with an extension of the witness model to cover adversarial watermark payloads.

8.  **Cross-Runtime Serialization Limitation (*Observed*):** Subsequent targeted implementation testing identified a canonical JSON serialization discrepancy involving PolicyTransitionRequest.new_policy. Whole-number floating-point fields, including max_fee_rate_sat_vb and nominal_fee_rate_baseline_sat_vb, may serialize as 150.0 and 10.0 in Python but as 150 and 10 in Node.js. These numerically equivalent representations produce divergent cryptographic commitments, resulting in INVALID_CRYPTOGRAPHIC_SIGNATURE for affected policy-transition requests. The observed behavior was fail-closed and did not demonstrate unauthorized acceptance. Consistent cross-runtime numeric canonicalization and corresponding regression validation remain necessary before broader interoperability guarantees can be established. This limitation is not reported as fixed in this manuscript. The straightforward remedy is to represent these fee-rate fields as integers, or to apply a single normative canonical form such as RFC 8785 (JSON Canonicalization Scheme) [22], which serializes numerically integral values without a fractional part in every runtime, before commitment. Either change (*Proposed*) would alter commitment bytes and so require updating the Section 5.2 differential corpus and adding fee-rate cases to it; it has not been implemented or tested here.

**Conclusion:** Upgrading a governed wallet from shared-host κ<sub>host</sub> = 1 to verifiable multi-domain resilience requires more than hybrid cryptography inside one runtime: it requires symmetric cross-domain co-authorization across normal, rotation, and remediation paths, monotonic high-water-mark survival across witnesses, complementary verification across distinct runtimes (commitment and bounds verification in Python, Rust, and Node.js, asymmetric signature verification in Python and Node.js, and independent binary transaction and PSBT parsing in Node.js) validated by differential fuzzing and unanimous acceptance, and Layer-1 multisignature enforcement, paired transparently with non-bypassable physical, hardware, and external audit gates. The prototype’s modeled results do not satisfy those gates: modeled structural resilience (κ<sub>model</sub> = 2 under stated axioms; κ = 2 for the target model) is not verified operational deployment resilience; the formal safety results hold only within the corrected symbolic model and its stated assumptions, not by a mechanized refinement proof of the implementation; computational reproducibility is not independent scientific replication; and wallet-side post-quantum authorization does not establish Bitcoin Layer-1 post-quantum security.

**Statements and Declarations**

- **Funding:** The author received no funding for this work. The associated software is open-source (MIT License).

- **Competing Interests:** The author has no relevant financial or non-financial interests to disclose.

- **Author Contributions:** The sole author, Don Michael Feeney Jr., conceived the study, developed the software with the AI assistance described in the AI Use Declaration, performed the experiments and analysis, wrote the manuscript, and approved the final version.

- **Ethics Approval and Consent:** Not applicable. The study involved no human participants, animals, or personal data.

- **Safety & Ethics Statement:** All tests, Bitcoin Core regtest chains (-networkactive=0), and cryptographic keys in this study are strictly disposable offline fixtures (MAINNET_FORBIDDEN); no live networks, production wallets, or real assets were accessed.

- **Data and Code Availability:** The source code, formal specifications, automated verification tests, experimental scripts, and machine-readable results supporting this study are publicly available in the AILEE Trust Layer repository https://github.com/dfeen87/AILEE-Trust-Layer (repository DOI: https://doi.org/10.5281/zenodo.23271770) under the MIT License. Historical experiments retain their original release-specific provenance (v10.5.0 [1], v10.6.0 [3], v10.6.1 [17], v10.6.2 [19], and v10.7.0 [5]). The subsequent comparative trust-domain investigation, adversarial verification audit, and separately versioned formal specification correction are consolidated in AILEE Trust Layer v10.8.0 [4] (commit fe3ee4ba38b4340b6065fb4fb317da1769b6a203; GitHub release https://github.com/dfeen87/AILEE-Trust-Layer/releases/tag/v10.8.0; immutable source snapshot https://github.com/dfeen87/AILEE-Trust-Layer/tree/fe3ee4ba38b4340b6065fb4fb317da1769b6a203). The version-specific Zenodo DOI for v10.8.0 is https://doi.org/10.5281/zenodo.25015276. Release provenance for v10.5.0 through v10.8.0 (commits, pull requests, and archival DOIs) is tabulated in Table A4; Appendix A also provides the corresponding artifact mappings, execution environments, and reproduction commands. These artifacts support computational reproducibility but do not constitute independent scientific replication or external security certification.

## AI Use Declaration

Microsoft Copilot was used in Microsoft Word to format tables and improve the clarity of author-written text. The research use of Google Antigravity and OpenAI’s ChatGPT is described below.

Google Antigravity (Gemini 4 Hydrogen) assisted with development of the AILEE wallet prototype and with running the simulations reported in this study. AI assistance was also used for the comparative research software, the formal verification investigations, CI integration corrections, manuscript revision, and the preparation of Figure 1. OpenAI’s ChatGPT (Dot) served as a sounding board for examining threat-model assumptions, considering alternative interpretations, and clarifying the limits of the findings. The security claims are based on the stated assumptions, formal model, and recorded evaluation results. Claims about structural independence apply to the model and should not be read as evidence that the shared-host prototype demonstrated operational independence. The author made the final methodological and interpretive decisions, reviewed the final manuscript, and takes full responsibility for the scientific content, the final verification, and the reported findings, accuracy, interpretation, and conclusions.

## Appendix A: Artifact Traceability and Reproducibility Mapping

Source files, formal models, archived JSON results, and Git references correspond to the releases tabulated in Table A4 (v10.5.0 through v10.7.0), which gives their commits, pull requests, and archival DOIs. Unless a later release is named, the artifacts in Table A1 are those of dfeen87/AILEE-Trust-Layer release v10.6.1, which extends merged v10.6.0. The audited baseline is v10.5.0 and the historical baseline is PR #111. The reproducibility pipeline and pinned container described below were added in v10.6.2 [19], which also includes a portable OpenSSL discovery fix for the Python and Node.js ML-DSA and SLH-DSA paths. Table A1 maps each paper concept to the repository artifacts that support it. The v10.7.0 release [5] adds the deployment-gate model, the authenticated cross-host communication, and the Secure Enclave signer listed in Table A1. The artifacts of the Phase III comparative audit and the Phase IV formal correction are not part of those releases and are not itemized in Table A1; they are consolidated in AILEE Trust Layer v10.8.0 [4], and their provenance, environment, and paths are given below and in Table A2.

**Research provenance for Phase III and Phase IV (separately versioned).** The comparative trust-domain investigation, the adversarial specification audit, and the formal specification correction are consolidated in AILEE Trust Layer v10.8.0 [4], published December 9, 2026 (final release commit fe3ee4ba38b4340b6065fb4fb317da1769b6a203; GitHub release https://github.com/dfeen87/AILEE-Trust-Layer/releases/tag/v10.8.0; authoritative immutable source snapshot https://github.com/dfeen87/AILEE-Trust-Layer/tree/fe3ee4ba38b4340b6065fb4fb317da1769b6a203). PR #119 (https://github.com/dfeen87/AILEE-Trust-Layer/pull/119) integrated the research branch research/comparative-trust-domain-analysis into feat/modeled-deployment-gates, and PR #120 integrated feat/modeled-deployment-gates into main. Because branches are mutable, reproduction should use the immutable v10.8.0 release commit fe3ee4ba38b4340b6065fb4fb317da1769b6a203 rather than a research branch. The version-specific Zenodo DOI for v10.8.0 is https://doi.org/10.5281/zenodo.25015276. The four provenance identifiers below are distinct: the published release commit is the identifier to use when citing the new software release, and it does not replace the original experimental provenance. The initial consolidation commit is not the final archival commit. The corrected specification and the comparative investigation are not attributed retrospectively to releases v10.5.0 through v10.7.0, whose identifiers, historical source commits, and Zenodo references are unchanged.

| **Provenance** | **Commit** |
|---|---|
| Original audited base (v10.7.0 implementation commit) | 48f894f07fdb264313ae3854743d85762d917f5a |
| Initial research consolidation (Phase I–IV; not the final archival commit) | c6932e5 |
| Final corrected research PR (#119) | 417230f32e0ea05a9a4105e882c6a57e8358bf65 |
| Published AILEE Trust Layer v10.8.0 release (final integration PR #120) | fe3ee4ba38b4340b6065fb4fb317da1769b6a203 |

**Research execution environment (*Observed*).** macOS 26.7.4, ARM64, 16 CPUs; Python 3.13.13; NumPy 2.5.1; SciPy 1.18.0 (with HiGHS MILP support); NetworkX 3.6.1; Matplotlib 3.11.1; pytest 9.2.0; Node.js 24.3.0; OpenSSL 3.6.2. Solver provenance is distinguished as follows. *Original Phase III audit:* Z3 CLI; exact version not recorded in the original Phase III machine-readable results. The consolidated research environment subsequently reports Z3 4.16.0 (64-bit). *Phase IV formal correction:* Z3 4.16.0 (64-bit), explicitly recorded in benchmarks/phase6_formal_correction_results.json. The Phase III results file records Python 3.13.13 and operating-system and scientific-library versions but not the Z3 version, and the Phase III audit report identifies the Z3 CLI without its version number; no solver version is retrospectively attributed to the historical Phase III run. Original experimental metadata, the subsequent Phase IV reproduction, and the final released software snapshot (v10.8.0) are kept distinct. This environment also differs from the v10.6.1 local verification ledger of Table 5 (OpenSSL 3.6.3) and from the digest-pinned external container executions (OpenSSL 3.5.0).

**Phase III artifact paths:** research_benchmark/phase3_audit.py, research_benchmark/phase3_hardened_bench.py, research_benchmark/run_phase3.py, research_benchmark/visualize_phase3.py, benchmarks/comparative_trust_domain_phase3_results.json, docs/COMPARATIVE_TRUST_DOMAIN_PHASE3_AUDIT.md, tests/test_phase3_adversarial_audit.py. **Phase IV artifact paths:** verification/phase6_kappa2_multidomain_v2_corrected.smt2, scripts/phase6_formal_correction_verify.py, benchmarks/phase6_formal_correction_results.json, docs/PHASE6_FORMAL_CORRECTION_REPORT.md, docs/PHASE4_MANUSCRIPT_EVIDENCE_SUPPLEMENT.md, tests/test_phase6_formal_correction_regression.py.

Table A1. Repository artifacts supporting each paper concept

| **Paper concept** | **Repository artifact / identifier (v10.6.1; reproducibility files v10.6.2; deployment, cross-host, and signer files v10.7.0)** |
|---|---|
| Core contracts, pinning, and advisory non-interference | ailee/domains/wallet_governance/contracts.py (WalletPolicyConfig, require_cross_domain_policy_transition, require_cross_domain_remediation, compute_inputs_commitment_hex), layers.py (Secp256k1EcdsaVerifier, check_enrolled_signing_keys, allow_geometric_veto = False), pqc_hybrid.py (StandardsPQVerifier, HybridBindingContext) |
| Governor, policy factory, and composite witness checks | ailee/domains/wallet_governance/execution_governor.py (IndependentExecutionGovernor, create_kappa2_hardened_policy, simulate_external_consensus_broadcast, remediate_integrity_with_quorum, \_validate_phase5c_witness) |
| Witness quorum, checkpoints, and watermark remediation | ailee/domains/wallet_governance/persistence.py (ContinuityCheckpoint.last_tx_nonce, .rolling_spent_sats, QuorumContinuityWitness.\_\_init\_\_, \_remediate_governed_integrity) |
| Cross-domain co-authorization and policy locks | ailee/domains/wallet_governance/trust_separation.py (PHASE6_POLICY_COAUTH_DOMAIN, PHASE6_REMEDIATION_COAUTH_DOMAIN, plan_authorized_policy_transition, KAPPA2_CROSS_DOMAIN_LOCK_CANNOT_BE_RELAXED) |
| IPC daemons, custody adapter, and unanimous verifier | ailee/domains/wallet_governance/domain_separation_ipc.py (ProcessWitnessDaemon, ProcessWitnessClient, DomainBProcessHandle, SignerAdapterProtocol, ProcessIsolatedSigner, CrossRuntimeVerifier) |
| Node.js Domain B and binary raw-transaction/PSBT parser | scripts/domain_b_approver_daemon.mjs (DOMAIN_B_REFUSES_POLICY_DOWNGRADE, DOMAIN_B_REFUSES_WATERMARK_REGRESSION, RAW_TX_OUTPUT_MISMATCH, DAILY_VELOCITY_LIMIT_EXCEEDED, --verify-only --batch; safe-integer and hex/base64 checks) |
| Pure-Rust verifier | src/bin/ailee_commitment_check.rs (Cargo.toml / Cargo.lock v10.6.1; decode_hex using as_chunks::\<2\>(); --batch NDJSON streaming) |
| Hypergraph solver, fuzzer, Z3 models, and trace scripts | scripts/phase6_hypergraph_cut.py, scripts/phase6_differential_fuzz.py, verification/phase5e_containment.smt2 (phase5e_check_model.py, phase5e_implementation_trace.py), verification/phase5f_cfr_hardened.smt2 (phase5f_verify_cfr.py, phase5f_implementation_trace.py), verification/phase6_kappa2_multidomain.smt2 (phase6_kappa2_verify.py, phase6_implementation_trace.py) |
| Regtest demonstrations and hardware probe | scripts/phase6_isolated_regtest_smoke.py, scripts/phase6_regtest_multisig_demo.py, scripts/phase6_secure_enclave_capability.swift |
| Archived benchmark JSONs | benchmarks/phase5f_cfr_hardened_results.json, benchmarks/phase6_kappa2_multidomain_results.json, benchmarks/phase5f_observed_transition_results.json, benchmarks/phase6_regtest_2of2_multisig.json, benchmarks/phase6_hypergraph_cuts.json, benchmarks/phase6_differential_fuzz_results.json, benchmarks/phase6_observed_transition_results.json |
| One-command reproducibility pipeline and pinned container (v10.6.2) | scripts/reproduce_empirical.sh, scripts/reproduce_empirical.py, Dockerfile, .dockerignore, requirements-repro.txt (Ubuntu 24.04, digest-pinned; offline, unprivileged execution) |
| External container executions and CI records (v10.6.2; December 8, 2026; logs subject to GitHub retention) | Main branch container execution (76.316 s): https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/48177191107/job/147870238476; release-tag container execution (61.693 s): https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/48177346544/job/147870780573; Phase 6 verification: https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/48177346544/job/147870780465; complete release workflow: https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/48177346544; immutable source commit: 3b0866cb68b5c67c03a713536a432d7e19f25142 |
| Deployment-gate formal model (v10.7.0) | scripts/phase6_deploy_verify.py, verification/phase6_deploy_architecture.smt2, scripts/phase6_hypergraph_cut.py, benchmarks/phase6_deployment_modeled_results.json |
| Authenticated cross-host communication (v10.7.0) | ailee/domains/wallet_governance/domain_separation_ipc.py, scripts/domain_b_approver_daemon.mjs, scripts/phase6_cross_host_verify.py, benchmarks/phase6_cross_host_network_results.json |
| Apple Secure Enclave P-256 signer (v10.7.0) | scripts/phase6_secure_enclave_signer.swift, SecureEnclaveP256Signer, SignerAdapterProtocol |
| External container execution and CI records (v10.7.0; December 8, 2026; logs subject to GitHub retention) | Main-branch container execution (123.427 s): https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/48193090602/job/147925709249; release-tag container execution (95.659 s): https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/48193299173/job/147926428201; complete main-branch CI workflow: https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/48193090602; complete release-tag CI workflow: https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/48193299173. Both executions completed 26/26 verification stages, satisfied 12/12 experimental parity checks, and passed 14/14 CI jobs. Release-tag per-suite jobs: Phase 6 formal and empirical verification: https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/48193299173/job/147926427591; Python 3.11 suite: https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/48193299173/job/147926427487; Rust: https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/48193299173/job/147926427786; TypeScript: https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/48193299173/job/147926427865; C++: https://github.com/dfeen87/AILEE-Trust-Layer/actions/runs/48193299173/job/147926427688; immutable source commit: 3deba610ef5b44a4c097660f8f2c13c95ef2a17b |
| Test suites and CI workflow | tests/test_kappa2_multidomain_prototype.py, tests/test_v10_6_1_empirical_validation.py, tests/test_release_metadata.py, tests/test_governance_v1.py, .github/workflows/ci.yml (kappa2-multidomain job) |

Table A2. Comparative Research and Formal Correction Traceability

| **Scientific claim** | **Source / implementation files** | **Formal specifications** | **Automated tests** | **Machine-readable results** |
| --- | --- | --- | --- | --- |
| 1. Monotone fault-tree equivalence and sufficient conditions | research_benchmark/models.py<br>research_benchmark/canonical.py<br>research_benchmark/solvers.py | Definition 1<br>scripts/phase6_hypergraph_cut.py | tests/test_comparative_trust_domain_benchmark.py<br>tests/test_comparative_trust_domain_phase2.py | benchmarks/comparative_trust_domain_results.json<br>benchmarks/comparative_trust_domain_phase2_results.json |
| 2. Ten-topology audit and minimum-cardinality enumeration scope | scripts/phase6_hypergraph_cut.py<br>research_benchmark/phase3_audit.py | Definition 1 | tests/test_phase3_adversarial_audit.py::test_manuscript_topologies_and_eq10_discrepancy | benchmarks/comparative_trust_domain_phase3_results.json<br>benchmarks/phase6_hypergraph_cuts.json |
| 3. Multi-backend exact solvers and independently rechecked optimality validation | research_benchmark/solvers_phase2.py<br>research_benchmark/canonical.py | ROBDD<br>Z3 QF_LIA lower-bound UNSAT re-execution<br>HiGHS 0–1 MILP<br>branch-and-bound hitting set | tests/test_comparative_trust_domain_phase2.py<br>tests/test_phase3_adversarial_audit.py | benchmarks/comparative_trust_domain_phase2_results.json<br>benchmarks/comparative_trust_domain_phase3_results.json |
| 4. Original Equation (10) counterexamples and corrected specification | ailee/domains/wallet_governance/trust_separation.py<br>ailee/domains/wallet_governance/execution_governor.py<br>scripts/domain_b_approver_daemon.mjs<br>scripts/phase6_formal_correction_verify.py | verification/phase6_kappa2_multidomain.smt2<br>verification/phase6_kappa2_multidomain_v2_corrected.smt2<br>verification/phase6_deploy_architecture.smt2 | tests/test_phase6_formal_correction_regression.py::test_formal_correction_smt_matrix_and_non_vacuity | benchmarks/phase6_formal_correction_results.json |
| 5. Concrete Domain B rotation denial and legitimate Recovery plus Domain B rotation liveness | ailee/domains/wallet_governance/trust_separation.py<br>ailee/domains/wallet_governance/execution_governor.py<br>ailee/domains/wallet_governance/domain_separation_ipc.py<br>ailee/domains/wallet_governance/persistence.py<br>scripts/domain_b_approver_daemon.mjs | verification/phase6_kappa2_multidomain_v2_corrected.smt2 | tests/test_phase6_formal_correction_regression.py | benchmarks/phase6_formal_correction_results.json<br>docs/PHASE6_FORMAL_CORRECTION_REPORT.md |
| 6. Wallet-side policy versus Bitcoin Layer-1 cryptographic failure conditioning | research_benchmark/uncertainty_and_crypto.py<br>research_benchmark/phase3_hardened_bench.py | wsh(multi(2, pub_a, pub_b)) versus E = C ∧ I ∧ P ∧ F ∧ ¬K | tests/test_phase3_adversarial_audit.py::test_expanded_crypto_conditioning_wallet_vs_l1 | benchmarks/comparative_trust_domain_phase3_results.json |
| 7. Dependency provenance uncertainty and model-completeness limitations | research_benchmark/canonical.py<br>research_benchmark/uncertainty_and_crypto.py<br>research_benchmark/phase3_hardened_bench.py | Monotone omission and conservative completion bounds | tests/test_comparative_trust_domain_phase2.py<br>tests/test_phase3_adversarial_audit.py::test_completeness_and_correlated_omissions_gate | benchmarks/comparative_trust_domain_phase2_results.json<br>benchmarks/comparative_trust_domain_phase3_results.json |

Table A2 maps each claim category to files in AILEE Trust Layer v10.8.0 [4] (commit fe3ee4ba38b4340b6065fb4fb317da1769b6a203; authoritative source snapshot https://github.com/dfeen87/AILEE-Trust-Layer/tree/fe3ee4ba38b4340b6065fb4fb317da1769b6a203). The mappings are taken from the released docs/PHASE4_MANUSCRIPT_EVIDENCE_SUPPLEMENT.md, with abbreviated repository paths expanded to full paths; long paths wrap within cells and contain no inserted spaces. An entry of the form file::name identifies an individual test. The original Phase IV regression suite comprised one formal verification test and two concrete implementation tests (3 passed in 4.14 s); the final release subsequently adds a source-only provenance regression test for offline-container compatibility, and the earlier count is preserved as a historical observation. The table does not claim that every solver produces an independently checkable formal proof certificate: the Z3 lower-bound re-execution, ROBDD, HiGHS, and branch-and-bound results are reported as solver results. The original verification/phase6_kappa2_multidomain.smt2 remains the historical specification, and verification/phase6_deploy_architecture.smt2 is the separate v10.7.0 deployment-gate model.

Table A3 reconciles the original minimum trust-domain cuts of Section 3.3 with recomputed values for the ten tested topologies. The five reference topologies and the five deployment-gate topologies originate from build_reference_topologies() and build_deployment_gate_topologies() in scripts/phase6_hypergraph_cut.py. All ten satisfy the restricted semantics of Definition 1, and we rechecked them using a separately implemented exhaustive oracle, a multi-ordering ROBDD solver, the Z3 SMT solver, the HiGHS MILP solver, and an optimized hitting-set solver. Table A2 maps the Phase III and Phase IV research artifacts. Table 3 and Table A1 are unchanged.

Table A3. Reconciliation of Original and Recomputed Minimum Trust-Domain Cuts

| **Topology identifier** | **Original κ** | **Recomputed κ** | **Minimum-cardinality cuts / all inclusion-minimal cuts** | **Representative minimum-cardinality witness** |
|---|---|---|---|---|
| v10_5_baseline_shared_host | 1 | 1 | 5 / 6 | {d_host} |
| v10_6_localhost_ipc_full | 1 | 1 | 1 / 7 | {d_ws} |
| v10_6_localhost_pruned_protocol | 2 | 2 | 6 / 6 | {d_proc_A, d_proc_B} |
| target_separated_deployment | 2 | 2 | 12 / 12 | {d_host_A, d_host_B} |
| diagnostic_shared_cloud_iam_collapse | 1 | 1 | 1 / 13 | {d_cloud_IAM} |
| deploy_separated_isolated | 2 | 2 | 18 / 18 | {d_admin_A, d_admin_B} |
| deploy_diagnostic_shared_cloud_iam | 1 | 1 | 1 / 19 | {d_cloud_IAM} |
| deploy_diagnostic_shared_supply_chain | 1 | 1 | 1 / 19 | {d_supply_chain} |
| deploy_diagnostic_shared_admin | 1 | 1 | 1 / 11 | {d_admin_shared} |
| deploy_diagnostic_shared_hsm_vendor | 1 | 1 | 1 / 9 | {d_hsm_shared} |

All ten topologies exhibit exact agreement between the original and recomputed minimum compromise thresholds. As stated in Section 2, the solver stops at the first feasible cardinality κ, so the two counts in the fourth column differ for seven of the ten tested topologies and coincide for the other three. The witnesses shown are representative, not exhaustive witness lists; the complete lists are given in the complete Phase III results and in the Phase IV Manuscript Documentation & Verification Evidence Supplement. Agreement is agreement on the supplied mathematical inputs; it does not validate the completeness of the actual operational dependencies. Runtimes are reported in Section 3.3.

Table A4 consolidates the release history, commits, pull requests, and archival DOIs for v10.5.0 through v10.8.0. Historical experimental provenance for v10.5.0 through v10.7.0 is unchanged by the later releases.

Table A4. Release history and provenance

| **Release and role** | **Commit / pull request** | **GitHub release / DOI** |
| --- | --- | --- |
| v10.5.0 (audited baseline) | Shared-host baseline; archived record only<br>main d549711087006d459f8375061052377e64ed2052; PR #113 head a43b32679ca11a687d1e64ebebb65d2411c1f124 | https://doi.org/10.5281/zenodo.23093176 |
| v10.6.0 (strengthened research prototype) | commit 3b7f593; PR #114 | https://github.com/dfeen87/AILEE-Trust-Layer/releases/tag/v10.6.0<br>https://doi.org/10.5281/zenodo.24985044 |
| v10.6.1 (empirical validation extension)<br>Hypergraph cut solver, cross-runtime differential fuzzing, direct multi-domain trace checker | commit 14220a3 | https://doi.org/10.5281/zenodo.24986560 |
| v10.6.2 (reproducibility release)<br>One-command pipeline and pinned container | First pushed as b8ff118; corrective PR commit 3b0866c changed version metadata only and altered no tests or data | https://doi.org/10.5281/zenodo.24988410 |
| v10.7.0 (deployment-gate and cross-host release)<br>Deployment-gate formal model, authenticated mutual-TLS and HMAC cross-host communication, device-local Apple Secure Enclave P-256 signer | PR #118; commit 3deba610ef5b44a4c097660f8f2c13c95ef2a17b; implementation commit 48f894f07fdb264313ae3854743d85762d917f5a | https://github.com/dfeen87/AILEE-Trust-Layer/releases/tag/v10.7.0<br>https://doi.org/10.5281/zenodo.24989540 |
| v10.8.0 (final research release)<br>Comparative trust-domain analysis, adversarial verification audit, formal specification correction; published December 9, 2026 | commit fe3ee4ba38b4340b6065fb4fb317da1769b6a203; PR #119 (research branch into feat/modeled-deployment-gates); PR #120 (into main) | https://github.com/dfeen87/AILEE-Trust-Layer/releases/tag/v10.8.0<br>https://doi.org/10.5281/zenodo.25015276 |

### Reproducibility Commands

Run inside a clone of the repository at the v10.7.0 release:

> cargo fmt --all -- --check && cargo clippy --all-targets --all-features --locked -- -D warnings
>
> cargo build --bin ailee_commitment_check --locked && cargo test --all-targets --locked --quiet
>
> PYTHONPATH=. python3 -m pytest -v tests/test_kappa2_multidomain_prototype.py tests/test_v10_6_1_empirical_validation.py tests/test_release_metadata.py
>
> PYTHONPATH=. python3 scripts/phase6_hypergraph_cut.py
>
> PYTHONPATH=. python3 scripts/phase6_deploy_verify.py
>
> PYTHONPATH=. python3 scripts/phase6_cross_host_verify.py --mode loopback-tls
>
> PYTHONPATH=. python3 scripts/phase6_differential_fuzz.py --valid-cases 400 --mutations-per-family 50
>
> PYTHONPATH=. python3 scripts/phase6_kappa2_verify.py
>
> PYTHONPATH=. python3 scripts/phase6_implementation_trace.py
>
> PYTHONPATH=. python3 scripts/phase6_regtest_multisig_demo.py
>
> swift scripts/phase6_secure_enclave_capability.swift

The following commands reproduce the Phase III and Phase IV research evidence and are run from a checkout of the immutable v10.8.0 release commit described above, not from the v10.7.0 release or a mutable research branch (the first command repeats the Phase 6 verification command listed earlier):

> PYTHONPATH=. python3 scripts/phase6_kappa2_verify.py
>
> PYTHONPATH=. python3 -m research_benchmark.run_phase3 --json-out benchmarks/comparative_trust_domain_phase3_results.json --timeout-s 3.0
>
> PYTHONPATH=. python3 scripts/phase6_formal_correction_verify.py --json-out benchmarks/phase6_formal_correction_results.json
>
> PYTHONPATH=. python3 -m pytest -v tests/test_phase6_formal_correction_regression.py tests/test_comparative_trust_domain_benchmark.py tests/test_comparative_trust_domain_phase2.py tests/test_phase3_adversarial_audit.py

Because the commands write machine-readable results to the paths shown, they should be run from a disposable checkout or with separate output destinations to preserve the archived machine-readable evidence. The combined Phase I–IV pytest suite completed with 20 passing tests in the research environment above. These are author-run results; they are not external CI results and do not constitute independent scientific replication. They show computational reproducibility only.

Alternatively, from release v10.6.2 [19] onward, the full pipeline can be run with a single command. scripts/reproduce_empirical.sh (which calls scripts/reproduce_empirical.py) runs the Rust checks (fmt, clippy -- -D warnings, and a --locked build and tests), the Node.js syntax check, Python compileall, CMake/CTest, the TypeScript checks when node_modules is present, all Z3 formal checks (Phases 5E, 5F, and 6), the hypergraph cut solver, the Phase 5E, 5F, and 6 trace checks, the 1,000-case differential fuzzer, focused and full pytest, and the offline bitcoind regtest smoke and 2-of-2 P2WSH demonstrations. It asserts exact field parity on all 10 benchmark groups in v10.6.2 (12/12 experimental parity checks in v10.7.0) without modifying the tracked benchmark JSON files. The accompanying container is built on a digest-pinned ubuntu:24.04 base (linux/amd64 and linux/arm64) and installs SHA-256-verified Z3 4.16.0, Node.js v24.3.0, Bitcoin Core v30.2, and OpenSSL 3.5.0, the last isolated under /usr/local/openssl-3.5 for ML-DSA and SLH-DSA, together with Rust 1.93.1 (--locked), a locked npm ci, and the pinned requirements-repro.txt. It runs offline as an unprivileged user. The container uses OpenSSL 3.5.0, whereas the ledger in Table 5 was recorded with OpenSSL 3.6.3.

> scripts/reproduce_empirical.sh
>
> docker build -t ailee-repro:v10.7.0 .
>
> docker run --rm --network=none ailee-repro:v10.7.0

The three container commands above build and run the v10.7.0 image. A corresponding v10.8.0 container execution (*Proposed*; not yet performed) would pin the checkout to the immutable release commit and rerun the same offline pipeline. Its results would need to be recorded and compared with the author-run Phase III and Phase IV results before the correction evidence could be described as externally reproduced, and the pipeline itself would first need to be extended to cover the Phase III and Phase IV commands listed above:

> git checkout fe3ee4ba38b4340b6065fb4fb317da1769b6a203
>
> docker build -t ailee-repro:v10.8.0 .
>
> docker run --rm --network=none ailee-repro:v10.8.0

## References

1.  Feeney Jr., D.M.: *AILEE Trust Layer*, v10.5.0 (audited baseline, commit d549711). Zenodo (2026). https://doi.org/10.5281/zenodo.23093176. This DOI is cited only as the archived record of the v10.5.0 baseline, not for v10.6.0.

2.  Krüger, M., Feeney, D.: Cryptanalysis of Aperiodic Cut-and-Project Window Maps as Candidate One-Way Functions, Version 1. Zenodo (2026). https://doi.org/10.5281/zenodo.20450437

3.  Feeney Jr., D.M.: *AILEE Trust Layer*, v10.6.0 (commit 3b7f593). Zenodo (2026). https://doi.org/10.5281/zenodo.24985044. GitHub release: https://github.com/dfeen87/AILEE-Trust-Layer/releases/tag/v10.6.0. Source repository: https://github.com/dfeen87/AILEE-Trust-Layer (repository DOI: https://doi.org/10.5281/zenodo.23271770)

4.  Feeney Jr., D.M.: *AILEE Trust Layer*, v10.8.0: Comparative Trust-Domain Analysis & Formal Verification Hardening (2026). https://github.com/dfeen87/AILEE-Trust-Layer/releases/tag/v10.8.0. Final release commit fe3ee4ba38b4340b6065fb4fb317da1769b6a203 (published December 9, 2026; immutable source snapshot: https://github.com/dfeen87/AILEE-Trust-Layer/tree/fe3ee4ba38b4340b6065fb4fb317da1769b6a203). Zenodo: https://doi.org/10.5281/zenodo.25015276

5.  Feeney Jr., D.M.: *AILEE Trust Layer*, v10.7.0 (PR #118, release commit 3deba610ef5b44a4c097660f8f2c13c95ef2a17b). Zenodo (2026). https://doi.org/10.5281/zenodo.24989540. GitHub release: https://github.com/dfeen87/AILEE-Trust-Layer/releases/tag/v10.7.0

6.  Vesely, W.E., Goldberg, F.F., Roberts, N.H., Haasl, D.F.: *Fault Tree Handbook* (NUREG-0492). U.S. Nuclear Regulatory Commission, Washington, DC (1981)

7.  Karp, R.M.: Reducibility among combinatorial problems. In: Miller, R.E., Thatcher, J.W. (eds.) *Complexity of Computer Computations*, pp. 85–103. Plenum Press, New York (1972)

8.  Sheyner, O., Haines, J., Jha, S., Lippmann, R., Wing, J.M.: Automated generation and analysis of attack graphs. In: *Proceedings of the 2002 IEEE Symposium on Security and Privacy*, pp. 254–265. IEEE Computer Society (2002). https://doi.org/10.1109/SECPRI.2002.1004377

9.  Lamport, L., Shostak, R., Pease, M.: The Byzantine generals problem. *ACM Trans. Program. Lang. Syst.* 4(3), 382–401 (1982). https://doi.org/10.1145/357172.357176

10. Castro, M., Liskov, B.: Practical Byzantine fault tolerance. In: *Proceedings of the 3rd Symposium on Operating Systems Design and Implementation (OSDI 99)*, pp. 173–186. USENIX Association, New Orleans (1999); Practical Byzantine fault tolerance and proactive recovery. *ACM Trans. Comput. Syst.* 20(4), 398–461 (2002). https://doi.org/10.1145/571637.571640

11. Berge, C.: *Hypergraphs: Combinatorics of Finite Sets*. North-Holland Mathematical Library. North-Holland, Amsterdam (1989)

12. Shirdel, G.H.: Determining the robustness of an interdependent network with a hypergraph model. *Electron. J. Graph Theory Appl.* 8(1), 120–132 (2020)

13. Amburg, I., Kleinberg, J., Benson, A.R.: Planted hitting set recovery in hypergraphs. *J. Phys. Complex.* 2(3), 035004 (2021)

14. National Institute of Standards and Technology: *FIPS 204*: Module-Lattice-Based Digital Signature Standard *(ML-DSA*). NIST, Gaithersburg, MD (2024). https://doi.org/10.6028/NIST.FIPS.204

15. National Institute of Standards and Technology: *FIPS 205*: Stateless Hash-Based Digital Signature Standard *(SLH-DSA*). NIST, Gaithersburg, MD (2024). https://doi.org/10.6028/NIST.FIPS.205

16. de Moura, L., Bjørner, N.: Z3: an efficient SMT solver. In: Ramakrishnan, C.R., Rehof, J. (eds.) Tools and Algorithms for the Construction and Analysis of Systems (TACAS 2008). Lecture Notes in Computer Science, vol. 4963, pp. 337–340. Springer, Berlin (2008). Version 4.16.0 with QF_LIA logic, invoked via z3 -smt2

17. Feeney Jr., D.M.: *AILEE Trust Layer*, v10.6.1 (commit 14220a3). Zenodo (2026). https://doi.org/10.5281/zenodo.24986560

18. Bitcoin Core developers: Bitcoin Core, v30.2.0 (bitcoind, bitcoin-cli): descriptor wallets, partially signed Bitcoin transactions (BIP-174) and wsh(multi(2,...)) scripts. https://bitcoincore.org

19. Feeney Jr., D.M.: *AILEE Trust Layer*, v10.6.2 (commits b8ff118 and 3b0866c). Zenodo (2026). https://doi.org/10.5281/zenodo.24988410

20. Beast, H., Heilman, E., Foxen Duke, I.: BIP 360: Pay-to-Merkle-Root (P2MR). Bitcoin Improvement Proposal, Draft (consensus soft fork), assigned 18 December 2024, version 0.12.1. https://github.com/bitcoin/bips/blob/master/bip-0360.mediawiki (accessed 8 December 2026)

21. National Institute of Standards and Technology: *FIPS 203*: Module-Lattice-Based Key-Encapsulation Mechanism Standard *(ML-KEM*). NIST, Gaithersburg, MD (2024). https://doi.org/10.6028/NIST.FIPS.203

22. Rundgren, A., Jordan, B., Erdtman, S.: RFC 8785: JSON Canonicalization Scheme (JCS). Internet Engineering Task Force (2020). https://www.rfc-editor.org/info/rfc8785
