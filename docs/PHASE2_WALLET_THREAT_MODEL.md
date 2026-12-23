# Phase 2 Threat Model & Operational State Specification — Quantum-Aware Bitcoin Wallet Governance

**Branch:** `research/geometric-post-quantum-wallet-governance` (stacked on Phase 1 `6669109` $\leftarrow$ PR #103 `4b481ef`; `main` untouched at `c3bb40a`)  
**Scope:** Simulated regtest/testnet experimental governance only. **No mainnet keys, live funds, or production signing authority.**

---

## 1. Fundamental Trust-Boundary Distinction: Wallet Governance vs. Bitcoin Consensus

A rigorous quantum-aware Bitcoin wallet threat model must separate **wallet-local signing and policy authorization** from **Bitcoin Layer-1 consensus spending security**:

> **Core Invariant:** Wallet software can govern *when, how, and whether local signing keys produce valid signatures and transactions*, and can prevent local exposure, reuse, tampering, and downgrade attacks. **Wallet software CANNOT prevent an external adversary who already holds a consensus-valid classical private key (or recovers one via Shor's algorithm from an on-chain exposed public key) from broadcasting a transaction directly to Bitcoin miners.**

| Threat Category | Attack Vector | Mitigable by Wallet Governance? | Requires Bitcoin Consensus Changes? | Governing Layer(s) |
| --- | --- | --- | --- | --- |
| Classical brute force / ECDSA nonce bias | Weak CSPRNG or biased nonce $k$ enabling lattice key recovery | **Yes** (preserve CSPRNG / RFC 6979; zero geometric filtering of keys/nonces) | No | L1 Crypto + Entropy Invariant |
| Quantum attack on **exposed on-chain pubkey** | Shor's algorithm on P2PK, spent/reused P2PKH/P2WPKH, or Taproot (P2TR) key-path UTXOs | **Partial** (avoid address reuse; migrate away from exposed scripts before CRQC arrival) | **Yes** (BIP-360 P2MR removes key-path; future PQ opcodes required for spending safety) | L2 PQ Policy + Consensus (BIP-360/PQ) |
| Quantum **short-exposure mempool** attack | CRQC derives private key from pubkey revealed in unconfirmed tx during mempool propagation | **Partial** (fee/RBF hygiene reduces exposure window; cannot eliminate mempool visibility) | **Yes** (consensus PQ signatures / commit-reveal witness) | Consensus Required |
| Unsafe key exposure & address reuse | Wallet spends from or sends change to already-spent/publicly revealed addresses | **Yes** (mandatory UTXO pubkey-exposure & reuse ledger enforcement) | No | L2 Operational Policy |
| Unauthorized signing / permission escalation | Compromised UI/agent attempts spend above tier limit or without quorum | **Yes** (strict Layer 2 scope/velocity/quorum + Layer 4 containment) | No | L2 Authority + L4 Containment |
| Transaction / PSBT manipulation | Modified outputs, substituted change address, excessive fee drain | **Yes** (canonical tx commitment + independent `IntentRecord` binding) | No | L1 Digest + L2 Intent |
| Malicious signing requests | Phishing/agent-injected request disguised with forged `"verified": true` metadata | **Yes** (untrusted metadata ignored; provenance verified independently) | No | L2 Provenance Gate |
| Compromised wallet components | Compromised candidate generator $G$ or compromised geometric observer | **Yes** (deny-overrides invariants + independent Layer 4 containment $K$) | No | L1 + L2 + L4 Containment |
| Replay and state confusion | Replayed PSBT, stale UTXO/epoch state, rolled-back monotonic nonce | **Yes** (monotonic sequence + replay ledger + freshness ceiling) | No | L2 Replay Guard |
| Downgrade attacks | Forcing wallet from Hybrid (Classical + ML-DSA/SLH-DSA) back to Classical-only | **Yes** (monotonic migration policy $M(s_i, s_j)$ + containment trigger) | No (for local co-signing) | L2/L3 Migration + L4 Containment |
| Insecure PQ migration | Unverified key binding, partial-signature acceptance, unsigned transition | **Yes** (canonical domain-separated $V_C \land V_{PQ}$ dual binding) | Yes (for L1 PQ verification) | L1 Hybrid + Migration SM |
| Adversarial circumvention of geometric layer | Null-space ($E_\parallel$) routing or adaptive window probing | **Yes, via Defense-in-Depth** (L1/L2/L4 deny-overrides; full-state covariance/hybrid) | No | L1 + L2 + L4 (never L3 alone) |

---

## 2. Multilayer Architecture & Trust Boundaries (Deny-Overrides)

```text
  Untrusted Candidate Proposal x ~ G (PSBT / Spend Request / Telemetry Claims)
          │
          ▼  (Candidate space S_candidate; NO authority)
  ┌───────────────────────────────────────────────────────────────────────┐
  │ Layer 1 — Mandatory Cryptographic Validation C(x,t), V_C, V_PQ        │
  │   • Regtest/testnet-only safety gate (mainnet prefixes hard-blocked)  │
  │   • UTXO value conservation, canonical SHA256d digest, secp256k1/PQ   │
  │   • Zero geometric filtering of keys, seeds, or signing nonces        │
  └──────────────────────────┬────────────────────────────────────────────┘
                             │ FAIL -> DENY (never regenerable)
                             ▼ PASS
  ┌───────────────────────────────────────────────────────────────────────┐
  │ Layer 2 — Deterministic Operational Governance Q, I, P, T               │
  │   • Verified IntentRecord binding (recipient, amount, change, fee)    │
  │   • Address-reuse & quantum-exposure ledger checks                    │
  │   • Authority tier, spend velocity, monotonic nonce & replay guard    │
  │   • Anti-downgrade & migration state-machine constraint M(s_i, s_j)   │
  └──────────────────────────┬────────────────────────────────────────────┘
                             │ FAIL -> DENY (never regenerable if auth fail)
                             ▼ PASS
  ┌───────────────────────────────────────────────────────────────────────┐
  │ Layer 3 — Experimental Geometric Governance A(x) (Non-Overriding)     │
  │   • Independently derived x = (c, q, i, p, t, e, r, h)                │
  │   • 8D->4D exact Z[sqrt(2)] cut-and-project & 5D->3D zonotope W       │
  │   • Can VETO or REVIEW; NEVER grants authority or overrides L1/L2/L4  │
  └──────────────────────────┬────────────────────────────────────────────┘
                             │ A(x)=0 -> VETO / Bounded non-secret regen
                             ▼ A(x)=1
  ┌───────────────────────────────────────────────────────────────────────┐
  │ Layer 4 — Independent Containment Guard K(x,t)                        │
  │   • Isolated state; triggers on breach/compromise/downgrade/fault     │
  │   • K(x,t) = 1 => E(x,t) = 0 unconditionally                          │
  │   • Cannot be cleared by candidate generator G or geometric layer     │
  └──────────────────────────┬────────────────────────────────────────────┘
                             │ K(x,t)=0
                             ▼
  ┌───────────────────────────────────────────────────────────────────────┐
  │ Layer 5 — Authorized Simulated Execution (Regtest/Fixture Only)       │
  │   • E(x,t) = C ^ Q ^ I ^ P ^ T ^ A ^ (~K) = 1                         │
  └───────────────────────────────────────────────────────────────────────┘
```

---

## 3. Structured Operational State Representation: $x = (c, q, i, p, t, e, r, h)$

Every candidate operation is mapped **exclusively from independently verified Layer 1/Layer 2 validators and local state ledgers** into an 8-dimensional dimensionless deviation vector in $[-1, 1]^8$ (represented both in exact integer ticks $[-10\,000, 10\,000]$ for `Quadratic` $\mathbb{Z}[\sqrt{2}]$ projection and in normalized $[-1, 1]$ floats/decimals for 5D zonotope / covariance analysis):

| Dim | Symbol & Name | Provenance & Trust Assumption | Normalization & Range | Mathematical Interpretation |
| --- | --- | --- | --- | --- |
| 0 | `c`: `crypto_posture_deviation` | Computed by L1 verifier from script/alg/signature audit | $[0, 1] \subset [-1, 1]$ (0 = optimal verified scheme) | Measures cryptographic posture margin (e.g. hybrid PQ vs single-sig, key age fraction) |
| 1 | `q`: `quantum_exposure_score` | Computed by L2 UTXO exposure & script-type inspector | $[0, 1] \subset [-1, 1]$ (0 = unexposed hash commitment) | Script exposure risk (P2PK / exposed P2TR key-path / reused address / mempool dwell); **not a security guarantee** |
| 2 | `i`: `intent_alignment_deviation` | Computed by L2 diff between PSBT and trusted `IntentRecord` | $[-1, 1]$ (signed amount/fee deviation vs approved budget) | Reveals subtle under/over-spend or fee/change skew within nominal bounds |
| 3 | `p`: `authority_scope_deviation` | Computed by L2 velocity & quorum ledger | $[0, 1] \subset [-1, 1]$ | Fraction of remaining spend-velocity budget / quorum threshold slack |
| 4 | `t`: `tx_integrity_deviation` | Computed by L1/L2 structural tx analyzer | $[-1, 1]$ | Structural deviation (tx weight vs nominal, output count delta, fee-rate z-deviation) |
| 5 | `e`: `environment_trust_deviation` | Computed from independent local signer/host attestation | $[0, 1] \subset [-1, 1]$ (0 = attested clean) | Host timing jitter / enclave or policy-epoch mismatch signal |
| 6 | `r`: `replay_freshness_deviation` | Computed from independent monotonic sequence & clock delta | $[0, 1] \subset [-1, 1]$ | Request age / max-age ratio & sequence gap metric |
| 7 | `h`: `historical_consistency_deviation` | Computed from local immutable spend-history baseline | $[-1, 1]$ | Signed z-deviation from wallet's historical cadence/amount distribution |

### Anti-Spoofing Provenance Rule
- Any field supplied inside an untrusted request (e.g. `claimed_quantum_safe`, `claimed_intent_ok`, `claimed_origin="VERIFIED"`) is **explicitly ignored** during feature extraction and marked untrusted if submitted without independent Layer 1/2 verification.
- Cross-dimensional coordination: an attacker attempting subtle low-amplitude tampering (e.g., increasing fee-rate slightly `t`, nudging change allocation `i`, spending near velocity cap `p`, and using a mildly aged/reused UTXO `q`) stays beneath single-axis thresholds ($|x_k| < \tau_k$) while potentially violating multidimensional joint constraints $W$.
