# Deliverable D — Phase 3 Post-Quantum Integration & Migration Governance Report

**Branch:** `research/geometric-post-quantum-wallet-governance`  
**Modules:** `ailee/domains/wallet_governance/pqc_hybrid.py`, `ailee/domains/wallet_governance/migration.py`  
**Benchmark Script & Archives:** `scripts/phase3_pqc_benchmark.py`, `benchmarks/phase3_pqc_results.json`, `benchmarks/phase3_pqc_summary.csv`

---

## 1. Standards-Based Post-Quantum Foundation & BIP Context

All post-quantum cryptographic algorithms use maintained standards-compliant implementations (zero custom cryptographic primitives):

- **NIST FIPS 204 (`ML-DSA-44`, `ML-DSA-65`, `ML-DSA-87`):** Module-lattice signatures executed via `cryptography 51.0.1` backed by OpenSSL 4.1.1 (`MLDSA44PrivateKey`, `MLDSA65PrivateKey`, `MLDSA87PrivateKey`).
- **NIST FIPS 205 (`SLH-DSA-SHA2-128s`, `SLH-DSA-SHA2-128f`):** Stateless hash-based signatures executed via OpenSSL `3.6.2` (`pkeyutl` signing/verification) as conservative lattice-independent fallback signatures.
- **NIST FIPS 203 (`ML-KEM-768`, `ML-KEM-1024`):** Key encapsulation combined with `HKDF-SHA256` and `AES-256-GCM` (`MLKEMSupportingChannel`) strictly for protecting wallet-to-cosigner communication channels, **never** as a substitute for Bitcoin transaction signatures.
- **Bitcoin BIP Context (BIP-360 / P2MR):** Verified current BIP-360 (*Pay-to-Merkle-Root*, draft) specifications: P2MR removes Taproot's quantum-vulnerable key-path spend to mitigate *long-exposure* on-chain public-key attacks while acknowledging that *short-exposure* mempool attacks and native Layer-1 post-quantum signature verification still require future Bitcoin consensus upgrades.

---

## 2. Canonical Hybrid Authorization & Attack Defenses

`HybridDualAuthorizer` enforces:

$$V_H(m, \sigma_C, \sigma_{PQ}) = V_C(m, \sigma_C) \land V_{PQ}(m, \sigma_{PQ})$$

Both signatures bind identically to `HybridBindingContext.canonical_message()`, computed via length-prefixed SHA-256 framing over:
1. Domain separator (`ailee-btc-hybrid-auth/v1`), network (`REGTEST`/`TESTNET`), and canonical 32-byte transaction commitment.
2. Classical algorithm ID + SHA-256 of classical public key, AND PQ algorithm ID + SHA-256 of PQ public key.
3. Explicit `policy_epoch` and `intent_digest_hex`.

Verified defenses (`tests/test_wallet_pqc_phase3.py`):
- **Signature substitution:** Rejected (different PQ key signature fails verification against pinned `pq_pubkey_bytes`).
- **Algorithm downgrade:** Rejected (`ALGORITHM_DOWNGRADE_OR_MISMATCH` if claimed algorithm mismatches policy/context).
- **Cross-protocol / epoch replay:** Rejected (signatures from `policy_epoch=10` fail at `policy_epoch=11`).
- **Partial-signature acceptance / silent fallback:** Rejected whenever either $V_C=0$ or $V_{PQ}=0$ (`CLASSICAL_SIGNATURE_INVALID` / `PQ_SIGNATURE_INVALID`).

### Critical Bitcoin Consensus Limitation
Every `HybridAuthorizationResult` explicitly carries `wallet_local_enforcement_only=True` and `prevents_onchain_exposed_key_spend=False`. **A post-quantum signature verified only inside wallet software cannot prevent an adversary who recovers an exposed classical private key via Shor's algorithm from broadcasting a consensus-valid transaction directly to Bitcoin miners.** Wallet-level hybrid governance secures local signing/co-signing custody and transition hygiene while consensus upgrades are developed.

---

## 3. Quantum-Aware Migration Governance & Independent Containment

`QuantumMigrationStateMachine` governs transitions across seven states:
`CLASSICAL_OPERATION` $\to$ `EXPOSURE_ASSESSMENT` $\to$ `MIGRATION_PREPARATION` $\to$ `HYBRID_AUTHORIZATION` $\to$ `MIGRATION_VERIFICATION` $\to$ `QUANTUM_RESISTANT_CONFIGURATION`, plus fail-closed `CONTAINMENT`.

- **Enforced invariant:** $\forall (s_i, s_j) \in \text{ExecutedTransitions},\ M(s_i, s_j) = 1$.
- **Anti-rollback & downgrade locking:** Once `MIGRATION_VERIFICATION` or `QUANTUM_RESISTANT_CONFIGURATION` commits with `exposed_utxos_remaining == 0` and a safe destination script (`BIP360_P2MR_SIMULATED`, `HYBRID_PQ_MULTISIG_SIMULATED`, `P2TR_SCRIPT_ONLY`, `P2WSH`), `prohibited_classical_locked = True`. Any rollback attempt to `CLASSICAL_OPERATION` is blocked (`UNSAFE_ROLLBACK_ATTEMPT`) and latches `CONTAINMENT`.
- **Exhaustive Execution Invariant Gate:** `evaluate_post_quantum_execution_gate()` was verified across all $2^8 = 256$ Boolean combinations (`tests/test_wallet_pqc_phase3.py`), confirming $A(x)=0 \lor K(x,t)=1 \lor \neg V_C \lor (\text{ReqPQ} \land \neg V_{PQ}) \lor \neg \text{IntentVerified} \implies E(x,t)=0$.
- **Independent Recovery:** Clearing `CONTAINMENT` requires a cryptographically authenticated `ContainmentReleaseToken` from an independent authority and recovers only to `EXPOSURE_ASSESSMENT`, never restoring prohibited classical states.

---

## 4. Measured Performance & Size Characteristics (`benchmarks/phase3_pqc_results.json`)

Measured locally on macOS arm64 (`Python 3.13.13`). *Note: wallet measurements do not extrapolate to Bitcoin L1 block-space scalability.*

### 4.1 Cryptographic Primitive Costs & Credential Sizes
| Primitive | Standard | Pubkey Bytes | Sig / CT Bytes | Keygen Median | Sign / Encap Median | Verify / Decap Median | Peak Traced Bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ECDSA-secp256k1` | SEC1/X9.62 | 33 | 70.96 | 169.69 µs | 172.27 µs | 161.10 µs | 258,127 |
| `ML-DSA-44` | FIPS 204 | 1,312 | 2,420 | 46.13 µs | 146.90 µs | 50.75 µs | 21,050 |
| `ML-DSA-65` | FIPS 204 | 1,952 | 3,309 | 82.73 µs | 190.35 µs | 72.88 µs | 27,166 |
| `ML-DSA-87` | FIPS 204 | 2,592 | 4,627 | 104.27 µs | 203.25 µs | 109.31 µs | 34,998 |
| `SLH-DSA-SHA2-128f` | FIPS 205 (CLI)* | 122 (32 raw) | 17,088 | 19,739 µs | 15,737 µs | 8,203 µs | 166,995 |
| `SLH-DSA-SHA2-128s` | FIPS 205 (CLI)* | 122 (32 raw) | 7,856 | 41,602 µs | 176,710 µs | 8,470 µs | 124,721 |
| `ML-KEM-768` | FIPS 203 (AEAD) | 1,184 | 1,088 | 63.06 µs | 34.19 µs | 24.94 µs | 66,776 |
| `ML-KEM-1024` | FIPS 203 (AEAD) | 1,568 | 1,568 | 89.11 µs | 42.90 µs | 30.25 µs | 11,110 |

*`SLH-DSA` timings include `openssl` CLI subprocess spawning overhead; `pubkey_bytes=122` is PEM-wrapped SubjectPublicKeyInfo containing the 32-byte raw SLH-DSA-128 public key.*

### 4.2 Cryptographic vs. Governance vs. Geometric Overhead Decomposition
| Pipeline Configuration | Median Latency | p95 Latency | Notes |
| --- | ---: | ---: | --- |
| `classical_no_geo` (`L1 secp256k1 + L2 + L4`) | 195.88 µs | 221.58 µs | Classical wallet authorization baseline |
| `classical_plus_geo` (`+ 8D Z[sqrt(2)] & 5D Decimal(80)`) | 265.50 µs | 310.13 µs | **+69.63 µs** incremental geometric overhead |
| `hybrid_mldsa65_no_geo` (`L1 secp256k1 + ML-DSA-65 + L2 + L4`) | 263.75 µs | 320.13 µs | **+67.88 µs** for FIPS 204 dual verification |
| `hybrid_mldsa65_plus_geo` (`Hybrid + Geometric`) | 327.38 µs | 388.08 µs | **+63.63 µs** incremental geometric overhead (~19.4% of total) |
| Independent containment short-circuit (`K=1`) | **4.75 µs** | 6.04 µs | Fail-closed Layer 4 check |
| 5-step migration state machine cycle | 206.06 µs | 231.83 µs | `50/50` rollback fault-injection attempts blocked & contained |

**Practical takeaway:** ML-DSA-65 verification adds minimal wallet CPU latency (`~68 µs`, total hybrid+geometric governance `~327 µs` per transaction), while credential payload size increases ~50.6× (`104 B` classical vs `5,261 B` ML-DSA-65 or `5,365 B` hybrid), dominating storage and local transport bandwidth (which `ML-KEM-768` seals in `~34 µs`).
