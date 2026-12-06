# Deliverable C — Phase 2 Bitcoin Wallet Security Architecture & Empirical Report

**Branch:** `research/geometric-post-quantum-wallet-governance`  
**Package:** `ailee/domains/wallet_governance/` (`contracts.py`, `entropy.py`, `layers.py`)  
**Benchmark Script & Archive:** `scripts/phase2_wallet_benchmark.py`, `benchmarks/phase2_wallet_results.json`, `benchmarks/phase2_wallet_summary.csv`  
**Threat Model:** `docs/PHASE2_WALLET_THREAT_MODEL.md`

---

## 1. Architecture Summary & Security Boundaries

The Phase 2 experimental Bitcoin wallet governance engine implements a strict five-layer **deny-overrides** execution model (`E(x,t) = C ^ Q ^ I ^ P ^ T ^ A ^ ~K`):

1. **Layer 1 — Mandatory Cryptographic Validation (`validate_cryptographic_layer`):** Hard-blocks Bitcoin mainnet prefixes (`1`, `3`, `bc1`) at ingress (`MAINNET_FORBIDDEN`), validates positive integer satoshi value conservation ($\sum \text{in} = \sum \text{out} + \text{fee}$), computes canonical double-SHA256 commitment `ailee-btc-tx-commitment/v1`, and verifies secp256k1 ECDSA (`Secp256k1EcdsaVerifier`) or isolated test-fixture HMAC signatures.
2. **Layer 2 — Deterministic Operational Governance (`validate_operational_layer`):** Enforces independent `IntentRecord` binding (recipient, spend amount, owned change addresses, max fee/rate, quorum), `WalletLedgerState` replay/nonce/freshness checks, anti-downgrade policy versioning, address-reuse prohibition, and quantum-exposed script restrictions (`P2PK`, `P2PKH_REUSED`, `P2WPKH_REUSED`, `P2TR_KEY_PATH`). Independently derives the 8D vector `x = (c, q, i, p, t, e, r, h)` while ignoring `untrusted_metadata`.
3. **Layer 3 — Experimental Geometric Governance (`GeometricWalletObserver`):** Evaluates the verified 8D ticks via PR #103's `ProjectionConfig.cut_and_project_sqrt2` (8D $\to$ 4D $\mathbb{Z}[\sqrt{2}]$) and the core 5D tuple `(c, q, i, p, t)` via Phase 1's `CutAndProject5D.bi_injective` zonotope. **Can only veto or flag; never overrides L1, L2, or L4.**
4. **Layer 4 — Independent Containment (`IndependentContainmentGuard`):** Maintains an isolated fail-closed latch triggered automatically on downgrade attempts, compromised environment flags, signature failures, mainnet attempts, or $\ge 3$ consecutive rejections. Cannot be cleared by candidate proposals or Layer 3; requires a cryptographic `ContainmentReleaseToken` from an independent authority.
5. **Layer 5 — Simulated Execution & Bounded Regeneration (`WalletGovernancePipeline`, `BoundedCandidateCoordinator`):** Enforces $S_{\text{authorized}} \subseteq S_{\text{candidate}}$ on regtest/testnet simulations only. Bounded non-secret regeneration (e.g., UTXO/fee selection) is permitted **strictly** for `REJECTED_GEOMETRIC` outcomes and aborts immediately after 1 attempt on any crypto, policy, or containment failure.

---

## 2. Formal Cryptographic Entropy Preservation

Private keys, seed phrases, and signing nonces are **strictly decoupled** from geometric acceptance predicates:
- `generate_secp256k1_scalar_csprng()` samples uniformly on $[1, n-1]$ via CSPRNG rejection sampling with zero geometric filtering.
- Measured on `4,096` uniform byte vectors via `analyze_secret_byte_filtering()`:
  - **Compliant AILEE architecture (`secret_material_filtered=False`):** `acceptance_prob = 1.0`, `conditional_entropy_loss_bits = 0.0`, `input_min_entropy_bits = accepted_min_entropy_bits = 3.860449`.
  - **Erroneous key/nonce filtering anti-pattern (`secret_material_filtered=True`, accepting `< 128`):** `acceptance_prob = 0.494141`, **`conditional_entropy_loss_bits = 1.017006`**, **`max_bucket_bias_ratio = 2.229249`**, confirming how geometric filtering of secret randomness degrades min-entropy and leaks side-channel/nonce bias.

---

## 3. Experimental Results (`benchmarks/phase2_wallet_results.json`)

### 3.1 End-to-End 5-Layer Pipeline Fixtures (Real `secp256k1` ECDSA, Regtest Only)
Across all 11 operational categories (`legitimate_wallet_op`, `unauthorized_tx_request`, `tx_output_manipulation`, `permission_escalation`, `abnormal_signing_sequence`, `pubkey_exposure_p2tr`, `unsafe_address_reuse`, `replay_attempt`, `downgrade_attempt`, `compromised_wallet_state`, `coordinated_low_amplitude_tx`):
- **Expectations matched:** `11 / 11` (`100%`)
- **Unauthorized executions:** `0`
- **Median end-to-end `secp256k1` governance latency:** `210.83 µs`
- **Real-fund / mainnet exposure:** `0` (all mainnet addresses blocked at Layer 1)

### 3.2 Incremental Value on Stealth Sub-Threshold Wallet Anomalies (5 Seeds, 6k/6k/12k Splits, ~5% FRR)

When adversaries stay **strictly inside hard deterministic Layer 1 + Layer 2 thresholds**, deterministic rules alone have `FAR = 100.00%` (`ROC = 0.5000`). Augmenting Layer 1+2 with statistical/geometric Layer 3 detectors yields:

| Layer 3 Augment (`L1+L2 + ...`) | Coord. Low-Amp FAR (AUC) | Velocity Cadence FAR (AUC) | Stealth Exposure Drift FAR (AUC) | Adaptive Window Evasion FAR (AUC) |
| --- | ---: | ---: | ---: | ---: |
| `deterministic_only` | 100.00% (0.5000) | 100.00% (0.5000) | 100.00% (0.5000) | 100.00% (0.5000) |
| `plus_5D_zonotope` | 32.47% (0.9362) | 5.77% (0.9881) | 84.36% (0.6904) | 99.85% (0.4861) |
| `plus_8D_sqrt2` | 3.01% (0.9929) | **0.00%** (1.0000) | 92.38% (0.5509) | 21.45% (0.9068) |
| `plus_two_space_hybrid` | 0.29% (0.9988) | **0.00%** (1.0000) | 3.89% (0.9915) | 20.34% (0.9179) |
| `plus_iforest` | 0.007% (0.9999) | 0.02% (0.9985) | 14.21% (0.9734) | **0.00%** (1.0000) |
| **`plus_8D_mahalanobis`** | **0.003% (1.0000)** | **0.00% (1.0000)** | **0.00% (1.0000)** | **0.00% (1.0000)** |

### 3.3 Scientific Conclusions & Consensus Limitations
1. **Incremental Value of Layer 3:** Augmenting deterministic controls with an operational anomaly layer catches subtle multi-dimensional tampering (`coordinated_low_amplitude_tampering`, `abnormal_signing_velocity_cadence`) that deterministic single-axis rules miss (`100% -> <33%` FAR).
2. **Why Full-State Covariance & Two-Space Hybrid Beat Perpendicular-Only Windows:** Perpendicular-only `5D_zonotope` suffers `99.85%` FAR under `adaptive_window_evasion_tx` (due to its 2D $E_\parallel$ null space) and `84.36%` FAR on `stealth_pubkey_exposure_drift` (unwhitened low-variance coordinates); `8D_sqrt2` suffers `92.38%` FAR on `stealth_pubkey_exposure_drift` due to common-mode $(c, q)$ cancellation along $(q - \sqrt{2} c)/\sqrt{3}$. By contrast, `plus_two_space_hybrid` cuts all four stealth threats to `0.00%–20.34%` FAR, and full-state `8D_mahalanobis` achieves near-zero FAR across all four.
3. **Not a Consensus-Level Quantum-Resistant Wallet:** Wallet-level governance prevents unsafe local address reuse, key exposure, output tampering, and downgrades, **but cannot stop a quantum adversary from recovering an already-exposed on-chain secp256k1 private key and spending directly on Bitcoin Layer-1 consensus**. Consensus-level upgrades (e.g., BIP-360 P2MR + future PQ signature opcodes) remain necessary for full L1 spending security.
