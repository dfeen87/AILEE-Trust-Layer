# AILEE v10.5.0 — Cryptographic Failure Resilience (CFR) Hardening & Scope

> **Experimental Research Boundary (2026-12-07):** `ailee.domains.wallet_governance`
> remains an offline, opt-in research simulator limited exclusively to simulated
> `REGTEST`/`TESTNET` fixtures (`MAINNET_FORBIDDEN`). It is **not** a production
> custody system, does **not** alter Bitcoin Layer-1 consensus, and must **not** be
> relied upon to protect real funds. Unrelated AILEE production domains (such as
> `CybersecurityGovernor` and `CybersecurityActionWrapper`) are unchanged.

---

## 1. Remediated Controls in v10.5.0 (`F1, F2, F4-witness, F5, F6, F7, F8`)

Version **v10.5.0** consolidates the Phase 5C–6 research stack onto `main` and hardens
the offline wallet execution governor (`ailee/domains/wallet_governance/`) against the
architectural and semantic gaps identified during the v10.4.2 disposition review:

| ID | Control Hardening in v10.5.0 | Primary Implementation |
| --- | --- | --- |
| **F1** | **Post-quantum intent, recovery & policy quorums:** Extends `IntentApprovalAlgorithm` with NIST FIPS 204 (`ML-DSA-44/65/87`) and FIPS 205 (`SLH-DSA-SHA2-128s/128f`). Adds `require_pq_approvers` enforcement rejecting classical (`Ed25519` / `secp256k1`) intent, recovery, and policy-transition approvals and blocking rollback of `require_pq_approvers` / `require_pq_hybrid`. | [trust_separation.py](../ailee/domains/wallet_governance/trust_separation.py), [persistence.py](../ailee/domains/wallet_governance/persistence.py) |
| **F2** | **Enrolled signing-key pinning:** `check_enrolled_signing_keys(...)` enforces allowlist membership and revocation exclusion on `tx.pq_pubkey_hex` and `tx.classical_pubkey_hex` (plus UTXO input keys). Whenever `require_pq_hybrid=True` or `enforce_enrolled_pubkeys=True`, unpinned or empty allowlists fail closed (`UNENROLLED_SIGNING_KEY`). | [layers.py](../ailee/domains/wallet_governance/layers.py), [contracts.py](../ailee/domains/wallet_governance/contracts.py) |
| **F4 (Witness / DoS)** | **Threshold witness & bounded PQC input checks:** Adds `QuorumContinuityWitness` (`M-of-N` witness quorum tolerating up to `N - M` witness faults without permitting single-witness rollback) and enforces strict PQC binary/size/timeout limits in `StandardsPQVerifier`. | [persistence.py](../ailee/domains/wallet_governance/persistence.py), [pqc_hybrid.py](../ailee/domains/wallet_governance/pqc_hybrid.py) |
| **F5** | **Enforced context-bound hybrid signatures:** Wires `HybridBindingContext` (`compute_governed_signing_message`) into Layer 1 and `IndependentExecutionGovernor` whenever `require_hybrid_binding=True`, binding classical/PQ public keys, transaction digest, network, policy epoch, and intent commitment digest. | [execution_governor.py](../ailee/domains/wallet_governance/execution_governor.py), [pqc_hybrid.py](../ailee/domains/wallet_governance/pqc_hybrid.py) |
| **F6** | **Full UTXO input & monotonic clock binding:** Adds `compute_inputs_commitment_hex` / `compute_outputs_commitment_hex`, `expected_inputs_digest` verification (`require_bound_inputs`), and mandatory monotonic caller evaluation timestamps (`require_explicit_eval_time`, persisted `monotonic_eval_time_ms`). | [contracts.py](../ailee/domains/wallet_governance/contracts.py), [execution_governor.py](../ailee/domains/wallet_governance/execution_governor.py) |
| **F7** | **Hardened Z3 safety & liveness verification:** Adds `verification/phase5f_cfr_hardened.smt2` (`9/9` safety `unsat`, `4/4` liveness `sat`) partitioning classical break (`C_c`), PQ key pinning, PQ quorums, hybrid binding, input/clock binding, and two-phase remediation, backed by defensive pytest coverage in `tests/test_v10_5_cfr_remediation.py`. | [phase5f_cfr_hardened.smt2](../verification/phase5f_cfr_hardened.smt2), [phase5f_verify_cfr.py](../scripts/phase5f_verify_cfr.py) |
| **F8** | **Non-bricking two-phase integrity remediation:** Adds `remediate_integrity_with_quorum(...)` and `verify_integrity_remediation(...)`. Under a damaged primary store or witness (`T = 1`), an authorized PQ recovery quorum monotonically advances sequence/epochs and repairs storage while **preserving `K = 1` containment and all revocations** until a separate Phase 2 `recover_with_quorum(...)` clears containment. | [execution_governor.py](../ailee/domains/wallet_governance/execution_governor.py), [persistence.py](../ailee/domains/wallet_governance/persistence.py) |
| **Default Hygiene** | **No silent PQ footgun:** `create_phase5_policy(require_pq_hybrid=True)` automatically enables F1, F2, F5, and F6 locks unless explicitly overridden, alongside `create_cfr_hardened_policy(...)`. | [execution_governor.py](../ailee/domains/wallet_governance/execution_governor.py) |

---

## 2. Unchanged Physical, Consensus & Research Boundaries (`F3, F4-Host, F9, F10`)

Software patches inside `ailee.domains.wallet_governance` **cannot** alter physical
or external protocol trust boundaries. The following constraints remain permanently in
effect in v10.5.0:

1. **`F3` — Bitcoin Layer-1 Consensus Boundary:** Local wallet checks cannot stop an
   adversary who extracts raw spend credentials or recovers classical keys on-chain from
   broadcasting consensus-valid spends directly to Bitcoin miners
   (`prevents_onchain_exposed_key_spend=False`).
2. **`F4` — Single-Host OS / Process TCB & Shared Libraries:** When run in one Python
   process on one host, root/RAM compromise or shared flaws in `cryptography` / `OpenSSL`
   still constitute a single-host cut (`kappa_local = 1` at the host TCB boundary). Hardware
   HSM/TEE isolation and geographically/administratively separate witness hosts remain
   prerequisites for multi-host fault tolerance.
3. **Total Storage Wipe Caveat:** If primary storage *and* all continuity witnesses are
   destroyed simultaneously (`initialized=False`), operators invoking remediation must
   supply `known_revoked_approver_ids` / `known_revoked_pubkeys` from out-of-band records
   rather than relying on stale pre-revocation fallback configurations.
4. **`F9` / `F10` — Telemetry Non-Authorizing & Correlation Limits:** Cut-and-project and
   temporal observers remain advisory (`allow_geometric_veto=False`), and conjunctive
   layer composition remains subject to common-cause dependence bounds rather than naive
   product-of-marginals assumptions.

---

## 3. Reproducible Verification Commands

```sh
python -m pytest -q tests/test_v10_5_cfr_remediation.py
python scripts/phase5f_verify_cfr.py
```
