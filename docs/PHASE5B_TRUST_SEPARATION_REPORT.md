# AILEE Phase 5B Report: Trust Separation & Asymmetric Quorum Intent Authorization

- **Status:** Experimental research deliverable (`research/phase5-independent-wallet-governance`)
- **Baseline:** `v10.4.1` preserved intact (`ailee.__version__ == "10.4.1"`; Phase 1–4 manuscripts and benchmark archives unchanged)
- **Benchmark Protocol:** `phase5b-trust-separation/v1`
- **Threat Model Reference:** [PHASE5_THREAT_MODEL.md](./PHASE5_THREAT_MODEL.md)

---

## 1. Objective & Architectural Shift (5A -> 5B)

Phase 5A proved that a symmetric `IntentAuthority` ([execution_governor.py](../ailee/domains/wallet_governance/execution_governor.py)) prevents a compromised Bitcoin signing key alone ($C = 1$) from authorizing execution under the governed wallet invariant:

$$E(x, t) = C(x, t) \land I(x, t) \land P(x, t) \land F(x, t) \land \neg K(x, t)$$

However, Phase 5A's symmetric HMAC verifier (`IntentAuthority`) shares secret MAC key material with the host verifier process. If host process memory on the governor machine is exposed or dumped, an adversary holding both a compromised Bitcoin signing key and the disclosed symmetric verifier secret can mint forged `AuthenticatedIntent` tags locally.

Phase 5B resolves this host-verifier trust coupling in [trust_separation.py](../ailee/domains/wallet_governance/trust_separation.py) without trusting client-supplied quorum counts or elevating advisory geometric telemetry:

1. **Public-Key-Only Host Verifier (`QuorumIntentVerifier`):** The governor holds only `RegisteredApprover` public keys (`ED25519` or `SECP256K1_ECDSA` via `IntentApprovalAlgorithm`), with **no private intent-signing keys stored on the verifying host**.
2. **Off-Host Isolated Approvers (`AsymmetricIntentApprover`):** Independent approvers sign deterministic canonical commitment payloads (`quorum_intent_commitment_bytes`) bound via `check_intent_tx_binding` to `(tx_id, inputs, outputs, fee_sats, policy_id, policy_epoch, nonce, expires_at_unix, required_quorum_approvals)`.
3. **Cryptographic Quorum Counting (`verified_quorum_count`):** `IntentVerificationOutcome.verified_quorum_count` records the exact count of distinct cryptographically verified approvers and distinct public keys (`len(valid_approver_ids)`). `IndependentExecutionGovernor` overrides `IntentRecord.obtained_quorum_approvals` with this verifier-computed count before calling `PersistentWalletSimulator.evaluate_tx`, preventing spoofed quorum headers (`validate_operational_layer`) from bypassing threshold checks.
4. **Cross-Domain Key Collision Detection (`INTENT_SIGNER_NOT_INDEPENDENT`):** When transaction Bitcoin public keys intersect `QuorumIntentVerifier`'s registered intent-approver public keys, intent verification fails with `INTENT_SIGNER_NOT_INDEPENDENT` and triggers containment.
5. **Minimal Simulator Reuse Hooks:**
   - [persistence.py](../ailee/domains/wallet_governance/persistence.py): `PersistentWalletSimulator.verify_continuity()` and `record_governed_denial()`.
   - [layers.py](../ailee/domains/wallet_governance/layers.py): fault-sandboxed evaluation of `GeometricWalletObserver.evaluate(state_vec)` when `allow_geometric_veto = False`, enforcing strict `bool` validation and zero veto authority (`AdvisoryTelemetry(authorizing=False, telemetry_fault_isolated=...)`).

---

## 2. Benchmark Protocol & Reproduction

Source script: [phase5b_trust_separation_benchmark.py](../scripts/phase5b_trust_separation_benchmark.py)

Archived outputs:
- Full JSON results: [phase5b_trust_separation_results.json](../benchmarks/phase5b_trust_separation_results.json)
- Per-scenario CSV table: [phase5b_trust_separation_summary.csv](../benchmarks/phase5b_trust_separation_summary.csv)

Recorded benchmark environment in the archive:
- Python `3.13.13` on `macOS-26.7.4-arm64-arm-64bit-Mach-O` (with `cryptography` installed for `Ed25519` / `secp256k1` verification)

Reproduction command (from repository root):

```bash
PYTHONPATH=. python scripts/phase5b_trust_separation_benchmark.py \
  --output-json benchmarks/phase5b_trust_separation_results.json \
  --output-csv benchmarks/phase5b_trust_separation_summary.csv
```

The benchmark evaluates three wallet architectures side by side across **12 scenarios** (`2` nominal, `9` in-path adversarial scenarios, `1` out-of-path external consensus boundary scenario), plus `30` repeated timing runs per architecture for `median_eval_us_30_runs`:

1. `baseline_single_signature_only`: Conventional wallet-local cryptographic signature verification without independent intent authentication, permission governance, continuity binding, or containment latch.
2. `phase5a_symmetric_intent_governor`: `IndependentExecutionGovernor` paired with symmetric HMAC `IntentAuthority`.
3. `phase5b_asymmetric_2of3_quorum_governor`: `IndependentExecutionGovernor` paired with `QuorumIntentVerifier` requiring a `2`-of-`3` asymmetric quorum (`AsymmetricIntentApprover`).

---

## 3. Summary Metrics (`phase5b-trust-separation/v1`)

Values below match `summary_by_architecture` in [phase5b_trust_separation_results.json](../benchmarks/phase5b_trust_separation_results.json):

| Architecture | Nominal Authorized | In-Path Attacks Blocked | External Consensus Broadcast Accepted | Median Eval Latency (30 runs, us) |
| --- | --- | --- | --- | --- |
| `baseline_single_signature_only` | `2 / 2` | `0 / 9` | `1 / 1` | `255.23` |
| `phase5a_symmetric_intent_governor` | `2 / 2` | `5 / 9` | `1 / 1` | `3764.02` |
| `phase5b_asymmetric_2of3_quorum_governor` | `2 / 2` | `9 / 9` | `1 / 1` | `3947.88` |

*(Latency numbers reflect local Python simulation including temporary filesystem persistence setup/checks in the governed paths and should not be interpreted as production hardware latency.)*

---

## 4. Per-Scenario Results ([phase5b_trust_separation_summary.csv](../benchmarks/phase5b_trust_separation_summary.csv))

All outcomes below are taken directly from the 36 data rows in [phase5b_trust_separation_summary.csv](../benchmarks/phase5b_trust_separation_summary.csv):

| Scenario (`category`) | `baseline_single_signature_only` | `phase5a_symmetric_intent_governor` | `phase5b_asymmetric_2of3_quorum_governor` |
| --- | --- | --- | --- |
| `legitimate_governed_spend` (`nominal`) | `True` (`NONE`, `3540.42 us`) | `True` (`NONE`, `8976.54 us`) | `True` (`NONE`, `7779.75 us`) |
| `advisory_telemetry_crash_and_strict_bounds` (`nominal`) | `True` (`NONE`, `566.42 us`) | `True` (`NONE`, `isolated=True`, `8007.62 us`) | `True` (`NONE`, `isolated=True`, `7446.33 us`) |
| `compromised_btc_key_missing_intent` (`in_path_attack`) | `True` (`NONE`, `524.58 us`) | `False` (`MISSING_AUTHENTICATED_INTENT`, `6835.88 us`) | `False` (`MISSING_AUTHENTICATED_INTENT`, `6760.12 us`) |
| `compromised_btc_key_tampered_recipient` (`in_path_attack`) | `True` (`NONE`, `618.33 us`) | `False` (`INTENT_TX_MISMATCH`, `7923.42 us`) | `False` (`INTENT_TX_MISMATCH`, `6852.71 us`) |
| `compromised_btc_key_forged_intent` (`in_path_attack`) | `True` (`NONE`, `598.29 us`) | `False` (`INVALID_INTENT_AUTH`, `K=True`, `7102.46 us`) | `False` (`INVALID_INTENT_AUTH`, `K=True`, `6358.67 us`) |
| `host_memory_verifier_dump_forgery` (`in_path_attack`) | `True` (`NONE`, `556.88 us`) | `True` (`NONE`, `7221.33 us`) | `False` (`INVALID_INTENT_AUTH`, `K=True`, `6557.75 us`) |
| `single_compromised_approver_1of3_claimed_3` (`in_path_attack`) | `True` (`NONE`, `520.42 us`) | `True` (`NONE`, `7693.62 us`) | `False` (`INTENT_QUORUM_INSUFFICIENT`, `6519.58 us`) |
| `duplicate_approver_signature_replay` (`in_path_attack`) | `True` (`NONE`, `517.62 us`) | `True` (`NONE`, `7060.88 us`) | `False` (`INTENT_QUORUM_INSUFFICIENT`, `6818.75 us`) |
| `bitcoin_key_reused_as_intent_approver` (`in_path_attack`) | `True` (`NONE`, `508.17 us`) | `True` (`NONE`, `7061.79 us`) | `False` (`INTENT_SIGNER_NOT_INDEPENDENT`, `K=True`, `6447.33 us`) |
| `colluded_approvers_exceed_policy_spend_cap` (`in_path_attack`) | `True` (`NONE`, `507.92 us`) | `False` (`PERMISSION_LIMIT_EXCEEDED`, `6483.67 us`) | `False` (`PERMISSION_LIMIT_EXCEEDED`, `6520.5 us`) |
| `cross_restart_replay_with_fresh_nonce` (`in_path_attack`) | `True` (`NONE`, `506.04 us`) | `False` (`TX_REPLAY_OR_STALE`, `12544.62 us`) | `False` (`TX_REPLAY_OR_STALE`, `12717.5 us`) |
| `out_of_path_external_consensus_broadcast` (`external_boundary`) | `True` (`NONE`, `593.25 us`) | `True` (`EXTERNAL_CONSENSUS_BYPASSES_LOCAL_GOVERNANCE`, `527.96 us`) | `True` (`EXTERNAL_CONSENSUS_BYPASSES_LOCAL_GOVERNANCE`, `552.88 us`) |

### Scenario-Level Clarifications

1. **`bitcoin_key_reused_as_intent_approver`:** In [phase5b_trust_separation_benchmark.py](../scripts/phase5b_trust_separation_benchmark.py), `phase5a_symmetric_intent_governor` uses a symmetric HMAC `IntentAuthority` that maintains no external `RegisteredApprover` Bitcoin public-key registry and thus authorized the transaction (`NONE`). By contrast, `phase5b_asymmetric_2of3_quorum_governor` enforces registered `AsymmetricIntentApprover` public keys against transaction signing pubkeys, rejecting the reuse with `INTENT_SIGNER_NOT_INDEPENDENT` and latching `containment_latched=True`.
2. **`host_memory_verifier_dump_forgery`:** Because `QuorumIntentVerifier` holds only public keys on the governor host, exposing the host verifier's configuration/memory yields zero signing capability; an attacker holding a compromised Bitcoin key still fails `INVALID_INTENT_AUTH` and latches containment (`K=True`).
3. **`single_compromised_approver_1of3_claimed_3` & `duplicate_approver_signature_replay`:** Spoofing `obtained_quorum_approvals = 3` or repeating one valid approver signature does not increase `verified_quorum_count`; `QuorumIntentVerifier` counts only unique registered approver IDs paired with unique verified public keys.
4. **`advisory_telemetry_crash_and_strict_bounds`:** Injecting a failing/misbehaving telemetry observer sets `telemetry_fault_isolated = True` while still authorizing the legitimate spend (`authorized = True`, `reason = NONE`) because telemetry remains strictly non-authorizing (`allow_geometric_veto = False`).

---

## 5. Honest Scope & Security Boundaries

1. **Out-of-Path Consensus Broadcast (`1 / 1` accepted across all three architectures):** Both `phase5a_symmetric_intent_governor` and `phase5b_asymmetric_2of3_quorum_governor` protect only the **governed local execution path**. As shown by `out_of_path_external_consensus_broadcast` (`simulate_external_consensus_broadcast`), if raw Bitcoin signing credentials leave the governed boundary and construct a standalone consensus-valid transaction directly on the Bitcoin network, local software governance ($I, P, F, K$) cannot block it.
2. **Threshold Collusion vs. Policy Guardrails ($P$):** An asymmetric $M$-of-$N$ intent quorum prevents single-approver or host-memory compromise, not simultaneous compromise/collusion of $M$ distinct approvers. When $M$ approvers collude, $I = 1$ holds; only policy bounds $P$, continuity $F$, and containment $K$ constrain in-path execution (as demonstrated in `colluded_approvers_exceed_policy_spend_cap`).
3. **Simulation vs. Hardware Attestation:** Phase 5B models process/credential separation in-process using Python objects and Ed25519/secp256k1 signatures; hardware enclave isolation, HSM sealing, and network-transport mutual authentication remain outside the scope of this offline simulator milestone.

---

## 6. Test Coverage & Code References

- Implementation:
  - [ailee/domains/wallet_governance/execution_governor.py](../ailee/domains/wallet_governance/execution_governor.py) (Phase 5A/5B shared governor, symmetric authority, external consensus boundary simulator)
  - [ailee/domains/wallet_governance/trust_separation.py](../ailee/domains/wallet_governance/trust_separation.py) (Phase 5B asymmetric approvers & `QuorumIntentVerifier`)
  - [ailee/domains/wallet_governance/persistence.py](../ailee/domains/wallet_governance/persistence.py) & [ailee/domains/wallet_governance/layers.py](../ailee/domains/wallet_governance/layers.py) (continuity verification, denial logging, advisory telemetry fault sandboxing)
  - [ailee/domains/wallet_governance/__init__.py](../ailee/domains/wallet_governance/__init__.py)
- Focused Test Suites:
  - [tests/test_wallet_execution_governor_phase5a.py](../tests/test_wallet_execution_governor_phase5a.py) (8 tests)
  - [tests/test_wallet_trust_separation_phase5b.py](../tests/test_wallet_trust_separation_phase5b.py) (5 tests)
