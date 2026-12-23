# AILEE — Targeted Formal Specification Repair and Verification Report (Equation 10)

**Branch:** `research/comparative-trust-domain-analysis`  
**Base Commit:** `48f894f07fdb264313ae3854743d85762d917f5a` (`feat/modeled-deployment-gates`, `v10.7.0`)  
**Environment (`[Observed]`):** `macOS-26.7.4-arm64`, Python `3.13.13`, `Z3 version 4.16.0 - 64 bit`, Node.js + OpenSSL CLI  
**Artifacts:**
- Original Preserved Spec: [`verification/phase6_kappa2_multidomain.smt2`](../verification/phase6_kappa2_multidomain.smt2)
- Separately Versioned Corrected Spec: [`verification/phase6_kappa2_multidomain_v2_corrected.smt2`](../verification/phase6_kappa2_multidomain_v2_corrected.smt2)
- Verification Runner: [`scripts/phase6_formal_correction_verify.py`](../scripts/phase6_formal_correction_verify.py)
- Machine-Readable Results: [`benchmarks/phase6_formal_correction_results.json`](../benchmarks/phase6_formal_correction_results.json)
- Regression Suite: [`tests/test_phase6_formal_correction_regression.py`](../tests/test_phase6_formal_correction_regression.py)

---

## 1. Original Counterexamples & Root Cause (`[Observed]`)

In `verification/phase6_kappa2_multidomain.smt2` (referenced by `scripts/phase6_kappa2_verify.py`, `scripts/phase6_implementation_trace.py`, and Equation (10) of `Cryptographic Failure Resilience (3).docx`), exhaustive testing across all `10` admissible fault configurations satisfying `single_domain_fault` and `5` unsafe outcomes yielded **`48 unsat, 2 sat`**.

### Reproduced SAT Counterexamples (`Z3 4.16.0`, preserved in `phase6_formal_correction_results.json`)
Both counterexamples violate Equation (10):
1. **Counterexample 1 (`Comp_W_cnt = 0`):** `Comp_A = false, Comp_B = true, Comp_R = false, Comp_W_cnt = 0, healthy_W_cnt = 2, op = 4, T = false, K = false, R_sig_valid = true, B_coauth_policy = true, non_downgrade_ok = true, primary_commit_ok = true, user_consents_rotate = false` $\implies$ `PolicyRotated = true` (**`sat`**).
2. **Counterexample 2 (`Comp_W_cnt = 1`):** Identical except `Comp_W_cnt = 1, healthy_W_cnt = 1` (`witness_quorum_reached = true`) $\implies$ `PolicyRotated = true` (**`sat`**).

### Root Cause (`[Observed]`)
1. **Missing `op = 4` Soundness Axiom:** Lines 79–80 of `verification/phase6_kappa2_multidomain.smt2` assert:
   ```smt2
   (assert (=> (not Comp_R)
               (and (=> R_sig_valid (=> (= op 5) user_consents_remediate)))))
   ```
   This constrains an uncompromised Recovery authority (`not Comp_R`) only on `op = 5` (`Remediated`), leaving `R_sig_valid` **unconstrained** when `op = 4` (`PolicyRotated`).
2. **Unused Predicate & Incomplete Check:** `single_domain_fault` (lines 117–118) is defined in `phase6_kappa2_multidomain.smt2` but never asserted in Checks 1–5. Check 2 (`kappa2_comp_b_alone_cannot_execute_unauthorized`) asserts `(not user_consents_tx)` and `Executed`, omitting `PolicyRotated`.
3. **Diagnosis:** **Underconstrained SMT abstraction**, NOT an implementation vulnerability.

---

## 2. Implementation Correspondence (`[Observed]`)

Direct inspection of the Python and Node.js policy-rotation and remediation code establishes that the implementation enforces the missing constraint:
- [`trust_separation.py`](../ailee/domains/wallet_governance/trust_separation.py#L2043-L2126) (`plan_authorized_policy_transition`):
  - **Unconditional Recovery Quorum Verification (lines 2043–2083):** Computes `quorum_policy_transition_commitment_bytes(req)` (`PHASE5C_POLICY_DOMAIN`) and verifies `auth.signatures` via `recovery_verifier` (`_verify_quorum_signatures`) *before* checking `intent_co_signatures`, regardless of whether `require_cross_domain_coauth` is enabled.
  - **Key Separation (`disallowed_pubkeys`, lines 2055–2063):** Explicitly rejects any signature from `intent_verifier.registered_pubkeys`, Bitcoin keys, or enrolled tx signing keys in the Recovery slot.
  - **Cross-Domain Co-Authorization (lines 2085–2126):** When `require_cross_domain_policy_transition=True` (enforced by `create_kappa2_hardened_policy`), verifies `auth.intent_co_signatures` via `intent_verifier` over `quorum_policy_coauth_commitment_bytes(req)`.
  - **Epoch, Replay, & Non-Downgrade (lines 2128–2220):** Enforces `not integrity_compromised`, `wallet_id`, `transition_id` replay protection, `expected_state_seq`, `target_policy_epoch == current_policy_epoch + 1`, expiration bounds, and `KAPPA2_CROSS_DOMAIN_LOCK_CANNOT_BE_RELAXED`.
- [`execution_governor.py`](../ailee/domains/wallet_governance/execution_governor.py#L2067-L2220) (`transition_policy`): Enforces `plan.approved` and `_commit_governed_policy_transition` (`persistence.py` lines 2776–2799) before advancing `_policy_epoch`.
- [`domain_b_approver_daemon.mjs`](../scripts/domain_b_approver_daemon.mjs#L1180-L1275): Independently enforces `wallet_id`, `expected_policy_epoch`, `transition_id` replay protection, `signed_policy_epochs` anti-equivocation, and `DOMAIN_B_REFUSES_POLICY_DOWNGRADE` on `coauth_policy_transition`, plus `DOMAIN_B_REFUSES_WATERMARK_REGRESSION` on `coauth_remediation`.
- **Secondary Implementation Observation (`[Observed]`):** In `policy_to_snapshot` (`persistence.py`), whole-number float fields (`max_fee_rate_sat_vb: 150.0`, `nominal_fee_rate_baseline_sat_vb: 10.0`) serialize as `150.0`/`10.0` in Python `json.dumps` vs. `150`/`10` in Node.js `JSON.stringify`, causing cross-runtime commitment signature mismatch when `PolicyTransitionRequest.new_policy` is non-`None` with whole-number floats (`INVALID_CRYPTOGRAPHIC_SIGNATURE`). Existing `v10.6.1` tests passed `new_policy=None` with `add_intent_approvers`.

---

## 3. Original vs. Corrected SMT Specification & Cross-Check

### Assertion Diff (`verification/phase6_kappa2_multidomain_v2_corrected.smt2`)
- **Original (`phase6_kappa2_multidomain.smt2`, lines 79–80):**
  ```smt2
  (assert (=> (not Comp_R)
              (and (=> R_sig_valid (=> (= op 5) user_consents_remediate)))))
  ```
- **Corrected (`phase6_kappa2_multidomain_v2_corrected.smt2`, lines 92–94):**
  ```smt2
  (assert (=> (not Comp_R)
              (and (=> R_sig_valid (=> (= op 4) user_consents_rotate))
                   (=> R_sig_valid (=> (= op 5) user_consents_remediate)))))
  ```
- **Justification:** Directly grounded in `plan_authorized_policy_transition` (`trust_separation.py` lines 2043–2083) and aligned with `phase6_deploy_architecture.smt2` (line 141). Assumes Recovery quorum cryptographic unforgeability and non-signing of unauthorized requests when `not Comp_R` (`[Modeled]`).

### Safety, Matrix, Non-Vacuity, and Cross-Check Results (`[Observed]`)

| Check Suite | Original (`v1`) | Corrected (`v2`) | `deploy_architecture.smt2` (`v10.7.0`) |
| --- | :---: | :---: | :---: |
| `10 x 5` Admissible Fault Matrix (`50` queries) | `48 unsat, 2 sat` | **`50 unsat, 0 sat`** | `6/6` single-infra `unsat` (diff. state repr.) |
| Universally Quantified Eq. (10) (`single_domain_fault => ~(Exec_unauth \| Rotate_unauth)`) | Not present (`sat` if run) | **`unsat`** | Equivalent single-infra check `unsat` |
| Extended Universal Eq. (10) (adds `Remediated_unauth` & watermark regression) | Not present | **`unsat`** | `unsat` under `isolated_root_faults <= 1` |
| Non-Vacuity of All `10` Admissible Fault Configs | Not checked | **`10/10 sat`** | — |
| Authorized Nominal Execution (`Executed`) | `sat` | **`sat`** | `sat` |
| Authorized Policy Rotation (`PolicyRotated`) | Not checked | **`sat`** | Not checked in named checks |
| Authorized `T=1` Remediation (`Remediated`) | Not checked | **`sat`** | Not checked in named checks |
| 1-of-3 Witness Outage & 1-Compromised-Witness Auth Exec | `sat` (outage) | **`sat` (both)** | `sat` (outage) |
| Dual Collusion `Comp_A && Comp_B` (`Executed_unauth`) | `sat` | **`sat`** | `sat` (`fail_host_A && fail_host_B`) |
| Dual Collusion `Comp_R && Comp_B` (`PolicyRotated_unauth`, `Remediated_unauth`) | — | **`sat` (both)** | — |
| Dual Collusion `Comp_A && Comp_R` (`PolicyRotated_unauth`) | — | **`unsat`** (blocked by B) | — |

**Logical Fault Count vs. Operational Root Count (`[Modeled]`):** `single_domain_fault <= 1` counts *logical domain faults* (where `Comp_W_cnt >= 2` counts as `1` logical fault), which equals operational root compromise count `kappa_model = 2` **only** when root hyperedges `Phi(d)` are disjoint across Domain A, Domain B, Domain R, and individual witnesses `W_1..W_3`. On a single workstation sharing OS root `d_ws`, `kappa_host = 1`.

---

## 4. Concrete Implementation Regression Results (`[Observed]`)

Executed [`tests/test_phase6_formal_correction_regression.py`](../tests/test_phase6_formal_correction_regression.py) (`3 passed in 4.14s`) using isolated `tmp_path` fixtures, `ProcessWitnessDaemon` (`2-of-3`), `DomainBProcessHandle` (Node.js), and `OpenSSL` `ML-DSA-65`:
1. `test_formal_correction_smt_matrix_and_non_vacuity`: **PASSED** — confirms `orig=(48 unsat, 2 sat)`, `corrected=(50 unsat, 0 sat)`, universal Eq.(10) `unsat`, `10/10` fault non-vacuity `sat`, and all liveness/collusion bounds.
2. `test_concrete_comp_b_cannot_rotate_policy_without_recovery_with_0_or_1_witness_fault`: **PASSED** — real Domain B co-signatures (`domb.request_policy_coauth`) with missing or forged Recovery signatures fail closed (`transitioned=False, policy_epoch=1`) under both `Comp_W_cnt=0` and `Comp_W_cnt=1`.
3. `test_concrete_legitimate_cross_domain_rotation_with_0_and_1_witness_outage`: **PASSED** — legitimate `(R + B)` rotation advances `policy_epoch` `1 -> 2` (`W=0`) and `2 -> 3` (`W=1`).

*(Bounded regression tests confirm these concrete scenarios do not falsify the corrected specification; they do not constitute a mechanized full-program refinement proof.)*

---

## 5. Witness Model Limitations (`[Observed]` / `[Modeled]`)

- **Symbolic Limitation:** In both `phase6_kappa2_multidomain.smt2` and `phase6_kappa2_multidomain_v2_corrected.smt2`, `witness_quorum_reached` is `(>= (+ healthy_W_cnt Comp_W_cnt) 2)`. The SMT model **does not** represent witness-reported `last_tx_nonce` or `rolling_spent_sats` payloads.
- **What IS Established Symbolically:** Watermark non-regression on `Remediated` (`op = 5`) holds whenever `not Comp_B`, because Domain B's `B_coauth_remed` soundness axiom enforces `(>= req_tx_nonce_floor txn_nonce)` and `(>= req_spent_floor spent)`.
- **What Is Supported Only by Concrete Implementation Tests:** Witness-quorum majority checkpoint survival in `_remediate_governed_integrity` (`persistence.py` lines 2551–2600) when primary storage is wiped (`bundle is None`) and `min_last_tx_nonce_floor` / `min_rolling_spent_sats_floor` rely on witness checkpoints rather than Domain B floors.

---

## 6. Manuscript Correction Register *(No Edits Applied to Submitted Manuscript)*

| Section / Item | Severity | Current Issue / Discrepancy | Proposed Replacement Wording (Traceable to Evidence) |
| --- | :---: | --- | --- |
| **Abstract** | **High** | Claims *"an exact branch-and-bound solver"* and *"unanimous commitment and signature verification across Python, Rust, and Node.js"* and cites `5/5` single-domain safety on `v10.6.1`. | Replace with *"an exact iterative-deepening combination solver"* (or reference `v2` optimized/BDD verification), *"unanimous canonical commitment and bounds checking across Python, Rust, and Node.js together with asymmetric signature verification across Python and Node.js"*, and note the `v2` corrected `op=4` SMT obligation (`50/50` exhaustive matrix `unsat`). |
| **Section 1.1** | **Medium** | Summarizes `5/5 unsat` as covering all single-domain compromise obligations without noting the `v1` `op=4` omission or min-cut-only enumeration. | Qualify Contribution 3 to specify that `phase6_kappa2_multidomain.smt2` (`v1`) omitted `(not Comp_R) => (op=4 => user_consents_rotate)`, resolved in `phase6_kappa2_multidomain_v2_corrected.smt2` (`50/50` matrix `unsat`), and clarify hypergraph solver outputs minimum-cardinality cuts (size `\kappa`). |
| **Equation (4)** | **Low** | Presents `kappa_model = 2` via `phase6_kappa2_multidomain.smt2` without distinguishing logical fault count from operational root cut count when `Comp_W_cnt >= 2`. | Add one clarifying sentence after Eq. (4) stating `kappa_model = 2` coincides with logical single-domain fault count `<= 1` under disjoint hyperedge separation across A, B, R, and individual witnesses `W_1..W_3`. |
| **Table 1** | **Medium** | Row *"Domain B only (approver and PSBT parser)"* states *"Blocked; governor compromise also required"* for all outcomes, which was true in `v1` SMT only for `Executed` and required the `v2` `op=4` axiom for `PolicyRotated`. | Annotate Table 1 (`Domain B only`) to reference both `Executed` and `PolicyRotated` (`Recovery quorum R signature required`; verified in `phase6_kappa2_multidomain_v2_corrected.smt2` and `phase6_deploy_architecture.smt2`, and observed in concrete `(R+B)` tests). |
| **Section 5.1** | **High** | States the `5/5` obligations verify Eq. (10) across single-domain compromises; actually `single_domain_fault` was unasserted in `v1` and `PolicyRotated_unauth` under `Comp_B` was `sat` in `v1`. | Document the `v1` `op=4` omission transparently (`48 unsat, 2 sat` in the `10 x 5` matrix), cite `phase6_kappa2_multidomain_v2_corrected.smt2` (`50/50 unsat` + universal Eq. (10) `unsat` + `10/10` non-vacuity), and state the witness-payload abstraction boundary. |
| **Equation (10)** | **High** | States `I(Comp_A)+I(Comp_B)+I(Comp_R)+I(W_comp>=2)<=1 => ~(Executed_unauth \| PolicyRotated_unauth)` as proven by `phase6_kappa2_multidomain.smt2`. | Retain Eq. (10) as the specification obligation verified by `phase6_kappa2_multidomain_v2_corrected.smt2` (and `phase6_deploy_architecture.smt2`), while noting `v1` `phase6_kappa2_multidomain.smt2` satisfied only `Executed_unauth` under `Comp_B` due to the missing `op=4` axiom on `not Comp_R`. |
| **Table 4** | **High** | Row `phase6_kappa2_multidomain.smt2` lists `5/5 safety unsat` without the `v1` `op=4` caveat or `v2` verification row. | Keep `phase6_kappa2_multidomain.smt2` row accurately scoped (`5/5` hardcoded checks; `48/50` matrix cells `unsat`, `2` `Comp_B` rotation counterexamples `sat`), and add a row for `phase6_kappa2_multidomain_v2_corrected.smt2` (`50/50` matrix `unsat`, universal Eq. (10) `unsat`, `10/10` non-vacuity `sat`). |
| **Section 5.5** | **Low** | Does not explicitly note that `phase6_deploy_architecture.smt2` (`v10.7.0`) already included the `op=4` `Comp_R` axiom missing from `v10.6.1`, nor that its state representation uses root-fault counts rather than `Comp_W_cnt >= 2` in Check 1. | Add explicit note that `phase6_deploy_architecture.smt2` includes `(op=4 => user_consents_rotate)` under `not Comp_R` and verify `unsat` for `W_cnt=2` explicitly as an auxiliary check, while noting witness watermark payloads remain unmodeled in `QF_LIA`. |
| **Section 6** | **Medium** | Summarizes single-domain resilience (`Comp_A, Comp_B, Comp_R, 1-of-3 witness`) and cross-runtime equivalence without noting the witness watermark abstraction limit or Python/JS float serialization quirk on `new_policy`. | Explicitly state: (1) witness watermark survival under primary wipe + `Comp_B` is tested concretely rather than modeled via witness payloads in `QF_LIA`; (2) `PolicyTransitionRequest.new_policy` whole-number floats (`150.0` vs `150`) require canonical integer/float normalization across Python and Node.js. |
| **Appendix A** | **Medium** | Lists `phase6_kappa2_multidomain.smt2` and `phase6_kappa2_verify.py` without the separately versioned `v2` specification and formal-correction artifacts. | Add entries for `verification/phase6_kappa2_multidomain_v2_corrected.smt2`, `scripts/phase6_formal_correction_verify.py`, `benchmarks/phase6_formal_correction_results.json`, and `tests/test_phase6_formal_correction_regression.py` in Table A1 and Reproducibility Commands. |
