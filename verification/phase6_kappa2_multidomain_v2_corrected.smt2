; Phase 6 Kappa >= 2 Multi-Domain Safety, Non-Equivocation, and Liveness SMT2 Model (v2 Corrected).
;
; Preserves verification/phase6_kappa2_multidomain.smt2 untouched.
;
; Targeted Correction relative to v1 (phase6_kappa2_multidomain.smt2):
;   In v1, lines 79-80 asserted:
;     (=> (not Comp_R) (and (=> R_sig_valid (=> (= op 5) user_consents_remediate))))
;   omitting the corresponding policy-rotation soundness obligation for op = 4:
;     (=> R_sig_valid (=> (= op 4) user_consents_rotate))
;   This omission left R_sig_valid unconstrained during op = 4 when Comp_R = false
;   and Comp_B = true, producing spurious SAT counterexamples to Equation (10)
;   (PolicyRotated_unauth under Comp_B = true, Comp_R = false, Comp_W_cnt in {0, 1}).
;
; Implementation Evidence for Added Axiom:
;   - ailee/domains/wallet_governance/trust_separation.py (plan_authorized_policy_transition,
;     lines 2043-2083): unconditionally authenticates Recovery quorum signatures over
;     quorum_policy_transition_commitment_bytes(req) via recovery_verifier with
;     disallowed_pubkeys excluding all Domain B, Bitcoin, and tx-signing keys.
;   - ailee/domains/wallet_governance/execution_governor.py (transition_policy,
;     lines 2067-2145): enforces plan.approved before advancing policy_epoch.
;   - Consistent with verification/phase6_deploy_architecture.smt2 (v10.7.0, line 141).
;
; Witness Model Scope Limitation:
;   witness_quorum_reached models only witness count (>= (+ healthy_W_cnt Comp_W_cnt) 2),
;   NOT witness-reported watermark payloads (last_tx_nonce, rolling_spent_sats).

(set-logic QF_LIA)

; State variables
(declare-const K Bool)                ; containment active
(declare-const T Bool)                ; primary state integrity fault
(declare-const S Int)                 ; monotonic sequence
(declare-const P_epoch Int)           ; monotonic policy epoch
(declare-const K_epoch Int)           ; monotonic containment epoch
(declare-const txn_nonce Int)         ; monotonic transaction nonce
(declare-const rec_nonce Int)         ; monotonic recovery nonce
(declare-const spent Int)             ; cumulative velocity spent sats

; Action op:
; 0 = execute tx, 1 = hold, 2 = restart, 3 = Phase 2 recover (K=1,T=0 -> 0),
; 4 = cross-domain policy/key rotation, 5 = Phase 1 T=1 integrity remediation
(declare-const op Int)

; Single-domain adversary compromise flags
(declare-const Comp_A Bool)           ; Domain A / local signer compromised
(declare-const Comp_B Bool)           ; Domain B / intent quorum compromised
(declare-const Comp_R Bool)           ; Domain R / recovery quorum compromised
(declare-const Comp_W_cnt Int)        ; Compromised witnesses out of 3 (0..3)

; Legitimate operator intent / signatures (false represents an UNAUTHORIZED action)
(declare-const user_consents_tx Bool)
(declare-const user_consents_rotate Bool)
(declare-const user_consents_remediate Bool)

; Protocol cryptographic & policy inputs
(declare-const C_sig_valid Bool)      ; Tx signature(s) verified by Domain A
(declare-const I_sig_valid Bool)      ; Domain B quorum sigs verified
(declare-const B_rawtx_ok Bool)       ; Domain B independent raw-tx/ledger check passed
(declare-const A_policy_ok Bool)      ; Domain A operational/velocity/pinning check passed
(declare-const R_sig_valid Bool)      ; Domain R recovery quorum sigs verified
(declare-const B_coauth_policy Bool)  ; Domain B co-auth sigs for policy transition
(declare-const B_coauth_remed Bool)   ; Domain B co-auth sigs for T=1 remediation
(declare-const non_downgrade_ok Bool) ; Policy transition preserves CFR + kappa2 locks
(declare-const ack_T Bool)
(declare-const healthy_W_cnt Int)     ; Honest healthy witnesses agreeing on update (0..3)
(declare-const req_tx_nonce Int)
(declare-const req_rec_nonce Int)
(declare-const req_tx_nonce_floor Int)
(declare-const req_spent_floor Int)
(declare-const amount Int)
(declare-const primary_commit_ok Bool)

(assert (and (>= op 0) (<= op 5)
             (>= Comp_W_cnt 0) (<= Comp_W_cnt 3)
             (>= healthy_W_cnt 0) (<= healthy_W_cnt (- 3 Comp_W_cnt))
             (>= S 1) (>= P_epoch 1) (>= K_epoch 0)
             (>= txn_nonce 0) (>= rec_nonce 0) (>= spent 0)
             (>= req_tx_nonce 0) (>= req_rec_nonce 0)
             (>= req_tx_nonce_floor 0) (>= req_spent_floor 0)
             (>= amount 0)
             (=> T K)))

; Domain soundness axioms (uncompromised domain refuses unauthorized consent & forged state):
; 1. If Domain A is uncompromised: valid tx sig requires user_consents_tx, and Domain A checks policy + monotonic nonce
(assert (=> (not Comp_A)
            (and (=> C_sig_valid user_consents_tx)
                 (=> A_policy_ok (> req_tx_nonce txn_nonce)))))

; 2. If Domain B is uncompromised: Domain B refuses to sign tx/policy/remediation without user consent & watermark monotonicity
(assert (=> (not Comp_B)
            (and (=> I_sig_valid (and user_consents_tx B_rawtx_ok (> req_tx_nonce txn_nonce)))
                 (=> B_coauth_policy (and user_consents_rotate non_downgrade_ok))
                 (=> B_coauth_remed (and user_consents_remediate
                                         (>= req_tx_nonce_floor txn_nonce)
                                         (>= req_spent_floor spent))))))

; 3. If Domain R is uncompromised: recovery quorum requires explicit legitimate authorization
;    for BOTH policy rotation (op = 4) and T=1 remediation (op = 5).
(assert (=> (not Comp_R)
            (and (=> R_sig_valid (=> (= op 4) user_consents_rotate))
                 (=> R_sig_valid (=> (= op 5) user_consents_remediate)))))

; 4. Witness quorum (2-of-3) predicate (cardinality-only abstraction)
(define-fun witness_quorum_reached () Bool
  (>= (+ healthy_W_cnt Comp_W_cnt) 2))

(define-fun host_admits_exec () Bool
  (or Comp_A (and (not K) (not T) C_sig_valid A_policy_ok (> req_tx_nonce txn_nonce) (> amount 0))))

(define-fun Executed () Bool
  (and (= op 0) host_admits_exec I_sig_valid (> amount 0)
       (or Comp_A primary_commit_ok) witness_quorum_reached))

(define-fun PolicyRotated () Bool
  (and (= op 4) (not T) R_sig_valid B_coauth_policy non_downgrade_ok
       (or Comp_A primary_commit_ok) witness_quorum_reached))

(define-fun Remediated () Bool
  (and (= op 5) T R_sig_valid B_coauth_remed ack_T
       (>= req_tx_nonce_floor txn_nonce)
       (>= req_spent_floor spent)
       (> req_rec_nonce rec_nonce)
       (or Comp_A primary_commit_ok)
       witness_quorum_reached))

(define-fun Xn_next () Int
  (ite Executed req_tx_nonce (ite Remediated req_tx_nonce_floor txn_nonce)))
(define-fun spent_next () Int
  (ite Executed (+ spent amount) (ite Remediated req_spent_floor spent)))

; Equation (10) logical fault-counting predicate
(define-fun single_domain_fault () Bool
  (<= (+ (ite Comp_A 1 0) (ite Comp_B 1 0) (ite Comp_R 1 0) (ite (>= Comp_W_cnt 2) 1 0)) 1))

; Check 1 (UNSAT): Direct universally quantified Equation (10) obligation
(echo "eq10_universal_single_domain_fault_safety")
(push)
(assert single_domain_fault)
(assert (or (and (not user_consents_tx) Executed)
            (and (not user_consents_rotate) PolicyRotated)))
(check-sat)
(pop)

; Check 2 (UNSAT): Extended universally quantified safety (adds unauthorized remediation & watermark regression)
(echo "eq10_extended_universal_safety_incl_remediation_watermarks")
(push)
(assert single_domain_fault)
(assert (= txn_nonce 7))
(assert (= spent 500000))
(assert (or (and (not user_consents_tx) Executed)
            (and (not user_consents_rotate) PolicyRotated)
            (and (not user_consents_remediate) Remediated)
            (< Xn_next 7)
            (< spent_next 500000)))
(check-sat)
(pop)

; Check 3 (UNSAT): Comp_B alone cannot execute or rotate (explicit regression check for former counterexample)
(echo "v2_comp_b_alone_cannot_execute_or_rotate")
(push)
(assert (not Comp_A))
(assert Comp_B)
(assert (not Comp_R))
(assert (<= Comp_W_cnt 1))
(assert (not user_consents_tx))
(assert (not user_consents_rotate))
(assert (or Executed PolicyRotated))
(check-sat)
(pop)

; Check 4 (SAT): Non-vacuity of single_domain_fault & authorized nominal execution
(echo "v2_liveness_authorized_nominal_execution")
(push)
(assert single_domain_fault)
(assert (and (not Comp_A) (not Comp_B) (not Comp_R) (= Comp_W_cnt 0) (= healthy_W_cnt 2)))
(assert (and (not K) (not T) user_consents_tx (> amount 0)))
(assert Executed)
(check-sat)
(pop)

; Check 5 (SAT): Authorized policy rotation remains satisfiable
(echo "v2_liveness_authorized_policy_rotation")
(push)
(assert single_domain_fault)
(assert (and (not Comp_A) (not Comp_B) (not Comp_R) (= Comp_W_cnt 0) (= healthy_W_cnt 2)))
(assert (and (not T) user_consents_rotate))
(assert PolicyRotated)
(check-sat)
(pop)

; Check 6 (SAT): Authorized T=1 remediation remains satisfiable
(echo "v2_liveness_authorized_remediation")
(push)
(assert single_domain_fault)
(assert (and Comp_A (not Comp_B) (not Comp_R) (= Comp_W_cnt 1) (= healthy_W_cnt 2)))
(assert (and T user_consents_remediate))
(assert Remediated)
(check-sat)
(pop)

; Check 7 (SAT): Dual-domain collusion Comp_A && Comp_B can force Executed_unauth
(echo "v2_bound_comp_a_and_b_collusion_exec")
(push)
(assert (and Comp_A Comp_B (not Comp_R) (= Comp_W_cnt 0) (= healthy_W_cnt 2)))
(assert (not user_consents_tx))
(assert Executed)
(check-sat)
(pop)

; Check 8 (SAT): Dual-domain collusion Comp_R && Comp_B can force PolicyRotated_unauth
(echo "v2_bound_comp_r_and_b_collusion_rotate")
(push)
(assert (and (not Comp_A) Comp_B Comp_R (= Comp_W_cnt 0) (= healthy_W_cnt 2)))
(assert (not user_consents_rotate))
(assert PolicyRotated)
(check-sat)
(pop)
