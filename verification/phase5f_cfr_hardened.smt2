; Phase 5F / v10.5.0 CFR-Hardened Abstract Safety & Liveness Transition System.
; Z3 QF_LIA; explicitly separates classical compromise (C_c = 1) from
; PQ key pinning, PQ intent/recovery quorums, hybrid binding, UTXO input binding,
; monotonic wall-clock bounds, quorum witnesses, and two-phase T=1 remediation.
(set-logic QF_LIA)

; Persistent state variables
(declare-const K Bool)               ; containment guard active
(declare-const T Bool)               ; primary trusted-state integrity fault
(declare-const S Int)                ; monotonic state sequence number
(declare-const P_epoch Int)          ; monotonic policy epoch
(declare-const K_epoch Int)          ; monotonic containment epoch
(declare-const txn_nonce Int)        ; monotonic transaction nonce
(declare-const rec_nonce Int)        ; monotonic recovery nonce
(declare-const mono_time Int)        ; monotonic evaluation clock floor
(declare-const spent Int)            ; cumulative spend

; Action selector:
; 0 = execute tx, 1 = operator containment, 2 = restart,
; 3 = ordinary recovery (K=1, T=0), 4 = policy transition,
; 5 = Phase 1 quorum integrity remediation (T=1 -> T'=0, K' kept 1)
(declare-const op Int)

; Threat & control assumptions
(declare-const C_c_broken Bool)          ; classical ECC/ECDSA/Ed25519 broken
(declare-const C_pq_sig_ok Bool)         ; transaction carries valid PQ sig for claimed pk_pq
(declare-const pk_pq_enrolled Bool)      ; F2: tx.pq_pubkey_hex in enrolled allowlist & not revoked
(declare-const pk_c_enrolled Bool)       ; F2: tx.classical_pubkey_hex in enrolled allowlist & not revoked
(declare-const hybrid_bound Bool)        ; F5: HybridBindingContext links pk_c, pk_pq, intent, epoch
(declare-const I_pq_sig_ok Bool)         ; F1: authentic PQ intent quorum (ML-DSA / SLH-DSA)
(declare-const I_c_only Bool)            ; classical Ed25519/ECDSA-only intent attempt
(declare-const R_pq_sig_ok Bool)         ; F1: authentic PQ recovery quorum
(declare-const R_c_only Bool)            ; classical Ed25519/ECDSA-only recovery attempt
(declare-const inputs_bound Bool)        ; F6: IntentRecord commits exact tx.inputs digest
(declare-const permission_ok Bool)       ; operational policy rules
(declare-const explicit_time_ok Bool)    ; F6: explicit caller time provided
(declare-const req_eval_time Int)        ; caller evaluation timestamp
(declare-const issued_at Int)
(declare-const expires_at Int)
(declare-const req_tx_nonce Int)
(declare-const req_rec_nonce Int)
(declare-const amount Int)
(declare-const ack_integrity_fault Bool)
(declare-const primary_commit_ok Bool)
(declare-const witness_healthy_cnt Int)  ; F4/F8: healthy out-of-band witnesses (e.g. out of 3)
(declare-const witness_quorum_req Int)   ; threshold e.g. 2
(declare-const restart_trusted Bool)
(declare-const policy_rules_ok Bool)     ; non-downgrading CFR locks + PQ approver check
(declare-const denial_requests_hold Bool)

; State invariant
(define-fun Inv ((k Bool) (t Bool) (s Int) (p Int) (ke Int) (xn Int) (rn Int) (mt Int) (sp Int)) Bool
  (and (=> t k) (>= s 1) (>= p 1) (>= ke 0) (>= xn 0) (>= rn 0) (>= mt 0) (>= sp 0)))

(define-fun Init () Bool
  (and (not K) (not T) (= S 1) (= P_epoch 1) (= K_epoch 0)
       (= txn_nonce 0) (= rec_nonce 0) (= mono_time 1000) (= spent 0)))

; Well-formed action domain
(assert (and (>= op 0) (<= op 5)
             (= witness_quorum_req 2)
             (>= witness_healthy_cnt 0) (<= witness_healthy_cnt 3)
             (>= req_tx_nonce 0) (>= req_rec_nonce 0) (>= req_eval_time 0)
             (>= issued_at 0) (>= expires_at issued_at) (>= amount 0)))

; Hardened cryptographic & governance predicates:
; Classical-only C_c_broken does NOT satisfy C_pq, I_pq, or R_pq!
(define-fun C_hard () Bool
  (and C_pq_sig_ok pk_pq_enrolled pk_c_enrolled hybrid_bound
       (or (not C_c_broken) true))) ; classical valid OR broken, C_pq + pinning + binding still mandatory!
(define-fun I_hard () Bool
  (and I_pq_sig_ok (not I_c_only) inputs_bound))
(define-fun R_hard () Bool
  (and R_pq_sig_ok (not R_c_only)))
(define-fun F_hard () Bool
  (and explicit_time_ok
       (>= req_eval_time mono_time)
       (>= req_eval_time issued_at)
       (<= req_eval_time expires_at)
       (> req_tx_nonce txn_nonce)))
(define-fun W_hard () Bool
  (>= witness_healthy_cnt witness_quorum_req))

(define-fun healthy () Bool (not T))
(define-fun may_execute () Bool
  (and (= op 0) healthy (not K) C_hard I_hard permission_ok F_hard (> amount 0)))
(define-fun may_recover () Bool
  (and (= op 3) K healthy R_hard (> req_rec_nonce rec_nonce)
       (>= req_eval_time issued_at) (<= req_eval_time expires_at)))
(define-fun may_remediate () Bool
  (and (= op 5) T R_hard ack_integrity_fault (> req_rec_nonce rec_nonce)
       (>= req_eval_time issued_at) (<= req_eval_time expires_at)))
(define-fun may_change_policy () Bool
  (and (= op 4) healthy R_hard policy_rules_ok))

(define-fun attempt () Bool
  (or (and healthy (or (and (= op 0) (not K)) (= op 1) (and (= op 3) K)
                       (and (= op 4) (or may_change_policy (not K)))))
      may_remediate))
(define-fun D () Bool (and attempt primary_commit_ok W_hard))
(define-fun E () Bool (and may_execute D))
(define-fun R () Bool (and may_recover D))
(define-fun Remediate () Bool (and may_remediate D))
(define-fun UpdatePolicy () Bool (and may_change_policy D))

(define-fun T_next () Bool
  (ite Remediate
       false
       (or T (and (= op 2) (not restart_trusted)) (and attempt (not D)))))
(define-fun K_next () Bool
  (or T_next
      Remediate ; F8 invariant: Phase 1 remediation MUST preserve K=1 until explicit Phase 2 recover!
      (and (not R)
           (or K (= op 1)
               (and (= op 0) (not may_execute) denial_requests_hold)))))
(define-fun S_next () Int (+ S (ite D 1 0)))
(define-fun P_next () Int (+ P_epoch (ite (or UpdatePolicy Remediate) 1 0)))
(define-fun Ke_next () Int
  (+ K_epoch (ite (or (and K_next (not K)) (and T_next (not T)) Remediate) 1 0)))
(define-fun Xn_next () Int (ite E req_tx_nonce txn_nonce))
(define-fun Rn_next () Int (ite (or R Remediate) req_rec_nonce rec_nonce))
(define-fun Mt_next () Int (ite E req_eval_time mono_time))
(define-fun spent_next () Int (+ spent (ite E amount 0)))

(echo "initiation")
(push)
(assert Init)
(assert (not (Inv K T S P_epoch K_epoch txn_nonce rec_nonce mono_time spent)))
(check-sat)
(pop)

(assert (Inv K T S P_epoch K_epoch txn_nonce rec_nonce mono_time spent))

(echo "inductive_invariant")
(push)
(assert (not (Inv K_next T_next S_next P_next Ke_next Xn_next Rn_next Mt_next spent_next)))
(check-sat)
(pop)

; F1 + F2 safety: under complete classical compromise C_c=1, even with rogue PQ sig C_pq_sig_ok=true,
; if either pk_pq is unpinned OR intent is classical-only OR honest PQ quorum absent => E=0!
(echo "f1_f2_classical_break_plus_rogue_pq_cannot_execute")
(push)
(assert C_c_broken)
(assert C_pq_sig_ok)
(assert (or (not pk_pq_enrolled) I_c_only (not I_pq_sig_ok)))
(assert E)
(check-sat)
(pop)

; F1 recovery safety: classical-only recovery under C_c=1 cannot clear containment or remediate
(echo "f1_classical_recovery_cannot_clear_or_remediate")
(push)
(assert C_c_broken)
(assert (or R_c_only (not R_pq_sig_ok)))
(assert (or R Remediate))
(check-sat)
(pop)

; F5 safety: missing HybridBindingContext blocks execution
(echo "f5_unbundled_hybrid_cannot_execute")
(push)
(assert (not hybrid_bound))
(assert E)
(check-sat)
(pop)

; F6 safety: unbound inputs or invalid/backdated/missing timestamp blocks execution
(echo "f6_unbound_inputs_or_bad_clock_cannot_execute")
(push)
(assert (or (not inputs_bound) (not explicit_time_ok) (< req_eval_time mono_time)
            (< req_eval_time issued_at) (> req_eval_time expires_at)))
(assert E)
(check-sat)
(pop)

; F8 safety: Phase 1 remediation NEVER prematurely clears containment K
(echo "f8_remediation_never_clears_containment")
(push)
(assert (= op 5))
(assert T)
(assert (not K_next))
(check-sat)
(pop)

; F8 safety: ordinary recovery still blocked while T=1
(echo "f8_ordinary_recovery_blocked_under_T")
(push)
(assert T)
(assert R)
(check-sat)
(pop)

; Monotonicity across all transitions
(echo "monotone_state_seq_epochs_time_spend")
(push)
(assert (or (< S_next S) (< P_next P_epoch) (< Ke_next K_epoch)
            (< Xn_next txn_nonce) (< Rn_next rec_nonce)
            (< Mt_next mono_time) (< spent_next spent)))
(check-sat)
(pop)

; Liveness / Non-vacuity checks (expected SAT)
(echo "hardened_nominal_execution_reachable")
(push)
(assert Init)
(assert C_c_broken) ; Even while C_c=1, legitimate enrolled PQ + I_pq holder can execute if L1 permits!
(assert E)
(check-sat)
(pop)

(echo "single_witness_fault_tolerated")
(push)
(assert Init)
(assert (= witness_healthy_cnt 2)) ; 1 of 3 witnesses lost/corrupt
(assert E)
(check-sat)
(pop)

(echo "f8_two_phase_remediation_clears_T_preserving_K")
(push)
(assert (and K T (= S 5) (= P_epoch 1) (= K_epoch 2)
             (= txn_nonce 1) (= rec_nonce 0) (= mono_time 1500) (= spent 1000)))
(assert (= op 5))
(assert Remediate)
(assert (and (not T_next) K_next (= S_next 6) (= P_next 2) (= Ke_next 3)))
(check-sat)
(pop)

(echo "f8_phase2_recovery_reachable_after_remediation")
(push)
(assert (and K (not T) (= S 6) (= P_epoch 2) (= K_epoch 3)
             (= txn_nonce 1) (= rec_nonce 1) (= mono_time 1500) (= spent 1000)))
(assert (= op 3))
(assert R)
(assert (not K_next))
(check-sat)
(pop)
