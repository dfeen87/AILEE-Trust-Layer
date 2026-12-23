; Phase 5E abstract safety transition system (not executable wallet software).
; Z3 QF_LIA; unbounded mathematical integers and Boolean control observations.
(set-logic QF_LIA)

; Persistent abstract state: ordinary latch K, trusted-state loss T, sequence,
; policy and containment epochs, transaction/recovery nonces, cumulative spend.
(declare-const K Bool)
(declare-const T Bool)
(declare-const S Int)
(declare-const P_epoch Int)
(declare-const K_epoch Int)
(declare-const txn_nonce Int)
(declare-const recovery_nonce Int)
(declare-const spent Int)

; Action selector: 0 authorize/deny, 1 operator containment, 2 restart,
; 3 recovery request, 4 policy update. Inputs are predicate observations.
(declare-const op Int)
(declare-const crypto_ok Bool)
(declare-const intent_ok Bool)
(declare-const permission_ok Bool)
(declare-const freshness_ok Bool)
(declare-const primary_commit_ok Bool)
(declare-const witness_commit_ok Bool)
(declare-const denial_requests_hold Bool)
(declare-const restart_trusted Bool)
(declare-const quorum_ok Bool)
(declare-const recovery_bound Bool)
(declare-const environment_clean Bool)
(declare-const recovery_fresh Bool)
(declare-const policy_quorum_ok Bool)
(declare-const policy_bound Bool)
(declare-const policy_rules_ok Bool)
(declare-const candidate_nonce Int)
(declare-const requested_recovery_nonce Int)
(declare-const amount Int)

(define-fun Inv ((k Bool) (t Bool) (s Int) (p Int) (ke Int) (xn Int) (rn Int) (a Int)) Bool
  (and (=> t k) (>= s 1) (>= p 1) (>= ke 0) (>= xn 0) (>= rn 0) (>= a 0)))
(define-fun Init () Bool
  (and (not K) (not T) (= S 1) (= P_epoch 1) (= K_epoch 0)
       (= txn_nonce 0) (= recovery_nonce 0) (= spent 0)))

; Precondition: well-formed state and action domain; control predicates arbitrary.
(assert (and (>= op 0) (<= op 4)
             (>= candidate_nonce 0) (>= requested_recovery_nonce 0) (>= amount 0)))
(define-fun healthy () Bool (not T))
(define-fun may_execute () Bool
  (and (= op 0) healthy (not K) crypto_ok intent_ok permission_ok freshness_ok
       (> amount 0) (> candidate_nonce txn_nonce)))
(define-fun may_recover () Bool
  (and (= op 3) K healthy quorum_ok recovery_bound environment_clean recovery_fresh
       (> requested_recovery_nonce recovery_nonce)))
(define-fun may_change_policy () Bool
  (and (= op 4) healthy policy_quorum_ok policy_bound policy_rules_ok))

; An ordinary denial/recovery audit may also have a commit, but no spend.
; The abstract commit succeeds only if BOTH services report success.
(define-fun attempt () Bool
  (and healthy
       (or (and (= op 0) (not K)) (= op 1)
           (and (= op 3) K)
           (and (= op 4) (or may_change_policy (not K))))))
(define-fun D () Bool (and attempt primary_commit_ok witness_commit_ok))
(define-fun E () Bool (and may_execute D))
(define-fun R () Bool (and may_recover D))
(define-fun update_policy () Bool (and may_change_policy D))
(declare-const telemetry_a Bool)
(declare-const telemetry_b Bool)
; Advisory signal is deliberately absent from the modeled authorization gate.
(define-fun E_with_advisory ((advisory Bool)) Bool E)

(define-fun T_next () Bool
  (or T (and (= op 2) (not restart_trusted)) (and attempt (not D))))
(define-fun K_next () Bool
  (or T_next
      (and (not R) (or K (= op 1)
        (and (= op 0) (not may_execute) denial_requests_hold)))))
(define-fun S_next () Int (+ S (ite D 1 0)))
(define-fun P_next () Int (+ P_epoch (ite update_policy 1 0)))
(define-fun Ke_next () Int
  (+ K_epoch (ite (or (and K_next (not K)) (and T_next (not T))) 1 0)))
(define-fun Xn_next () Int (ite E candidate_nonce txn_nonce))
(define-fun Rn_next () Int (ite R requested_recovery_nonce recovery_nonce))
(define-fun spent_next () Int (+ spent (ite E amount 0)))

; Each unsat result discharges a negated one-step safety property. This is
; induction over this transition relation, not a proof of Python/I/O behavior.
(echo "initiation")
(push)
(assert Init)
(assert (not (Inv K T S P_epoch K_epoch txn_nonce recovery_nonce spent)))
(check-sat)
(pop)

(assert (Inv K T S P_epoch K_epoch txn_nonce recovery_nonce spent))
(echo "inductive_state_invariant")
(push)
(assert (not (Inv K_next T_next S_next P_next Ke_next Xn_next Rn_next spent_next)))
(check-sat)
(pop)

(echo "authorization_requires_all_controls_and_commit")
(push)
(assert E)
(assert (not (and crypto_ok intent_ok permission_ok freshness_ok (not K) (not T)
                  primary_commit_ok witness_commit_ok (> S_next S)
                  (> Xn_next txn_nonce) (> spent_next spent))))
(check-sat)
(pop)

(echo "denial_preserves_spend_and_transaction_nonce")
(push)
(assert (not E))
(assert (or (not (= spent_next spent)) (not (= Xn_next txn_nonce))))
(check-sat)
(pop)

(echo "containment_blocks_execution")
(push)
(assert K)
(assert E)
(check-sat)
(pop)

(echo "containment_persists_without_recovery")
(push)
(assert K)
(assert (not R))
(assert (not K_next))
(check-sat)
(pop)

(echo "recovery_requires_independent_bound_quorum_and_commit")
(push)
(assert R)
(assert (not (and K (not T) quorum_ok recovery_bound environment_clean recovery_fresh
                  primary_commit_ok witness_commit_ok (> Rn_next recovery_nonce)
                  (> S_next S) (not K_next))))
(check-sat)
(pop)

(echo "trusted_state_loss_cannot_clear_via_ordinary_recovery")
(push)
(assert T)
(assert (or E R (not K_next)))
(check-sat)
(pop)

(echo "failed_commit_fails_closed")
(push)
(assert attempt)
(assert (not D))
(assert (or E R (not K_next) (not T_next) (not (= S_next S))))
(check-sat)
(pop)

(echo "healthy_restart_preserves_state")
(push)
(assert (= op 2))
(assert restart_trusted)
(assert (not (and (= K_next K) (= T_next T) (= S_next S) (= P_next P_epoch)
                  (= Ke_next K_epoch) (= Xn_next txn_nonce)
                  (= Rn_next recovery_nonce) (= spent_next spent))))
(check-sat)
(pop)

(echo "untrusted_restart_contained")
(push)
(assert (= op 2))
(assert (not restart_trusted))
(assert (or E R (not K_next) (not T_next)))
(check-sat)
(pop)

(echo "monotone_sequences_epochs_nonces_spend")
(push)
(assert (or (< S_next S) (< P_next P_epoch) (< Ke_next K_epoch)
            (< Xn_next txn_nonce) (< Rn_next recovery_nonce) (< spent_next spent)))
(check-sat)
(pop)

(echo "policy_transition_cannot_release_containment")
(push)
(assert K)
(assert (= op 4))
(assert (not K_next))
(check-sat)
(pop)

(echo "policy_epoch_advances_only_on_authorized_commit")
(push)
(assert (not (= (> P_next P_epoch) (and may_change_policy D))))
(check-sat)
(pop)

(echo "advisory_noninterference_by_model_construction")
(push)
(assert (not (= (E_with_advisory telemetry_a) (E_with_advisory telemetry_b))))
(check-sat)
(pop)

; Non-vacuity: expected valid flows are satisfiable, no impossibility proof.
(echo "nominal_execution_reachable")
(push)
(assert Init)
(assert E)
(check-sat)
(pop)

(echo "operator_hold_reachable")
(push)
(assert Init)
(assert (= op 1))
(assert D)
(assert (and K_next (not T_next) (= S_next 2) (= Ke_next 1)))
(check-sat)
(pop)

(echo "ordinary_recovery_reachable")
(push)
; This pre-state is the initial state after the committed operator hold above.
(assert (and K (not T) (= S 2) (= P_epoch 1) (= K_epoch 1)
             (= txn_nonce 0) (= recovery_nonce 0) (= spent 0)))
(assert R)
(check-sat)
(pop)
