; Phase 6 Kappa >= 2 Multi-Domain Safety, Non-Equivocation, and Liveness SMT2 Model.
; Explicitly models fault/compromise assumptions across 4 distinct operational domains:
;   Domain A (Comp_A): wallet coordinator, local policy state, & signer custody
;   Domain B (Comp_B): independent approval & raw-tx inspection daemon
;   Domain R (Comp_R): independent recovery/admin quorum
;   Witnesses (Comp_W_cnt out of 3): independent continuity witness daemons
; Proves that no single domain failure (Comp_A alone, Comp_B alone, Comp_R alone,
; or 1-of-3 witness compromise) permits unauthorized spend or unilateral Domain B re-keying,
; while explicitly showing Comp_A && Comp_B (2 domains) reaches unauthorized spend (kappa = 2).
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
(assert (=> (not Comp_R)
            (and (=> R_sig_valid (=> (= op 5) user_consents_remediate)))))
; 4. Witness quorum (2-of-3) requires either >= 2 honest witnesses OR >= 2 total quorum (at most Comp_W_cnt adversarial)
(define-fun witness_quorum_reached () Bool
  (>= (+ healthy_W_cnt Comp_W_cnt) 2))

; Operational execution / governance transition predicates
; Note: If Comp_A is true, adversary may ignore A_policy_ok/C_sig_valid internally,
; EXCEPT Domain A governor checks are already captured or bypassed by Comp_A.
; Modeling worst-case host compromise: Comp_A can bypass internal A checks & spoof primary_commit_ok,
; BUT STILL cannot forge Domain B signatures (I_sig_valid), Domain R signatures (R_sig_valid),
; or > Comp_W_cnt witness MACs, and must still submit to honest verifiers/co-signers!
(define-fun host_admits_exec () Bool
  (or Comp_A (and (not K) (not T) C_sig_valid A_policy_ok (> req_tx_nonce txn_nonce) (> amount 0))))

; Jointly authorized transaction execution requires host admission AND Domain B PQ signatures AND >= 2-of-3 witness commit
; Wait: in a multi-domain protocol (and on L1 2-of-2), Comp_A CANNOT forge Domain B's signature!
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

(define-fun single_domain_fault () Bool
  (<= (+ (ite Comp_A 1 0) (ite Comp_B 1 0) (ite Comp_R 1 0) (ite (>= Comp_W_cnt 2) 1 0)) 1))

; Check 1: Single compromise of Domain A CANNOT permit execution without legitimate user consent
(echo "kappa2_comp_a_alone_cannot_execute_unauthorized")
(push)
(assert Comp_A)
(assert (not Comp_B))
(assert (not Comp_R))
(assert (<= Comp_W_cnt 1))
(assert (not user_consents_tx))
(assert Executed)
(check-sat)
(pop)

; Check 2: Single compromise of Domain B CANNOT permit execution without user consent (blocked by Domain A)
(echo "kappa2_comp_b_alone_cannot_execute_unauthorized")
(push)
(assert (not Comp_A))
(assert Comp_B)
(assert (not Comp_R))
(assert (<= Comp_W_cnt 1))
(assert (not user_consents_tx))
(assert Executed)
(check-sat)
(pop)

; Check 3: Single compromise of Domain R CANNOT execute tx OR unilaterally rotate Domain B keys / relax locks
(echo "kappa2_comp_r_alone_cannot_execute_or_rotate")
(push)
(assert (not Comp_A))
(assert (not Comp_B))
(assert Comp_R)
(assert (<= Comp_W_cnt 1))
(assert (not user_consents_tx))
(assert (not user_consents_rotate))
(assert (or Executed PolicyRotated))
(check-sat)
(pop)

; Check 4: Loss or compromise of 1-of-3 witnesses CANNOT prevent watermark preservation or execute unauthorized tx
(echo "kappa2_single_witness_compromise_cannot_rollback_or_exec")
(push)
(assert (not Comp_A))
(assert (not Comp_B))
(assert (not Comp_R))
(assert (= Comp_W_cnt 1))
(assert (or (and (not user_consents_tx) Executed)
            (< Xn_next txn_nonce)
            (< spent_next spent)))
(check-sat)
(pop)

; Check 5: Remediation under single-domain Comp_A (host wiped, T=1) + honest Domain B preserves nonces & spent velocity
(echo "kappa2_remediation_under_host_wipe_preserves_watermarks")
(push)
(assert Comp_A)
(assert (not Comp_B))
(assert (not Comp_R))
(assert (<= Comp_W_cnt 1))
(assert (and (= txn_nonce 7) (= spent 500000)))
(assert Remediated)
(assert (or (< Xn_next 7) (< spent_next 500000)))
(check-sat)
(pop)

; Check 6 (SAT): 1-of-3 witness outage (healthy_W_cnt = 2, Comp_W_cnt = 0) STILL permits legitimate execution
(echo "kappa2_liveness_under_one_witness_outage")
(push)
(assert (and (not Comp_A) (not Comp_B) (not Comp_R) (= Comp_W_cnt 0) (= healthy_W_cnt 2)))
(assert (and (not K) (not T) user_consents_tx (> amount 0)))
(assert Executed)
(check-sat)
(pop)

; Check 7 (SAT): Dual compromise (Comp_A AND Comp_B simultaneously) CAN bypass -> exact bound kappa = 2
(echo "kappa2_exact_bound_two_domains_can_collude")
(push)
(assert (and Comp_A Comp_B (not Comp_R) (= Comp_W_cnt 0) (= healthy_W_cnt 2)))
(assert (not user_consents_tx))
(assert Executed)
(check-sat)
(pop)
