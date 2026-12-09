; Phase 6 Section 6 Target-Deployment Infrastructure SMT2 Model (Modeled).
; Extends protocol-level domain separation with explicit infrastructure root
; failure vertices from Table 3 / Section 6:
;   - Independent physical hosts: fail_host_A, fail_host_B, fail_host_R, fail_host_W1..W3
;   - HSM / attested TEE custody roots: fail_hsm_A, fail_hsm_B, fail_hsm_R
;   - Independent organizational admins: fail_admin_A, fail_admin_B, fail_admin_R
;   - Common-mode collapse roots: fail_cloud_IAM, fail_supply_chain,
;     fail_shared_admin, fail_shared_hsm_vendor
;
; Conditionally proves kappa_deploy = 2 under explicit physical/HSM/admin
; separation axioms and demonstrates size-1 collapse under each common-mode root.
(set-logic QF_LIA)

; Protocol state variables
(declare-const K Bool)
(declare-const T Bool)
(declare-const S Int)
(declare-const P_epoch Int)
(declare-const K_epoch Int)
(declare-const txn_nonce Int)
(declare-const rec_nonce Int)
(declare-const spent Int)

; Action op: 0=execute, 1=hold, 2=restart, 3=recover, 4=rotate, 5=remediate(T=1)
(declare-const op Int)

; Physical host compromise vertices
(declare-const fail_host_A Bool)
(declare-const fail_host_B Bool)
(declare-const fail_host_R Bool)
(declare-const fail_host_W1 Bool)
(declare-const fail_host_W2 Bool)
(declare-const fail_host_W3 Bool)

; HSM / TEE custody compromise vertices + hardware custody enforcement flags
(declare-const fail_hsm_A Bool)
(declare-const fail_hsm_B Bool)
(declare-const fail_hsm_R Bool)
(declare-const hsm_enforced_A Bool)
(declare-const hsm_enforced_B Bool)
(declare-const hsm_enforced_R Bool)

; Organizational administrator compromise vertices
(declare-const fail_admin_A Bool)
(declare-const fail_admin_B Bool)
(declare-const fail_admin_R Bool)

; Shared common-mode failure vertices across domains
(declare-const fail_cloud_IAM Bool)
(declare-const fail_supply_chain Bool)
(declare-const fail_shared_admin Bool)
(declare-const fail_shared_hsm_vendor Bool)

; Legitimate operator intent / signatures
(declare-const user_consents_tx Bool)
(declare-const user_consents_rotate Bool)
(declare-const user_consents_remediate Bool)

; Protocol cryptographic & policy inputs
(declare-const C_sig_valid Bool)
(declare-const I_sig_valid Bool)
(declare-const B_rawtx_ok Bool)
(declare-const A_policy_ok Bool)
(declare-const R_sig_valid Bool)
(declare-const B_coauth_policy Bool)
(declare-const B_coauth_remed Bool)
(declare-const non_downgrade_ok Bool)
(declare-const ack_T Bool)
(declare-const healthy_W_cnt Int)
(declare-const req_tx_nonce Int)
(declare-const req_rec_nonce Int)
(declare-const req_tx_nonce_floor Int)
(declare-const req_spent_floor Int)
(declare-const amount Int)
(declare-const primary_commit_ok Bool)

; Derive effective domain compromise flags from infrastructure vertices
(define-fun Comp_A () Bool
  (or fail_host_A fail_hsm_A fail_admin_A
      fail_cloud_IAM fail_supply_chain fail_shared_admin fail_shared_hsm_vendor))

(define-fun Comp_B () Bool
  (or fail_host_B fail_hsm_B fail_admin_B
      fail_cloud_IAM fail_supply_chain fail_shared_admin fail_shared_hsm_vendor))

(define-fun Comp_R () Bool
  (or fail_host_R fail_hsm_R fail_admin_R))

(define-fun Comp_W1 () Bool (or fail_host_W1 fail_supply_chain))
(define-fun Comp_W2 () Bool (or fail_host_W2 fail_supply_chain))
(define-fun Comp_W3 () Bool (or fail_host_W3 fail_supply_chain))

(define-fun Comp_W_cnt () Int
  (+ (ite Comp_W1 1 0) (ite Comp_W2 1 0) (ite Comp_W3 1 0)))

(define-fun isolated_root_faults () Int
  (+ (ite fail_host_A 1 0) (ite fail_host_B 1 0) (ite fail_host_R 1 0)
     (ite fail_host_W1 1 0) (ite fail_host_W2 1 0) (ite fail_host_W3 1 0)
     (ite fail_hsm_A 1 0) (ite fail_hsm_B 1 0) (ite fail_hsm_R 1 0)
     (ite fail_admin_A 1 0) (ite fail_admin_B 1 0) (ite fail_admin_R 1 0)))

(define-fun common_mode_faults () Int
  (+ (ite fail_cloud_IAM 1 0) (ite fail_supply_chain 1 0)
     (ite fail_shared_admin 1 0) (ite fail_shared_hsm_vendor 1 0)))

; Raw L1 2-of-2 spend key extraction predicates (Section 2.3 & Gate #3)
(define-fun key_A_extracted () Bool
  (or fail_hsm_A fail_shared_hsm_vendor (and (not hsm_enforced_A) fail_host_A)))

(define-fun key_B_extracted () Bool
  (or fail_hsm_B fail_shared_hsm_vendor (and (not hsm_enforced_B) fail_host_B)))

(define-fun L1_unauth_direct_spend () Bool
  (and (not user_consents_tx) key_A_extracted key_B_extracted))

(assert (and (>= op 0) (<= op 5)
             (>= healthy_W_cnt 0) (<= healthy_W_cnt (- 3 Comp_W_cnt))
             (>= S 1) (>= P_epoch 1) (>= K_epoch 0)
             (>= txn_nonce 0) (>= rec_nonce 0) (>= spent 0)
             (>= req_tx_nonce 0) (>= req_rec_nonce 0)
             (>= req_tx_nonce_floor 0) (>= req_spent_floor 0)
             (>= amount 0)
             (=> T K)))

; Uncompromised domain soundness axioms
(assert (=> (not Comp_A)
            (and (=> C_sig_valid user_consents_tx)
                 (=> A_policy_ok (> req_tx_nonce txn_nonce))
                 (=> (= op 5)
                     (and (>= req_tx_nonce_floor txn_nonce)
                          (>= req_spent_floor spent))))))

(assert (=> (not Comp_B)
            (and (=> I_sig_valid (and user_consents_tx B_rawtx_ok (> req_tx_nonce txn_nonce)))
                 (=> B_coauth_policy (and user_consents_rotate non_downgrade_ok))
                 (=> B_coauth_remed (and user_consents_remediate
                                         (>= req_tx_nonce_floor txn_nonce)
                                         (>= req_spent_floor spent))))))

(assert (=> (not Comp_R)
            (and (=> R_sig_valid (=> (= op 4) user_consents_rotate))
                 (=> R_sig_valid (=> (= op 5) user_consents_remediate)))))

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

; Check 1 (UNSAT): Under separated hosts/HSMs/admins (common_mode_faults=0),
; no single infrastructure fault enables unauthorized spend, L1 bypass, or rotation (kappa_deploy >= 2).
(echo "deploy_single_infra_fault_cannot_unauth_exec_or_rotate")
(push)
(assert hsm_enforced_A)
(assert hsm_enforced_B)
(assert hsm_enforced_R)
(assert (= common_mode_faults 0))
(assert (<= isolated_root_faults 1))
(assert (not user_consents_tx))
(assert (not user_consents_rotate))
(assert (or Executed PolicyRotated L1_unauth_direct_spend))
(check-sat)
(pop)

; Check 2 (UNSAT): Single infrastructure fault preserves nonce and spent watermarks on T=1 remediation.
(echo "deploy_single_infra_fault_preserves_watermarks")
(push)
(assert hsm_enforced_A)
(assert hsm_enforced_B)
(assert hsm_enforced_R)
(assert (= common_mode_faults 0))
(assert (<= isolated_root_faults 1))
(assert (and (= txn_nonce 7) (= spent 500000)))
(assert Remediated)
(assert (or (< Xn_next 7) (< spent_next 500000)))
(check-sat)
(pop)

; Check 3 (UNSAT): With distinct enforced HSMs (Gate #3), compromising BOTH hosts A and B
; still cannot extract raw L1 spend keys for direct out-of-protocol broadcast.
(echo "deploy_dual_host_fault_blocked_from_raw_l1_key_extraction")
(push)
(assert hsm_enforced_A)
(assert hsm_enforced_B)
(assert (= common_mode_faults 0))
(assert fail_host_A)
(assert fail_host_B)
(assert (not fail_hsm_A))
(assert (not fail_hsm_B))
(assert L1_unauth_direct_spend)
(check-sat)
(pop)

; Check 4 (SAT): Liveness under 1 witness host outage (fail_host_W1) when other roots are healthy.
(echo "deploy_liveness_under_one_witness_host_fault")
(push)
(assert hsm_enforced_A)
(assert hsm_enforced_B)
(assert hsm_enforced_R)
(assert (= common_mode_faults 0))
(assert (= isolated_root_faults 1))
(assert fail_host_W1)
(assert (= healthy_W_cnt 2))
(assert (and (not K) (not T) user_consents_tx (> amount 0)))
(assert Executed)
(check-sat)
(pop)

; Check 5 (SAT): Dual host compromise (fail_host_A && fail_host_B) CAN force unauthorized Executed (exact bound kappa_deploy = 2).
(echo "deploy_exact_bound_two_hosts_can_collude")
(push)
(assert hsm_enforced_A)
(assert hsm_enforced_B)
(assert (= common_mode_faults 0))
(assert (= isolated_root_faults 2))
(assert fail_host_A)
(assert fail_host_B)
(assert (= healthy_W_cnt 2))
(assert (not user_consents_tx))
(assert Executed)
(check-sat)
(pop)

; Check 6 (SAT): Without enforced HSM custody, dual host compromise DOES extract both raw L1 keys.
(echo "deploy_without_hsm_dual_host_extracts_l1_keys")
(push)
(assert (not hsm_enforced_A))
(assert (not hsm_enforced_B))
(assert (= common_mode_faults 0))
(assert fail_host_A)
(assert fail_host_B)
(assert (not user_consents_tx))
(assert L1_unauth_direct_spend)
(check-sat)
(pop)

; Check 7 (SAT): Diagnostic collapse — shared cloud IAM bridges A & B into size-1 cut.
(echo "deploy_collapse_shared_cloud_iam_cut_1")
(push)
(assert (= isolated_root_faults 0))
(assert (= common_mode_faults 1))
(assert fail_cloud_IAM)
(assert (= healthy_W_cnt 2))
(assert (not user_consents_tx))
(assert Executed)
(check-sat)
(pop)

; Check 8 (SAT): Diagnostic collapse — shared software supply chain collapses execution & witnesses to size-1 cut.
(echo "deploy_collapse_shared_supply_chain_cut_1")
(push)
(assert (= isolated_root_faults 0))
(assert (= common_mode_faults 1))
(assert fail_supply_chain)
(assert (not user_consents_tx))
(assert Executed)
(check-sat)
(pop)

; Check 9 (SAT): Diagnostic collapse — shared admin across Domains A & B collapses cut to 1.
(echo "deploy_collapse_shared_admin_cut_1")
(push)
(assert (= isolated_root_faults 0))
(assert (= common_mode_faults 1))
(assert fail_shared_admin)
(assert (= healthy_W_cnt 2))
(assert (not user_consents_tx))
(assert Executed)
(check-sat)
(pop)

; Check 10 (SAT): Diagnostic collapse — shared HSM vendor flaw enables size-1 L1 key extraction despite separate hosts.
(echo "deploy_collapse_shared_hsm_vendor_cut_1")
(push)
(assert hsm_enforced_A)
(assert hsm_enforced_B)
(assert (= isolated_root_faults 0))
(assert (= common_mode_faults 1))
(assert fail_shared_hsm_vendor)
(assert (not user_consents_tx))
(assert L1_unauth_direct_spend)
(check-sat)
(pop)
