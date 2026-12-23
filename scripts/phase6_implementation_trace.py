"""Check concrete multi-domain prototype transitions directly against Phase 6 kappa=2 SMT."""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    CrossRuntimeVerifier,
    DomainBProcessHandle,
    IntentApprovalAlgorithm,
    IntentRecord,
    NetworkMode,
    PolicyTransitionRequest,
    ProcessIsolatedSigner,
    ProcessWitnessDaemon,
    QuorumContinuityWitness,
    ScriptType,
    Secp256k1EcdsaVerifier,
    StandardsPQVerifier,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    assemble_policy_transition,
    assemble_quorum_recovery,
    compute_governed_signing_message,
    compute_inputs_commitment_hex,
    compute_outputs_commitment_hex,
    create_phase5_policy,
    create_phase5c_governor,
    open_phase5c_governor,
)

MODEL = Path(__file__).resolve().parents[1] / "verification" / "phase6_kappa2_multidomain.smt2"
NOW = 1_800_500_000_000
_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"


def _find_z3() -> str:
    for cand in (shutil.which("z3"), "/opt/homebrew/bin/z3", "/usr/local/bin/z3", "/usr/bin/z3"):
        if cand is not None and Path(cand).is_file():
            return cand
    raise RuntimeError("z3 binary not found")


def _solve(z3_bin: str, smt: str) -> List[str]:
    proc = subprocess.run(
        [z3_bin, "-in", "-smt2"],
        input=smt,
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip() in ("sat", "unsat")]


def _bech32_addr(tag: int) -> str:
    prog = bytes([tag]) * 20
    acc, bits, words = 0, 0, [0]
    for b in prog:
        acc = (acc << 8) | b
        bits += 8
        while bits >= 5:
            bits -= 5
            words.append((acc >> bits) & 31)
    gen = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)

    def polymod(vals: List[int]) -> int:
        chk = 1
        for v in vals:
            top = chk >> 25
            chk = ((chk & 0x1FFFFFF) << 5) ^ v
            for i in range(5):
                if (top >> i) & 1:
                    chk ^= gen[i]
        return chk

    hrp_exp = [ord(c) >> 5 for c in "bcrt"] + [0] + [ord(c) & 31 for c in "bcrt"]
    pm = polymod(hrp_exp + words + [0, 0, 0, 0, 0, 0]) ^ 1
    checksum = [(pm >> (5 * (5 - i))) & 31 for i in range(6)]
    return "bcrt1" + "".join(_CHARSET[d] for d in words + checksum)


def _encode_p2wpkh_raw(inputs: Tuple[TxInputSpec, ...], outputs: Tuple[TxOutputSpec, ...]) -> str:
    parts = [struct.pack("<I", 2), b"\x00\x01", bytes([len(inputs)])]
    for inp in inputs:
        parts.append(bytes.fromhex(inp.txid)[::-1] + struct.pack("<I", inp.vout) + b"\x00\xfd\xff\xff\xff")
    parts.append(bytes([len(outputs)]))
    for out in outputs:
        pos = out.address.rfind("1")
        data = [_CHARSET.index(c) for c in out.address[pos + 1 :]]
        acc, bits, prog = 0, 0, []
        for v in data[1:-6]:
            acc = (acc << 5) | v
            bits += 5
            while bits >= 8:
                bits -= 8
                prog.append((acc >> bits) & 0xFF)
        spk = b"\x00" + bytes([len(prog)]) + bytes(prog)
        parts.append(struct.pack("<Q", out.amount_sats) + bytes([len(spk)]) + spk)
    for _ in inputs:
        parts.append(b"\x02\x01\xaa\x01\xbb")
    parts.append(struct.pack("<I", 0))
    return b"".join(parts).hex()


def _alpha(st: Any) -> Dict[str, Any]:
    """Explicit state abstraction mapping alpha(Sigma_impl) -> Phase 6 SMT state tuple."""
    return {
        "K": bool(st.containment_active),
        "T": bool(st.integrity_compromised),
        "S": int(st.state_seq),
        "P_epoch": int(st.policy_epoch),
        "K_epoch": int(st.containment_epoch),
        "txn_nonce": int(st.last_tx_nonce),
        "rec_nonce": int(st.last_recovery_nonce),
        "spent": int(st.rolling_spent_sats),
    }


def _check_phase6_step(
    *,
    z3_bin: str,
    model_prefix: str,
    step_name: str,
    before: Dict[str, Any],
    after: Dict[str, Any],
    assignments: str,
    expected_predicate: str,
) -> Dict[str, Any]:
    """Verify concrete observed pre/post state satisfies the Phase 6 SMT transition relation."""
    b_bool = lambda v: "true" if v else "false"
    bindings = "\n".join(
        [
            f"(assert (= K {b_bool(before['K'])}))",
            f"(assert (= T {b_bool(before['T'])}))",
            f"(assert (= S {before['S']}))",
            f"(assert (= P_epoch {before['P_epoch']}))",
            f"(assert (= K_epoch {before['K_epoch']}))",
            f"(assert (= txn_nonce {before['txn_nonce']}))",
            f"(assert (= rec_nonce {before['rec_nonce']}))",
            f"(assert (= spent {before['spent']}))",
            assignments,
        ]
    )
    sat_check = "\n".join(
        [
            model_prefix,
            "(push)",
            bindings,
            f"(assert {expected_predicate})",
            f"(assert (= Xn_next {after['txn_nonce']}))",
            f"(assert (= spent_next {after['spent']}))",
            "(check-sat)",
            "(pop)",
            "(push)",
            bindings,
            f"(assert {expected_predicate})",
            f"(assert (or (not (= Xn_next {after['txn_nonce']})) (not (= spent_next {after['spent']}))))",
            "(check-sat)",
            "(pop)",
        ]
    )
    res = _solve(z3_bin, sat_check)
    matched = res == ["sat", "unsat"]
    return {
        "name": step_name,
        "matched": matched,
        "solver": res,
        "before": before,
        "after": after,
    }


def run_trace() -> Dict[str, Any]:
    z3_bin = _find_z3()
    raw_lines = MODEL.read_text(encoding="utf-8").splitlines()
    cut_idx = next(i for i, ln in enumerate(raw_lines) if ln.startswith("; Check 1:"))
    model_prefix = "\n".join(raw_lines[:cut_idx])

    rows: List[Dict[str, Any]] = []
    with contextlib.ExitStack() as stack:
        tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="p6-tr-")))
        sock_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="p6-sk-")))

        wd1 = stack.enter_context(
            ProcessWitnessDaemon.start(
                socket_path=sock_dir / "w1.sock",
                witness_path=tmp_dir / "w1" / "cp.json",
                integrity_key=b"p6t-w1-key-32bytes-padding-00001",
            )
        )
        wd2 = stack.enter_context(
            ProcessWitnessDaemon.start(
                socket_path=sock_dir / "w2.sock",
                witness_path=tmp_dir / "w2" / "cp.json",
                integrity_key=b"p6t-w2-key-32bytes-padding-00002",
            )
        )
        wd3 = stack.enter_context(
            ProcessWitnessDaemon.start(
                socket_path=sock_dir / "w3.sock",
                witness_path=tmp_dir / "w3" / "cp.json",
                integrity_key=b"p6t-w3-key-32bytes-padding-00003",
            )
        )
        sig_c = stack.enter_context(
            ProcessIsolatedSigner.start(
                socket_path=sock_dir / "sig_c.sock",
                key_id="p6t-btc",
                algorithm="secp256k1-ECDSA-SHA256",
            )
        )
        sig_c2 = stack.enter_context(
            ProcessIsolatedSigner.start(
                socket_path=sock_dir / "sig_c2.sock",
                key_id="p6t-btc-2",
                algorithm="secp256k1-ECDSA-SHA256",
            )
        )
        pol = create_default_trace_policy(sig_c.pubkey_hex, sig_c2.pubkey_hex)
        domb = stack.enter_context(
            DomainBProcessHandle.start(
                socket_path=sock_dir / "domb.sock",
                state_dir=tmp_dir / "domb_state",
                wallet_id="p6t-wallet",
                policy=pol,
                approvers=(("node-b-1", "Ed25519"), ("node-b-2", "Ed25519")),
            )
        )

        def _stop_w3() -> None:
            wd3.proc.terminate()
            wd3.proc.wait(timeout=5)

        return run_trace_on_handles(
            tmp_dir=tmp_dir,
            domb=domb,
            witness_clients=(wd1.client(), wd2.client(), wd3.client()),
            stop_witness3_fn=_stop_w3,
            sig_c=sig_c,
            sig_c2=sig_c2,
            pol=pol,
            z3_bin=z3_bin,
            model_prefix=model_prefix,
        )


def create_default_trace_policy(pubkey_a: str, pubkey_b: str) -> Any:
    return create_phase5_policy(
        require_pq_hybrid=False,
        min_policy_version=2,
        daily_velocity_limit_sats=300_000,
        require_pq_approvers=False,
        enforce_enrolled_pubkeys=True,
        enrolled_classical_pubkeys=(pubkey_a, pubkey_b),
        require_hybrid_binding=False,
        require_bound_inputs=True,
        require_explicit_eval_time=True,
        require_cross_domain_policy_transition=True,
        require_cross_domain_remediation=True,
    )


def run_trace_on_handles(
    *,
    tmp_dir: Path,
    domb: DomainBProcessHandle,
    witness_clients: Tuple[Any, Any, Any],
    stop_witness3_fn: Callable[[], None],
    sig_c: ProcessIsolatedSigner,
    sig_c2: ProcessIsolatedSigner,
    pol: Any,
    z3_bin: Optional[str] = None,
    model_prefix: Optional[str] = None,
) -> Dict[str, Any]:
    if z3_bin is None:
        z3_bin = _find_z3()
    if model_prefix is None:
        raw_lines = MODEL.read_text(encoding="utf-8").splitlines()
        cut_idx = next(i for i, ln in enumerate(raw_lines) if ln.startswith("; Check 1:"))
        model_prefix = "\n".join(raw_lines[:cut_idx])

    addr_in = _bech32_addr(0x11)
    addr_dst = _bech32_addr(0x22)
    addr_chg = _bech32_addr(0x33)
    addr_in2 = _bech32_addr(0x44)
    addr_dst2 = _bech32_addr(0x55)
    addr_chg2 = _bech32_addr(0x66)
    rows: List[Dict[str, Any]] = []
    if True:
        r1 = AsymmetricIntentApprover.generate("p6-rec-1", algorithm=IntentApprovalAlgorithm.SECP256K1_ECDSA)
        r2 = AsymmetricIntentApprover.generate("p6-rec-2", algorithm=IntentApprovalAlgorithm.SECP256K1_ECDSA)
        auth_sec = b"p6t-auth-secret-32-bytes-padding"
        int_key = b"p6t-int-key-32-bytes-padding-001"
        state_dir = tmp_dir / "doma_state"
        qw = QuorumContinuityWitness(witness_clients, min_quorum=2)
        gov = create_phase5c_governor(
            state_dir,
            wallet_id="p6t-wallet",
            classical_verifier=Secp256k1EcdsaVerifier(),
            pq_verifier=StandardsPQVerifier(),
            intent_approvers=domb.registered_approvers(),
            recovery_approvers=(r1.public_descriptor(), r2.public_descriptor()),
            intent_min_quorum=2,
            recovery_min_quorum=2,
            policy=pol,
            authority_secret=auth_sec,
            integrity_key=int_key,
            witness=qw,
            require_witness=True,
            min_intent_quorum_floor=2,
            min_recovery_quorum_floor=2,
        )

        # 1. Nominal multi-domain execution (op = 0, healthy 3/3 witnesses)
        s0 = _alpha(gov.status())
        ins1 = (TxInputSpec("aa" * 32, 0, 5_000_000, ScriptType.P2WPKH_UNEXPOSED, sig_c.pubkey_hex, addr_in),)
        outs1 = (
            TxOutputSpec(addr_dst, 100_000, is_change=False),
            TxOutputSpec(addr_chg, 4_898_000, is_change=True),
        )
        raw1 = _encode_p2wpkh_raw(ins1, outs1)
        draft1 = WalletCandidateTx(
            "p6t-req-1", NetworkMode.REGTEST, WalletActionKind.SPEND, ins1, outs1,
            2_000, 200, 1, NOW - 100, 2, sig_c.pubkey_hex, "00", "", "", ""
        )
        ir1 = IntentRecord(
            "p6t-req-1", addr_dst, 100_000, 2_000, (addr_chg,), 2, 2, True, NOW,
            compute_inputs_commitment_hex(ins1), compute_outputs_commitment_hex(outs1)
        )
        ok1, auth1, _ = domb.evaluate_intent(
            tx=draft1, intent_id="int-1", wallet_id="p6t-wallet", issued_at_ms=NOW - 50,
            expires_at_ms=NOW + 60_000, intent=ir1, policy_epoch=1, raw_tx_hex=raw1
        )
        assert ok1 and auth1 is not None
        msg1 = compute_governed_signing_message(draft1, auth1, policy_epoch=1, require_hybrid_binding=False)
        signed1 = replace(draft1, classical_signature_hex=sig_c.sign_digest(msg1).hex())
        assert CrossRuntimeVerifier().verify_unanimous(
            tx=signed1, auth_intent=auth1, signing_message=msg1, raw_tx_hex=raw1, policy=pol
        ).agreed
        assert gov.evaluate(signed1, auth1, current_time_ms=NOW).execution_authorized
        s1 = _alpha(gov.status())
        rows.append(
            _check_phase6_step(
                z3_bin=z3_bin,
                model_prefix=model_prefix,
                step_name="phase6_nominal_multidomain_exec",
                before=s0,
                after=s1,
                expected_predicate="Executed",
                assignments="""
                  (assert (= op 0)) (assert (not Comp_A)) (assert (not Comp_B)) (assert (not Comp_R))
                  (assert (= Comp_W_cnt 0)) (assert (= healthy_W_cnt 3))
                  (assert user_consents_tx) (assert C_sig_valid) (assert A_policy_ok)
                  (assert I_sig_valid) (assert B_rawtx_ok) (assert primary_commit_ok)
                  (assert (= req_tx_nonce 1)) (assert (= amount 100000))
                """,
            )
        )

        # 2. 1-of-3 witness daemon terminated; 2-of-3 still executes nominal tx #2
        stop_witness3_fn()
        ins2 = (TxInputSpec("bb" * 32, 0, 4_000_000, ScriptType.P2WPKH_UNEXPOSED, sig_c2.pubkey_hex, addr_in2),)
        outs2 = (
            TxOutputSpec(addr_dst2, 50_000, is_change=False),
            TxOutputSpec(addr_chg2, 3_948_000, is_change=True),
        )
        raw2 = _encode_p2wpkh_raw(ins2, outs2)
        draft2 = WalletCandidateTx(
            "p6t-req-2", NetworkMode.REGTEST, WalletActionKind.SPEND, ins2, outs2,
            2_000, 200, 2, NOW + 100, 2, sig_c2.pubkey_hex, "00", "", "", ""
        )
        ir2 = IntentRecord(
            "p6t-req-2", addr_dst2, 50_000, 2_000, (addr_chg2,), 2, 2, True, NOW + 200,
            compute_inputs_commitment_hex(ins2), compute_outputs_commitment_hex(outs2)
        )
        ok2, auth2, _ = domb.evaluate_intent(
            tx=draft2, intent_id="int-2", wallet_id="p6t-wallet", issued_at_ms=NOW + 150,
            expires_at_ms=NOW + 60_000, intent=ir2, policy_epoch=1, raw_tx_hex=raw2
        )
        assert ok2 and auth2 is not None
        msg2 = compute_governed_signing_message(draft2, auth2, policy_epoch=1, require_hybrid_binding=False)
        signed2 = replace(draft2, classical_signature_hex=sig_c2.sign_digest(msg2).hex())
        dec2 = gov.evaluate(signed2, auth2, current_time_ms=NOW + 200)
        assert dec2.execution_authorized, dec2.reason
        s2 = _alpha(gov.status())
        rows.append(
            _check_phase6_step(
                z3_bin=z3_bin,
                model_prefix=model_prefix,
                step_name="phase6_exec_with_single_witness_outage",
                before=s1,
                after=s2,
                expected_predicate="Executed",
                assignments="""
                  (assert (= op 0)) (assert (not Comp_A)) (assert (not Comp_B)) (assert (not Comp_R))
                  (assert (= Comp_W_cnt 1)) (assert (= healthy_W_cnt 2))
                  (assert user_consents_tx) (assert C_sig_valid) (assert A_policy_ok)
                  (assert I_sig_valid) (assert B_rawtx_ok) (assert primary_commit_ok)
                  (assert (= req_tx_nonce 2)) (assert (= amount 50000))
                """,
            )
        )

        # 3. Unilateral compromised R rotation attempt without Domain B co-auth -> denied
        rogue_app = AsymmetricIntentApprover.generate("rogue-i", algorithm=IntentApprovalAlgorithm.SECP256K1_ECDSA)
        rot_bad_req = PolicyTransitionRequest(
            transition_id="p6t-tr-rogue",
            wallet_id="p6t-wallet",
            expected_state_seq=gov.status().state_seq,
            expected_policy_epoch=1,
            target_policy_epoch=2,
            add_intent_approvers=(rogue_app.public_descriptor(),),
            issued_at_ms=NOW + 250,
            expires_at_ms=NOW + 60_000,
        )
        r_only_auth = assemble_policy_transition(request=rot_bad_req, recovery_approvers=(r1, r2))
        assert not gov.transition_policy(r_only_auth, current_time_ms=NOW + 260).transitioned
        s3 = _alpha(gov.status())
        rows.append(
            _check_phase6_step(
                z3_bin=z3_bin,
                model_prefix=model_prefix,
                step_name="phase6_unilateral_r_rotation_denied",
                before=s2,
                after=s3,
                expected_predicate="(not PolicyRotated)",
                assignments="""
                  (assert (= op 4)) (assert (not Comp_A)) (assert (not Comp_B)) (assert Comp_R)
                  (assert (= Comp_W_cnt 1)) (assert (= healthy_W_cnt 2))
                  (assert (not user_consents_rotate)) (assert R_sig_valid) (assert (not B_coauth_policy))
                """,
            )
        )

        # 4. Primary state corruption -> T=1 containment latched on reopen
        (state_dir / "wallet_state.json").write_bytes(b"corrupt-primary-state")
        reopened = open_phase5c_governor(
            state_dir,
            wallet_id="p6t-wallet",
            classical_verifier=Secp256k1EcdsaVerifier(),
            pq_verifier=StandardsPQVerifier(),
            fallback_intent_approvers=domb.registered_approvers(),
            fallback_recovery_approvers=(r1.public_descriptor(), r2.public_descriptor()),
            fallback_intent_min_quorum=2,
            fallback_recovery_min_quorum=2,
            fallback_policy=pol,
            authority_secret=auth_sec,
            integrity_key=int_key,
            witness=qw,
            require_witness=True,
            min_intent_quorum_floor=2,
            min_recovery_quorum_floor=2,
        )
        s4 = _alpha(reopened.status())
        assert s4["K"] and s4["T"]
        rows.append(
            _check_phase6_step(
                z3_bin=z3_bin,
                model_prefix=model_prefix,
                step_name="phase6_corrupt_primary_latches_T1",
                before=s3,
                after=s4,
                expected_predicate="(and (not Executed) (not Remediated))",
                assignments="""
                  (assert (= op 2)) (assert Comp_A) (assert (not Comp_B)) (assert (not Comp_R))
                  (assert (= Comp_W_cnt 1)) (assert (= healthy_W_cnt 2))
                """,
            )
        )

        # 5. Phase 1 remediation with joint (R + B) co-auth clears T=1->0 preserving K=1 & watermarks
        rem_req = assemble_quorum_recovery(
            recovery_id="p6t-rem-1",
            wallet_id="p6t-wallet",
            recovery_nonce=1,
            containment_reason=reopened.status().containment_reason,
            expected_state_seq=s4["S"],
            expected_containment_epoch=s4["K_epoch"],
            expected_policy_epoch=s4["P_epoch"],
            approvers=(r1, r2),
            issued_at_ms=NOW + 300,
            expires_at_ms=NOW + 60_000,
            acknowledge_integrity_fault=True,
        )
        # Verify R-alone remediation is denied first
        assert reopened.remediate_integrity_with_quorum(rem_req, current_time_ms=NOW + 350).integrity_compromised
        ok_co, co_sigs, fl_n, fl_s, _ = domb.request_remediation_coauth(rem_req)
        assert ok_co and fl_n == 2 and fl_s == 150_000
        rem_dec = reopened.remediate_integrity_with_quorum(
            rem_req,
            current_time_ms=NOW + 400,
            co_auth_signatures=co_sigs,
            min_last_tx_nonce_floor=fl_n,
            min_rolling_spent_sats_floor=fl_s,
        )
        assert not rem_dec.integrity_compromised and rem_dec.containment_active
        s5 = _alpha(reopened.status())
        assert s5["txn_nonce"] == 2 and s5["spent"] == 150_000
        rows.append(
            _check_phase6_step(
                z3_bin=z3_bin,
                model_prefix=model_prefix,
                step_name="phase6_joint_rb_remediation_preserves_watermarks",
                before=s4,
                after=s5,
                expected_predicate="Remediated",
                assignments="""
                  (assert (= op 5)) (assert Comp_A) (assert (not Comp_B)) (assert (not Comp_R))
                  (assert (= Comp_W_cnt 1)) (assert (= healthy_W_cnt 2))
                  (assert user_consents_remediate) (assert R_sig_valid) (assert B_coauth_remed)
                  (assert ack_T) (assert (= req_rec_nonce 1))
                  (assert (= req_tx_nonce_floor 2)) (assert (= req_spent_floor 150000))
                """,
            )
        )

        # 6. Phase 2 recovery + valid joint (R + B) policy rotation
        rec_p2 = assemble_quorum_recovery(
            recovery_id="p6t-rec-2",
            wallet_id="p6t-wallet",
            recovery_nonce=2,
            containment_reason=reopened.status().containment_reason,
            expected_state_seq=s5["S"],
            expected_containment_epoch=s5["K_epoch"],
            expected_policy_epoch=s5["P_epoch"],
            approvers=(r1, r2),
            issued_at_ms=NOW + 450,
            expires_at_ms=NOW + 60_000,
            acknowledge_integrity_fault=False,
        )
        assert reopened.recover_with_quorum(rec_p2, current_time_ms=NOW + 500).recovered
        s6 = _alpha(reopened.status())
        rows.append(
            _check_phase6_step(
                z3_bin=z3_bin,
                model_prefix=model_prefix,
                step_name="phase6_phase2_recovery_clears_K",
                before=s5,
                after=s6,
                expected_predicate="(and (not Executed) (not Remediated))",
                assignments="""
                  (assert (= op 3)) (assert (not Comp_A)) (assert (not Comp_B)) (assert (not Comp_R))
                  (assert (= Comp_W_cnt 1)) (assert (= healthy_W_cnt 2))
                """,
            )
        )

        extra_app = AsymmetricIntentApprover.generate("p6-extra", algorithm=IntentApprovalAlgorithm.SECP256K1_ECDSA)
        rot_req = PolicyTransitionRequest(
            transition_id="p6t-tr-valid",
            wallet_id="p6t-wallet",
            expected_state_seq=s6["S"],
            expected_policy_epoch=s6["P_epoch"],
            target_policy_epoch=s6["P_epoch"] + 1,
            add_intent_approvers=(extra_app.public_descriptor(),),
            issued_at_ms=NOW + 550,
            expires_at_ms=NOW + 60_000,
        )
        ok_rot, rot_sigs, _ = domb.request_policy_coauth(rot_req, commit_epoch=True)
        assert ok_rot
        r_auth = assemble_policy_transition(request=rot_req, recovery_approvers=(r1, r2))
        rot_dec = reopened.transition_policy(replace(r_auth, intent_co_signatures=rot_sigs), current_time_ms=NOW + 600)
        assert rot_dec.transitioned
        s7 = _alpha(reopened.status())
        rows.append(
            _check_phase6_step(
                z3_bin=z3_bin,
                model_prefix=model_prefix,
                step_name="phase6_joint_rb_policy_rotation",
                before=s6,
                after=s7,
                expected_predicate="PolicyRotated",
                assignments="""
                  (assert (= op 4)) (assert (not Comp_A)) (assert (not Comp_B)) (assert (not Comp_R))
                  (assert (= Comp_W_cnt 1)) (assert (= healthy_W_cnt 2))
                  (assert user_consents_rotate) (assert R_sig_valid) (assert B_coauth_policy)
                  (assert non_downgrade_ok) (assert primary_commit_ok)
                """,
            )
        )

    return {
        "protocol": "phase6-observed-trace-conformance/v1",
        "model_path": str(MODEL.relative_to(MODEL.parents[1])),
        "steps_verified": len(rows),
        "all_matched": all(r["matched"] for r in rows),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 6 multi-domain trace conformance.")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    report = run_trace()
    rendered = json.dumps(report, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["all_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
