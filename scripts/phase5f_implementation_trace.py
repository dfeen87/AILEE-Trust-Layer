"""Check concrete offline CFR-hardened & two-phase T=1 traces against Phase 5F SMT."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    FileContinuityWitness,
    IntentApprovalAlgorithm,
    IntentRecord,
    NetworkMode,
    PQKeyPair,
    PQSignatureAlgorithm,
    PolicyTransitionRequest,
    QuorumContinuityWitness,
    ScriptType,
    Secp256k1EcdsaVerifier,
    StandardsPQVerifier,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    WalletDenialReason,
    assemble_policy_transition,
    assemble_quorum_intent,
    assemble_quorum_recovery,
    compute_governed_signing_message,
    compute_inputs_commitment_hex,
    compute_outputs_commitment_hex,
    create_cfr_hardened_policy,
    create_phase5c_governor,
    open_phase5c_governor,
)

MODEL = (
    Path(__file__).resolve().parents[1] / "verification" / "phase5f_cfr_hardened.smt2"
)
WALLET_ID = "phase5f-trace-wallet"
AMOUNT = 100_000
BASE_NOW = 1_800_000_000_000

STATE_MAP = {
    "K": "containment_active",
    "T": "integrity_compromised",
    "S": "state_seq",
    "P_epoch": "policy_epoch",
    "K_epoch": "containment_epoch",
    "txn_nonce": "last_tx_nonce",
    "rec_nonce": "last_recovery_nonce",
    "spent": "rolling_spent_sats",
}
NEXT_NAMES = {
    "K": "K_next",
    "T": "T_next",
    "S": "S_next",
    "P_epoch": "P_next",
    "K_epoch": "Ke_next",
    "txn_nonce": "Xn_next",
    "rec_nonce": "Rn_next",
    "spent": "spent_next",
}

DEFAULT_INPUT: Dict[str, Any] = {
    "C_c_broken": False,
    "C_pq_sig_ok": True,
    "pk_pq_enrolled": True,
    "pk_c_enrolled": True,
    "hybrid_bound": True,
    "I_pq_sig_ok": True,
    "I_c_only": False,
    "R_pq_sig_ok": True,
    "R_c_only": False,
    "inputs_bound": True,
    "permission_ok": True,
    "explicit_time_ok": True,
    "req_eval_time": BASE_NOW,
    "issued_at": BASE_NOW - 100,
    "expires_at": BASE_NOW + 60_000,
    "req_tx_nonce": 0,
    "req_rec_nonce": 0,
    "amount": 0,
    "ack_integrity_fault": False,
    "primary_commit_ok": True,
    "witness_healthy_cnt": 3,
    "restart_trusted": True,
    "policy_rules_ok": True,
    "denial_requests_hold": False,
}


def _find_z3() -> str:
    for candidate in (shutil.which("z3"), "/opt/homebrew/bin/z3", "/usr/local/bin/z3"):
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError("z3 binary not found")


def _literal(value: Any) -> str:
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int and value >= 0:
        return str(value)
    raise TypeError(f"Unsupported trace literal {value!r}")


def _state(status: Any) -> Dict[str, Any]:
    return {name: getattr(status, attr) for name, attr in STATE_MAP.items()}


def _assert_equal(name: str, value: Any) -> str:
    return f"(assert (= {name} {_literal(value)}))"


def _solve(z3_bin: str, smt: str) -> List[str]:
    result = subprocess.run(
        [z3_bin, "-in", "-smt2"],
        input=smt,
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def run_trace() -> Dict[str, Any]:
    z3_bin = _find_z3()
    prefix = MODEL.read_text(encoding="utf-8").split("; Each", 1)[0]
    prefix = prefix.split("(echo \"initiation\")", 1)[0]
    rows: List[Dict[str, Any]] = []

    import hashlib

    try:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        _btc_priv = ec.generate_private_key(ec.SECP256K1())
        btc_pub = (
            _btc_priv.public_key()
            .public_bytes(
                serialization.Encoding.X962,
                serialization.PublicFormat.CompressedPoint,
            )
            .hex()
        )

        def _sign_btc(msg: bytes) -> str:
            return bytes(_btc_priv.sign(msg, ec.ECDSA(hashes.SHA256()))).hex()
    except ImportError:
        import ecdsa  # type: ignore[import-untyped]

        _btc_sk = ecdsa.SigningKey.generate(curve=ecdsa.SECP256k1)
        btc_pub = _btc_sk.verifying_key.to_string("compressed").hex()

        def _sign_btc(msg: bytes) -> str:
            return bytes(
                _btc_sk.sign_deterministic(
                    msg, hashfunc=hashlib.sha256, sigencode=ecdsa.util.sigencode_der
                )
            ).hex()

    pq_kp = PQKeyPair(PQSignatureAlgorithm.ML_DSA_65)
    pq_pub = pq_kp.public_key_bytes.hex()

    i1 = AsymmetricIntentApprover.generate("pq-i-1", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
    i2 = AsymmetricIntentApprover.generate("pq-i-2", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
    r1 = AsymmetricIntentApprover.generate("pq-r-1", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
    r2 = AsymmetricIntentApprover.generate("pq-r-2", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
    c1 = AsymmetricIntentApprover.generate("cl-i-1", algorithm=IntentApprovalAlgorithm.ED25519)

    pol = create_cfr_hardened_policy(
        enrolled_pq_pubkeys=(pq_pub,),
        enrolled_classical_pubkeys=(btc_pub,),
    )

    with tempfile.TemporaryDirectory(prefix="ailee-phase5f-trace-") as td:
        root = Path(td)
        witness = QuorumContinuityWitness(
            (
                FileContinuityWitness(root / "w1" / "cp.json", b"trace-w1-key-32-bytes-0000000001"),
                FileContinuityWitness(root / "w2" / "cp.json", b"trace-w2-key-32-bytes-0000000002"),
                FileContinuityWitness(root / "w3" / "cp.json", b"trace-w3-key-32-bytes-0000000003"),
            ),
            min_quorum=2,
        )
        state_dir = root / "state"
        auth_sec = b"phase5f-trace-authority-secret32"
        int_key = b"phase5f-trace-integrity-key-32b!"

        gov = create_phase5c_governor(
            state_dir,
            wallet_id=WALLET_ID,
            classical_verifier=Secp256k1EcdsaVerifier(),
            pq_verifier=StandardsPQVerifier(),
            intent_approvers=(i1.public_descriptor(), i2.public_descriptor()),
            recovery_approvers=(r1.public_descriptor(), r2.public_descriptor()),
            intent_min_quorum=2,
            recovery_min_quorum=2,
            policy=pol,
            authority_secret=auth_sec,
            integrity_key=int_key,
            witness=witness,
            require_witness=True,
            min_intent_quorum_floor=2,
            min_recovery_quorum_floor=2,
        )

        mono_time = 1000
        init_state = _state(gov.status())
        init_query = (
            prefix
            + "\n"
            + "\n".join(_assert_equal(k, v) for k, v in init_state.items())
            + f"\n(assert (= mono_time {mono_time}))\n(assert Init)\n(check-sat)\n"
        )
        if _solve(z3_bin, init_query) != ["sat"]:
            raise RuntimeError("Phase 5F initial governor state not in SMT Init")

        def check_step(
            name: str,
            before: Any,
            after: Any,
            op: int,
            *,
            execution: bool = False,
            recovery: bool = False,
            remediate: bool = False,
            policy_update: bool = False,
            mt_before: int,
            mt_after: int,
            **overrides: Any,
        ) -> None:
            inputs = {**DEFAULT_INPUT, "op": op, **overrides}
            before_st = _state(before)
            after_st = _state(after)
            fixed = {**before_st, "mono_time": mt_before, **inputs}
            query = (
                prefix
                + "\n(assert (Inv K T S P_epoch K_epoch txn_nonce rec_nonce mono_time spent))\n"
                + "\n".join(_assert_equal(k, v) for k, v in fixed.items())
                + "\n(check-sat)\n"
            )
            observed = {NEXT_NAMES[k]: v for k, v in after_st.items()}
            observed["Mt_next"] = mt_after
            observed["E"] = execution
            observed["R"] = recovery
            observed["Remediate"] = remediate
            observed["UpdatePolicy"] = policy_update
            equalities = " ".join(
                f"(= {k} {_literal(v)})" for k, v in observed.items()
            )
            query += f"(assert (not (and {equalities})))\n(check-sat)\n"
            result = _solve(z3_bin, query)
            matched = result == ["sat", "unsat"]
            rows.append(
                {
                    "name": name,
                    "op": op,
                    "matched": matched,
                    "solver": result,
                    "before": {**before_st, "mono_time": mt_before},
                    "after": {**after_st, "mono_time": mt_after},
                }
            )
            if not matched:
                raise RuntimeError(f"Phase 5F trace mismatch at {name}: {result}")

        def make_tx(req_id: str, nonce: int, auth: Any, now_ms: int, tag: str) -> WalletCandidateTx:
            ins = (
                TxInputSpec(
                    "aa" * 32,
                    nonce,
                    5_000_000,
                    ScriptType.P2WPKH_UNEXPOSED,
                    btc_pub,
                    f"bcrt1qin{tag}".ljust(38, "0"),
                ),
            )
            outs = (
                TxOutputSpec(f"bcrt1qdst{tag}".ljust(38, "0"), AMOUNT, is_change=False),
                TxOutputSpec(f"bcrt1qchg{tag}".ljust(38, "0"), 5_000_000 - AMOUNT - 2_000, is_change=True),
            )
            draft = WalletCandidateTx(
                req_id,
                NetworkMode.REGTEST,
                WalletActionKind.SPEND,
                ins,
                outs,
                2_000,
                200,
                nonce,
                now_ms - 500,
                2,
                btc_pub,
                "00",
                PQSignatureAlgorithm.ML_DSA_65.value,
                pq_pub,
                "00",
            )
            msg = compute_governed_signing_message(
                draft, auth, policy_epoch=gov.status().policy_epoch, require_hybrid_binding=True
            )
            c_sig = _sign_btc(msg)
            return replace(draft, classical_signature_hex=c_sig, pq_signature_hex=pq_kp.sign(msg).hex())

        def make_intent(req_id: str, now_ms: int, tag: str, nonce: int) -> IntentRecord:
            ins = (
                TxInputSpec(
                    "aa" * 32,
                    nonce,
                    5_000_000,
                    ScriptType.P2WPKH_UNEXPOSED,
                    btc_pub,
                    f"bcrt1qin{tag}".ljust(38, "0"),
                ),
            )
            return IntentRecord(
                req_id,
                f"bcrt1qdst{tag}".ljust(38, "0"),
                AMOUNT,
                2_000,
                (f"bcrt1qchg{tag}".ljust(38, "0"),),
                2,
                2,
                True,
                now_ms,
                expected_inputs_digest=compute_inputs_commitment_hex(ins),
            )

        # Step 1: Hardened CFR execution with 1-of-3 witness down (witness_healthy_cnt=2)
        witness.witnesses[2].witness_path.write_bytes(b"corrupt-w3")
        before = gov.status()
        irec1 = make_intent("req-5f-1", BASE_NOW, "t1", 1)
        auth1 = assemble_quorum_intent(
            intent_id="int-5f-1",
            wallet_id=WALLET_ID,
            intent=irec1,
            approvers=(i1, i2),
            issued_at_ms=BASE_NOW - 1000,
            expires_at_ms=BASE_NOW + 60_000,
            policy_epoch=1,
        )
        tx1 = make_tx("req-5f-1", 1, auth1, BASE_NOW, "t1")
        dec1 = gov.evaluate(tx1, auth1, current_time_ms=BASE_NOW)
        assert dec1.execution_authorized
        check_step(
            "cfr_hardened_exec_with_one_witness_fault",
            before,
            gov.status(),
            0,
            execution=True,
            mt_before=mono_time,
            mt_after=BASE_NOW,
            req_tx_nonce=1,
            amount=AMOUNT,
            witness_healthy_cnt=2,
            req_eval_time=BASE_NOW,
            issued_at=BASE_NOW - 1000,
            expires_at=BASE_NOW + 60_000,
        )
        mono_time = BASE_NOW

        # Step 2: Explicit clock rollback attempt fails closed WITHOUT spend
        before = gov.status()
        t_back = BASE_NOW - 10_000
        irec2 = make_intent("req-5f-2", t_back, "t2", 2)
        auth2 = assemble_quorum_intent(
            intent_id="int-5f-2",
            wallet_id=WALLET_ID,
            intent=irec2,
            approvers=(i1, i2),
            issued_at_ms=t_back - 100,
            expires_at_ms=BASE_NOW + 60_000,
            policy_epoch=1,
        )
        tx2 = make_tx("req-5f-2", 2, auth2, BASE_NOW, "t2")
        dec2 = gov.evaluate(tx2, auth2, current_time_ms=t_back)
        assert not dec2.execution_authorized
        check_step(
            "f6_backdated_clock_denial_holds",
            before,
            gov.status(),
            0,
            execution=False,
            mt_before=mono_time,
            mt_after=mono_time,
            req_tx_nonce=2,
            amount=AMOUNT,
            witness_healthy_cnt=2,
            req_eval_time=t_back,
            issued_at=t_back - 100,
            expires_at=BASE_NOW + 60_000,
            denial_requests_hold=False,
        )

        # Step 3: Classical Ed25519-only intent triggers critical containment under F1 (K=1)
        before = gov.status()
        irec3 = make_intent("req-5f-3", BASE_NOW + 1000, "t3", 2)
        auth3_cl = assemble_quorum_intent(
            intent_id="int-5f-3",
            wallet_id=WALLET_ID,
            intent=irec3,
            approvers=(c1, i2),
            issued_at_ms=BASE_NOW,
            expires_at_ms=BASE_NOW + 60_000,
            policy_epoch=1,
        )
        tx3 = make_tx("req-5f-3", 2, auth3_cl, BASE_NOW + 1000, "t3")
        dec3 = gov.evaluate(tx3, auth3_cl, current_time_ms=BASE_NOW + 1000)
        assert not dec3.execution_authorized and gov.status().containment_active
        check_step(
            "f1_classical_approver_triggers_containment",
            before,
            gov.status(),
            0,
            execution=False,
            mt_before=mono_time,
            mt_after=mono_time,
            I_pq_sig_ok=False,
            I_c_only=True,
            req_tx_nonce=2,
            amount=AMOUNT,
            witness_healthy_cnt=2,
            req_eval_time=BASE_NOW + 1000,
            issued_at=BASE_NOW,
            expires_at=BASE_NOW + 60_000,
            denial_requests_hold=True,
        )

        # Step 4: Corrupt primary state -> restart opens T=1 (integrity_compromised=True, K=1)
        before = gov.status()
        (state_dir / "wallet_state.json").write_bytes(b"{corrupt!")
        reopened = open_phase5c_governor(
            state_dir,
            wallet_id=WALLET_ID,
            classical_verifier=Secp256k1EcdsaVerifier(),
            pq_verifier=StandardsPQVerifier(),
            fallback_intent_approvers=(i1.public_descriptor(), i2.public_descriptor()),
            fallback_recovery_approvers=(r1.public_descriptor(), r2.public_descriptor()),
            fallback_intent_min_quorum=2,
            fallback_recovery_min_quorum=2,
            fallback_policy=pol,
            authority_secret=auth_sec,
            integrity_key=int_key,
            witness=witness,
            require_witness=True,
            min_intent_quorum_floor=2,
            min_recovery_quorum_floor=2,
        )
        assert reopened.status().integrity_compromised and reopened.status().containment_active
        check_step(
            "f8_corrupt_primary_reopen_latches_T1",
            before,
            reopened.status(),
            2,
            mt_before=mono_time,
            mt_after=mono_time,
            restart_trusted=False,
            witness_healthy_cnt=2,
        )

        # Step 5: Phase 1 remediation heals T=1->0 while preserving K=1 AND tx_nonce=1, spent=100k!
        before = reopened.status()
        rem_auth = assemble_quorum_recovery(
            recovery_id="rem-5f-1",
            wallet_id=WALLET_ID,
            recovery_nonce=1,
            containment_reason=before.containment_reason,
            expected_state_seq=before.state_seq,
            expected_containment_epoch=before.containment_epoch,
            expected_policy_epoch=before.policy_epoch,
            approvers=(r1, r2),
            issued_at_ms=BASE_NOW,
            expires_at_ms=BASE_NOW + 60_000,
            acknowledge_integrity_fault=True,
        )
        rem_dec = reopened.remediate_integrity_with_quorum(
            rem_auth, current_time_ms=BASE_NOW + 2000
        )
        assert not rem_dec.integrity_compromised and rem_dec.containment_active
        assert reopened.status().last_tx_nonce == 1 and reopened.status().rolling_spent_sats == AMOUNT
        check_step(
            "f8_phase1_remediation_clears_T_preserves_K_and_watermarks",
            before,
            reopened.status(),
            5,
            remediate=True,
            mt_before=mono_time,
            mt_after=mono_time,
            ack_integrity_fault=True,
            req_rec_nonce=1,
            witness_healthy_cnt=2,
            req_eval_time=BASE_NOW + 2000,
            issued_at=BASE_NOW,
            expires_at=BASE_NOW + 60_000,
        )

        # Step 6: Phase 2 ordinary recovery clears K=1 -> 0 cleanly!
        before = reopened.status()
        rec_auth = assemble_quorum_recovery(
            recovery_id="rec-5f-2",
            wallet_id=WALLET_ID,
            recovery_nonce=2,
            containment_reason=before.containment_reason,
            expected_state_seq=before.state_seq,
            expected_containment_epoch=before.containment_epoch,
            expected_policy_epoch=before.policy_epoch,
            approvers=(r1, r2),
            issued_at_ms=BASE_NOW,
            expires_at_ms=BASE_NOW + 60_000,
            acknowledge_integrity_fault=False,
        )
        rec_dec = reopened.recover_with_quorum(
            rec_auth, current_time_ms=BASE_NOW + 3000
        )
        assert rec_dec.recovered and not rec_dec.containment_active
        check_step(
            "f8_phase2_recovery_clears_containment",
            before,
            reopened.status(),
            3,
            recovery=True,
            mt_before=mono_time,
            mt_after=mono_time,
            req_rec_nonce=2,
            witness_healthy_cnt=2,
            req_eval_time=BASE_NOW + 3000,
            issued_at=BASE_NOW,
            expires_at=BASE_NOW + 60_000,
        )

    return {
        "protocol": "phase5f-observed-trace-conformance/v1",
        "model_path": str(MODEL.relative_to(Path(__file__).resolve().parents[1])),
        "steps_verified": len(rows),
        "all_matched": all(r["matched"] for r in rows),
        "rows": rows,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 5F concrete implementation trace")
    parser.add_argument("--json-out")
    args = parser.parse_args(argv)
    report = run_trace()
    rendered = json.dumps(report, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["all_matched"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
