"""Concrete implementation & SMT regression tests for the Equation (10) formal correction."""

from __future__ import annotations

import contextlib
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import tempfile

import pytest

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    DomainBProcessHandle,
    IntentApprovalAlgorithm,
    PQKeyPair,
    PQSignatureAlgorithm,
    PolicyTransitionRequest,
    ProcessWitnessDaemon,
    QuorumContinuityWitness,
    QuorumPolicyTransitionAuthorization,
    Secp256k1EcdsaVerifier,
    StandardsPQVerifier,
    assemble_policy_transition,
    create_kappa2_hardened_policy,
    create_phase5c_governor,
)
from ailee.domains.wallet_governance.pqc_hybrid import _find_pqc_openssl
from scripts import phase6_formal_correction_verify as formal_correction
from scripts.phase6_formal_correction_verify import run_formal_correction_verification


NOW = 1_800_600_000_000


def _has_env() -> bool:
    return (
        _find_pqc_openssl() is not None
        and shutil.which("node") is not None
        and shutil.which("z3") is not None
    )


def test_formal_correction_source_only_provenance(monkeypatch):
    """A Git-less source archive must retain verification without inventing a revision."""
    def no_checkout(*args, **kwargs):
        raise subprocess.CalledProcessError(128, args[0])

    monkeypatch.setattr(formal_correction.subprocess, "run", no_checkout)
    monkeypatch.delenv("AILEE_SOURCE_COMMIT", raising=False)
    assert formal_correction._source_revision() == (None, "unavailable")
    monkeypatch.setenv("AILEE_SOURCE_COMMIT", "a" * 40)
    assert formal_correction._source_revision() == ("a" * 40, "declared_build_revision")
    monkeypatch.setenv("AILEE_SOURCE_COMMIT", "not-a-commit")
    assert formal_correction._source_revision() == (None, "unavailable")


def test_formal_correction_smt_matrix_and_non_vacuity():
    """Verify original (48 unsat, 2 sat) vs corrected (50 unsat, 0 sat), Eq(10), and non-vacuity."""
    report = run_formal_correction_verification()

    orig = report["original_spec"]
    assert orig["matrix_unsat_count"] == 48
    assert orig["matrix_sat_count"] == 2
    assert len(orig["counterexamples"]) == 2
    for cex in orig["counterexamples"]:
        assert cex["Comp_A"] is False
        assert cex["Comp_B"] is True
        assert cex["Comp_R"] is False
        assert cex["Comp_W_cnt"] in (0, 1)
        assert cex["outcome"] == "unauth_rotate"

    corr = report["corrected_spec"]
    assert corr["matrix_unsat_count"] == 50
    assert corr["matrix_sat_count"] == 0
    assert corr["named_checks"]["eq10_universal_single_domain_fault_safety"] == "unsat"
    assert corr["named_checks"]["eq10_extended_universal_safety_incl_remediation_watermarks"] == "unsat"
    assert corr["named_checks"]["v2_comp_b_alone_cannot_execute_or_rotate"] == "unsat"

    nv = corr["non_vacuity_and_liveness"]
    assert nv["all_10_fault_configs_satisfiable"] is True
    probes = nv["liveness_and_bound_probes"]
    assert probes["auth_nominal_exec"] == "sat"
    assert probes["auth_policy_rotation"] == "sat"
    assert probes["auth_remediation"] == "sat"
    assert probes["witness_1_outage_liveness"] == "sat"
    assert probes["witness_1_compromised_auth_exec"] == "sat"
    assert probes["dual_comp_ab_unauth_exec"] == "sat"
    assert probes["dual_comp_rb_unauth_rotate"] == "sat"
    assert probes["dual_comp_rb_unauth_remediate"] == "sat"
    assert probes["dual_comp_ar_still_blocked_rotate"] == "unsat"


def _setup_governor(stack, tmp_path: Path, wallet_id: str, prefix: str):
    sock_tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix=prefix))
    wd1 = stack.enter_context(
        ProcessWitnessDaemon.start(
            socket_path=Path(sock_tmp) / "w1.sock",
            witness_path=tmp_path / "w1" / "cp.json",
            integrity_key=b"eq10-w1-key-32-bytes-00000000001",
        )
    )
    wd2 = stack.enter_context(
        ProcessWitnessDaemon.start(
            socket_path=Path(sock_tmp) / "w2.sock",
            witness_path=tmp_path / "w2" / "cp.json",
            integrity_key=b"eq10-w2-key-32-bytes-00000000002",
        )
    )
    wd3 = stack.enter_context(
        ProcessWitnessDaemon.start(
            socket_path=Path(sock_tmp) / "w3.sock",
            witness_path=tmp_path / "w3" / "cp.json",
            integrity_key=b"eq10-w3-key-32-bytes-00000000003",
        )
    )
    domb = stack.enter_context(
        DomainBProcessHandle.start(
            socket_path=Path(sock_tmp) / "domb.sock",
            state_dir=tmp_path / "domb_state",
            wallet_id=wallet_id,
        )
    )
    btc_pq = PQKeyPair(PQSignatureAlgorithm.ML_DSA_65)
    ec_pub_placeholder = "02" + "11" * 32
    r1 = AsymmetricIntentApprover.generate("rec-1", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
    r2 = AsymmetricIntentApprover.generate("rec-2", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
    pol = create_kappa2_hardened_policy(
        enrolled_pq_pubkeys=(btc_pq.public_key_bytes.hex(),),
        enrolled_classical_pubkeys=(ec_pub_placeholder,),
    )
    qw = QuorumContinuityWitness((wd1.client(), wd2.client(), wd3.client()), min_quorum=2)
    gov = create_phase5c_governor(
        tmp_path / "dom_a_state",
        wallet_id=wallet_id,
        classical_verifier=Secp256k1EcdsaVerifier(),
        pq_verifier=StandardsPQVerifier(),
        intent_approvers=domb.registered_approvers(),
        recovery_approvers=(r1.public_descriptor(), r2.public_descriptor()),
        intent_min_quorum=2,
        recovery_min_quorum=2,
        policy=pol,
        authority_secret=b"eq10-auth-secret-32-bytes-000001",
        integrity_key=b"eq10-int-key-32-bytes-0000000001",
        witness=qw,
        require_witness=True,
        min_intent_quorum_floor=2,
        min_recovery_quorum_floor=2,
    )
    return gov, domb, wd3, r1, r2, pol


@pytest.mark.skipif(not _has_env(), reason="Requires OpenSSL >= 3.5 CLI, Node.js, and Z3")
def test_concrete_comp_b_cannot_rotate_policy_without_recovery_with_0_or_1_witness_fault(tmp_path: Path):
    """Concrete implementation counterpart to the two Eq(10) symbolic counterexamples:
    Comp_B=True (Domain B produces real co-signatures), Comp_R=False (Recovery refuses),
    tested under Comp_W_cnt=0 and Comp_W_cnt=1.
    """
    wallet_id = "eq10-compb-attack"
    with contextlib.ExitStack() as stack:
        gov, domb, wd3, _r1, _r2, pol = _setup_governor(stack, tmp_path, wallet_id, "eq10a-")

        # Comp_W_cnt = 0: Domain B co-signs unauthorized rotation, Recovery refuses
        req_w0 = PolicyTransitionRequest(
            transition_id="tr-compb-w0",
            wallet_id=wallet_id,
            expected_state_seq=gov.status().state_seq,
            expected_policy_epoch=1,
            target_policy_epoch=2,
            new_policy=replace(pol, max_spend_sats=pol.max_spend_sats + 1000),
            issued_at_ms=NOW,
            expires_at_ms=NOW + 60_000,
        )
        ok_co0, co_sigs_0, _ = domb.request_policy_coauth(req_w0, commit_epoch=False)
        assert ok_co0 and len(co_sigs_0) == 2

        # 1) Missing Recovery signatures -> denied
        dec_missing = gov.transition_policy(
            QuorumPolicyTransitionAuthorization(
                request=req_w0, signatures=(), intent_co_signatures=co_sigs_0
            ),
            current_time_ms=NOW + 5,
        )
        assert not dec_missing.transitioned
        assert dec_missing.policy_epoch == 1

        # 2) Forged Recovery signatures alongside valid Domain B co-auth -> denied
        rogue_r1 = AsymmetricIntentApprover.generate("rec-1", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
        rogue_r2 = AsymmetricIntentApprover.generate("rec-2", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
        forged_r = assemble_policy_transition(request=req_w0, recovery_approvers=(rogue_r1, rogue_r2))
        dec_forged = gov.transition_policy(
            QuorumPolicyTransitionAuthorization(
                request=req_w0, signatures=forged_r.signatures, intent_co_signatures=co_sigs_0
            ),
            current_time_ms=NOW + 7,
        )
        assert not dec_forged.transitioned
        assert dec_forged.policy_epoch == 1

        # 3) Comp_W_cnt = 1 (terminate witness 3) -> still denied without Recovery!
        wd3.__exit__(None, None, None)
        dec_w1 = gov.transition_policy(
            QuorumPolicyTransitionAuthorization(
                request=req_w0, signatures=(), intent_co_signatures=co_sigs_0
            ),
            current_time_ms=NOW + 12,
        )
        assert not dec_w1.transitioned
        assert dec_w1.policy_epoch == 1


@pytest.mark.skipif(not _has_env(), reason="Requires OpenSSL >= 3.5 CLI, Node.js, and Z3")
def test_concrete_legitimate_cross_domain_rotation_with_0_and_1_witness_outage(tmp_path: Path):
    """Legitimate cross-domain (R + B) policy rotation succeeds at W=0 and W=1 witness outage."""
    wallet_id = "eq10-legit-rotate"
    with contextlib.ExitStack() as stack:
        gov, domb, wd3, r1, r2, pol = _setup_governor(stack, tmp_path, wallet_id, "eq10b-")

        # Epoch 1 -> 2 with Comp_W_cnt = 0 (add_intent_approvers, new_policy=None as in v10.6.1 test;
        # note: whole-number floats like 150.0 serialize differently in Python vs JS JSON)
        extra_app_1 = AsymmetricIntentApprover.generate("extra-1", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
        req_1 = PolicyTransitionRequest(
            transition_id="tr-legit-w0",
            wallet_id=wallet_id,
            expected_state_seq=gov.status().state_seq,
            expected_policy_epoch=1,
            target_policy_epoch=2,
            add_intent_approvers=(extra_app_1.public_descriptor(),),
            issued_at_ms=NOW,
            expires_at_ms=NOW + 60_000,
        )
        ok_co1, co_sigs_1, _ = domb.request_policy_coauth(req_1, commit_epoch=True)
        assert ok_co1
        r_sigs_1 = assemble_policy_transition(request=req_1, recovery_approvers=(r1, r2)).signatures
        auth_1 = QuorumPolicyTransitionAuthorization(
            request=req_1, signatures=r_sigs_1, intent_co_signatures=co_sigs_1
        )
        dec_1 = gov.transition_policy(auth_1, current_time_ms=NOW + 5)
        assert dec_1.transitioned
        assert dec_1.policy_epoch == 2

        # Epoch 2 -> 3 with Comp_W_cnt = 1 (1 of 3 witnesses terminated)
        wd3.__exit__(None, None, None)
        extra_app_2 = AsymmetricIntentApprover.generate("extra-2", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
        req_2 = PolicyTransitionRequest(
            transition_id="tr-legit-w1",
            wallet_id=wallet_id,
            expected_state_seq=gov.status().state_seq,
            expected_policy_epoch=2,
            target_policy_epoch=3,
            add_intent_approvers=(extra_app_2.public_descriptor(),),
            issued_at_ms=NOW + 10,
            expires_at_ms=NOW + 60_000,
        )
        ok_co2, co_sigs_2, _ = domb.request_policy_coauth(req_2, commit_epoch=True)
        assert ok_co2
        r_sigs_2 = assemble_policy_transition(request=req_2, recovery_approvers=(r1, r2)).signatures
        auth_2 = QuorumPolicyTransitionAuthorization(
            request=req_2, signatures=r_sigs_2, intent_co_signatures=co_sigs_2
        )
        dec_2 = gov.transition_policy(auth_2, current_time_ms=NOW + 15)
        assert dec_2.transitioned
        assert dec_2.policy_epoch == 3
