# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Defensive verification suite for v10.5.0 CFR wallet governance controls (F1-F8)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Tuple

import pytest

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    ContinuityCheckpoint,
    FileContinuityWitness,
    IntentApprovalAlgorithm,
    IntentRecord,
    NetworkMode,
    PQKeyPair,
    PQSignatureAlgorithm,
    Phase5DenialReason,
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
    WalletStateIntegrityError,
    assemble_policy_transition,
    assemble_quorum_intent,
    assemble_quorum_recovery,
    compute_governed_signing_message,
    compute_inputs_commitment_hex,
    create_cfr_hardened_policy,
    create_phase5c_governor,
    open_phase5c_governor,
)

cryptography = pytest.importorskip("cryptography")
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402


def _has_mldsa() -> bool:
    try:
        from cryptography.hazmat.primitives.asymmetric import mldsa  # noqa: F401

        return True
    except ImportError:
        return False


def _addr(tag: str) -> str:
    return f"bcrt1q{tag:<34}".replace(" ", "0")


def _gen_secp256k1() -> Tuple[Any, str]:
    priv = ec.generate_private_key(ec.SECP256K1())
    pub_hex = (
        priv.public_key()
        .public_bytes(serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint)
        .hex()
    )
    return priv, pub_hex


def _build_signed_tx(
    *,
    request_id: str,
    inputs: Tuple[TxInputSpec, ...],
    outputs: Tuple[TxOutputSpec, ...],
    fee_sats: int,
    nonce: int,
    created_at_ms: int,
    btc_priv: Any,
    btc_pub_hex: str,
    pq_pair: PQKeyPair,
    auth_intent: object | None,
    policy_epoch: int = 1,
    require_hybrid_binding: bool = True,
) -> WalletCandidateTx:
    draft = WalletCandidateTx(
        request_id=request_id,
        network=NetworkMode.REGTEST,
        action_kind=WalletActionKind.SPEND,
        inputs=inputs,
        outputs=outputs,
        fee_sats=fee_sats,
        tx_vbytes=220,
        nonce=nonce,
        created_at_ms=created_at_ms,
        policy_version_claimed=2,
        classical_pubkey_hex=btc_pub_hex,
        classical_signature_hex="00",
        pq_algorithm=pq_pair.algorithm.value,
        pq_pubkey_hex=pq_pair.public_key_bytes.hex(),
        pq_signature_hex="00",
    )
    msg = (
        compute_governed_signing_message(
            draft,
            auth_intent,
            policy_epoch=policy_epoch,
            require_hybrid_binding=require_hybrid_binding,
        )
        if require_hybrid_binding and auth_intent is not None
        else draft.canonical_message_bytes()
    )
    return replace(
        draft,
        classical_signature_hex=btc_priv.sign(msg, ec.ECDSA(hashes.SHA256())).hex(),
        pq_signature_hex=pq_pair.sign(msg).hex(),
    )


def _setup_hardened_governor(
    tmp_path: Path,
    *,
    use_quorum_witness: bool = True,
):
    btc_priv, btc_pub = _gen_secp256k1()
    honest_pq = PQKeyPair(PQSignatureAlgorithm.ML_DSA_65)
    pq_pub = honest_pq.public_key_bytes.hex()

    i1 = AsymmetricIntentApprover.generate("pq-i-1", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
    i2 = AsymmetricIntentApprover.generate("pq-i-2", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
    r1 = AsymmetricIntentApprover.generate("pq-r-1", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
    r2 = AsymmetricIntentApprover.generate("pq-r-2", algorithm=IntentApprovalAlgorithm.ML_DSA_65)

    policy = create_cfr_hardened_policy(
        enrolled_pq_pubkeys=(pq_pub,),
        enrolled_classical_pubkeys=(btc_pub,),
    )
    if use_quorum_witness:
        witness = QuorumContinuityWitness(
            (
                FileContinuityWitness(tmp_path / "w1" / "cp.json", b"witness-key-1-32-bytes-padding01"),
                FileContinuityWitness(tmp_path / "w2" / "cp.json", b"witness-key-2-32-bytes-padding02"),
                FileContinuityWitness(tmp_path / "w3" / "cp.json", b"witness-key-3-32-bytes-padding03"),
            ),
            min_quorum=2,
        )
    else:
        witness = FileContinuityWitness(tmp_path / "w_single" / "cp.json", b"witness-key-single-32-bytes-0001")

    gov = create_phase5c_governor(
        tmp_path / "state",
        wallet_id="cfr-v105-wallet",
        classical_verifier=Secp256k1EcdsaVerifier(),
        intent_approvers=(i1.public_descriptor(), i2.public_descriptor()),
        recovery_approvers=(r1.public_descriptor(), r2.public_descriptor()),
        intent_min_quorum=2,
        recovery_min_quorum=2,
        policy=policy,
        pq_verifier=StandardsPQVerifier(),
        authority_secret=b"cfr-v105-authority-secret-32byte",
        integrity_key=b"cfr-v105-integrity-key-32bytes!!",
        witness=witness,
        require_witness=True,
        min_intent_quorum_floor=2,
        min_recovery_quorum_floor=2,
        known_bitcoin_pubkeys=(btc_pub,),
    )
    return {
        "gov": gov,
        "witness": witness,
        "btc_priv": btc_priv,
        "btc_pub": btc_pub,
        "honest_pq": honest_pq,
        "i1": i1,
        "i2": i2,
        "r1": r1,
        "r2": r2,
    }


def _nominal_inputs_and_outputs(
    *,
    btc_pub: str,
    tag: str = "1",
    input_sats: int = 500_000,
    spend_sats: int = 100_000,
    fee_sats: int = 2_000,
):
    in_spec = (
        TxInputSpec(
            txid=f"{tag:0>64}" if len(tag) <= 64 and set(tag) <= set("0123456789abcdef") else "aa" * 32,
            vout=0,
            amount_sats=input_sats,
            script_type=ScriptType.P2WPKH_UNEXPOSED,
            pubkey_hex=btc_pub,
            address=_addr(f"in{tag}"),
        ),
    )
    chg_addr = _addr(f"chg{tag}")
    out_spec = (
        TxOutputSpec(_addr("recip"), spend_sats, is_change=False),
        TxOutputSpec(chg_addr, input_sats - spend_sats - fee_sats, is_change=True),
    )
    return in_spec, out_spec, chg_addr


@pytest.mark.skipif(not _has_mldsa(), reason="ML-DSA requires cryptography with FIPS 204 support")
def test_cfr_hardened_execution_succeeds(tmp_path: Path):
    """Nominal v10.5.0 CFR execution with PQ quorums, pinned keys, hybrid binding, and bound inputs."""
    ctx = _setup_hardened_governor(tmp_path)
    gov = ctx["gov"]
    now = 1_800_000_000_000
    inputs, outputs, chg_addr = _nominal_inputs_and_outputs(btc_pub=ctx["btc_pub"], tag="a1")
    rec = IntentRecord(
        request_id="req-v105-nominal",
        expected_recipient_address=_addr("recip"),
        expected_spend_sats=100_000,
        max_fee_sats=2_000,
        owned_change_addresses=(chg_addr,),
        required_quorum_approvals=2,
        obtained_quorum_approvals=2,
        environment_attested_clean=True,
        current_time_ms=now,
        expected_inputs_digest=compute_inputs_commitment_hex(inputs),
    )
    auth_int = assemble_quorum_intent(
        intent_id="int-v105-nominal",
        wallet_id="cfr-v105-wallet",
        intent=rec,
        approvers=(ctx["i1"], ctx["i2"]),
        issued_at_ms=now - 5_000,
        expires_at_ms=now + 60_000,
        policy_epoch=1,
    )
    tx = _build_signed_tx(
        request_id="req-v105-nominal",
        inputs=inputs,
        outputs=outputs,
        fee_sats=2_000,
        nonce=1,
        created_at_ms=now - 1_000,
        btc_priv=ctx["btc_priv"],
        btc_pub_hex=ctx["btc_pub"],
        pq_pair=ctx["honest_pq"],
        auth_intent=auth_int,
        policy_epoch=1,
    )
    dec = gov.evaluate(tx, auth_int, current_time_ms=now)
    assert dec.execution_authorized is True
    assert dec.reason is Phase5DenialReason.NONE
    assert dec.invariants.c_crypto_valid is True
    assert dec.invariants.i_intent_authenticated is True


@pytest.mark.skipif(not _has_mldsa(), reason="ML-DSA requires cryptography with FIPS 204 support")
def test_unenrolled_pq_key_and_classical_approver_rejected(tmp_path: Path):
    """Enforce key enrollment pinning and post-quantum intent/recovery/policy quorums."""
    ctx = _setup_hardened_governor(tmp_path)
    gov = ctx["gov"]
    now = 1_800_000_010_000
    inputs, outputs, chg_addr = _nominal_inputs_and_outputs(btc_pub=ctx["btc_pub"], tag="a2")
    rec = IntentRecord(
        request_id="req-v1-rogue-pq",
        expected_recipient_address=_addr("recip"),
        expected_spend_sats=100_000,
        max_fee_sats=2_000,
        owned_change_addresses=(chg_addr,),
        required_quorum_approvals=2,
        obtained_quorum_approvals=2,
        environment_attested_clean=True,
        current_time_ms=now,
        expected_inputs_digest=compute_inputs_commitment_hex(inputs),
    )
    # 1) Authentic ML-DSA intent, BUT attacker injects an UNENROLLED rogue ML-DSA-65 keypair!
    auth_int = assemble_quorum_intent(
        intent_id="int-v1-rogue-pq",
        wallet_id="cfr-v105-wallet",
        intent=rec,
        approvers=(ctx["i1"], ctx["i2"]),
        issued_at_ms=now - 1_000,
        expires_at_ms=now + 60_000,
        policy_epoch=1,
    )
    rogue_pq = PQKeyPair(PQSignatureAlgorithm.ML_DSA_65)
    tx_rogue = _build_signed_tx(
        request_id="req-v1-rogue-pq",
        inputs=inputs,
        outputs=outputs,
        fee_sats=2_000,
        nonce=1,
        created_at_ms=now - 500,
        btc_priv=ctx["btc_priv"],
        btc_pub_hex=ctx["btc_pub"],
        pq_pair=rogue_pq,
        auth_intent=auth_int,
        policy_epoch=1,
    )
    dec = gov.evaluate(tx_rogue, auth_int, current_time_ms=now)
    assert dec.execution_authorized is False
    assert dec.reason is Phase5DenialReason.UNENROLLED_SIGNING_KEY
    assert dec.invariants.k_containment_active is True

    # 2) Classical-only Ed25519 recovery quorum cannot clear containment or pass policy transition
    st = gov.simulator.status()
    cls_rec = AsymmetricIntentApprover.generate("cls-r1", algorithm=IntentApprovalAlgorithm.ED25519)
    forged_rec = assemble_quorum_recovery(
        recovery_id="rec-cls-forged",
        wallet_id="cfr-v105-wallet",
        containment_reason=st.containment_reason,
        expected_state_seq=st.state_seq,
        expected_containment_epoch=st.containment_epoch,
        expected_policy_epoch=st.policy_epoch,
        recovery_nonce=1,
        issued_at_ms=now,
        expires_at_ms=now + 60_000,
        approvers=(cls_rec,),
        explicit_authorization=True,
        environment_attested_clean=True,
    )
    rec_dec = gov.recover_with_quorum(forged_rec, current_time_ms=now + 10)
    assert rec_dec.recovered is False
    assert rec_dec.reason == "PQ_RECOVERY_APPROVER_REQUIRED"
    assert rec_dec.containment_active is True

    # 3) Downgrade policy transition trying to turn off PQ approvers is denied by honest PQ recovery too
    downgraded = replace(gov.simulator.policy, require_pq_approvers=False)
    pt_req = PolicyTransitionRequest(
        transition_id="pt-downgrade-pq",
        wallet_id="cfr-v105-wallet",
        expected_state_seq=gov.simulator.status().state_seq,
        expected_policy_epoch=1,
        target_policy_epoch=2,
        new_policy=downgraded,
        issued_at_ms=now,
        expires_at_ms=now + 60_000,
    )
    pt_auth = assemble_policy_transition(request=pt_req, recovery_approvers=(ctx["r1"], ctx["r2"]))
    pt_dec = gov.transition_policy(pt_auth, current_time_ms=now + 20)
    assert pt_dec.transitioned is False
    assert pt_dec.reason is Phase5DenialReason.POLICY_ROLLBACK_OR_STALE


@pytest.mark.skipif(not _has_mldsa(), reason="ML-DSA requires cryptography with FIPS 204 support")
def test_hybrid_binding_rejects_unbundled_signatures(tmp_path: Path):
    """Require HybridBindingContext commitment rather than bare canonical transaction bytes."""
    ctx = _setup_hardened_governor(tmp_path)
    gov = ctx["gov"]
    now = 1_800_000_020_000
    inputs, outputs, chg_addr = _nominal_inputs_and_outputs(btc_pub=ctx["btc_pub"], tag="a3")
    rec = IntentRecord(
        request_id="req-f5-unbound",
        expected_recipient_address=_addr("recip"),
        expected_spend_sats=100_000,
        max_fee_sats=2_000,
        owned_change_addresses=(chg_addr,),
        required_quorum_approvals=2,
        obtained_quorum_approvals=2,
        environment_attested_clean=True,
        current_time_ms=now,
        expected_inputs_digest=compute_inputs_commitment_hex(inputs),
    )
    auth_int = assemble_quorum_intent(
        intent_id="int-f5-unbound",
        wallet_id="cfr-v105-wallet",
        intent=rec,
        approvers=(ctx["i1"], ctx["i2"]),
        issued_at_ms=now - 1_000,
        expires_at_ms=now + 60_000,
        policy_epoch=1,
    )
    # Sign raw tx.canonical_message_bytes() WITHOUT HybridBindingContext -> MUST fail under require_hybrid_binding=True
    tx_unbundled = _build_signed_tx(
        request_id="req-f5-unbound",
        inputs=inputs,
        outputs=outputs,
        fee_sats=2_000,
        nonce=1,
        created_at_ms=now - 500,
        btc_priv=ctx["btc_priv"],
        btc_pub_hex=ctx["btc_pub"],
        pq_pair=ctx["honest_pq"],
        auth_intent=auth_int,
        require_hybrid_binding=False,
    )
    dec = gov.evaluate(tx_unbundled, auth_int, current_time_ms=now)
    assert dec.execution_authorized is False
    assert dec.reason is Phase5DenialReason.INVALID_CLASSICAL_SIGNATURE


@pytest.mark.skipif(not _has_mldsa(), reason="ML-DSA requires cryptography with FIPS 204 support")
def test_input_digest_mismatch_and_timestamp_controls_enforced(tmp_path: Path):
    """Enforce UTXO input commitments, explicit timestamps, and monotonic clock progression."""
    # (a) Unbound UTXO swap + missing inputs digest
    ctx = _setup_hardened_governor(tmp_path / "sub_a")
    gov = ctx["gov"]
    now = 1_800_000_030_000
    small_in, _, chg_addr = _nominal_inputs_and_outputs(btc_pub=ctx["btc_pub"], tag="b1", input_sats=150_000)
    cold_in = (
        TxInputSpec(
            txid="ff" * 32,
            vout=7,
            amount_sats=5_000_000,
            script_type=ScriptType.P2WPKH_UNEXPOSED,
            pubkey_hex=ctx["btc_pub"],
            address=_addr("coldtreasury"),
        ),
    )
    swapped_out = (
        TxOutputSpec(_addr("recip"), 100_000, is_change=False),
        TxOutputSpec(chg_addr, 4_898_000, is_change=True),
    )
    rec_bound = IntentRecord(
        request_id="req-f6-swap",
        expected_recipient_address=_addr("recip"),
        expected_spend_sats=100_000,
        max_fee_sats=2_000,
        owned_change_addresses=(chg_addr,),
        required_quorum_approvals=2,
        obtained_quorum_approvals=2,
        environment_attested_clean=True,
        current_time_ms=now,
        expected_inputs_digest=compute_inputs_commitment_hex(small_in),
    )
    auth_bound = assemble_quorum_intent(
        intent_id="int-f6-swap",
        wallet_id="cfr-v105-wallet",
        intent=rec_bound,
        approvers=(ctx["i1"], ctx["i2"]),
        issued_at_ms=now - 1_000,
        expires_at_ms=now + 60_000,
        policy_epoch=1,
    )
    tx_swapped = _build_signed_tx(
        request_id="req-f6-swap",
        inputs=cold_in,
        outputs=swapped_out,
        fee_sats=2_000,
        nonce=1,
        created_at_ms=now - 500,
        btc_priv=ctx["btc_priv"],
        btc_pub_hex=ctx["btc_pub"],
        pq_pair=ctx["honest_pq"],
        auth_intent=auth_bound,
    )
    dec_swap = gov.evaluate(tx_swapped, auth_bound, current_time_ms=now)
    assert dec_swap.execution_authorized is False
    assert dec_swap.reason is Phase5DenialReason.INTENT_TX_MISMATCH

    # (b) Missing explicit current_time_ms rejected (using cleanly bound small_in tx)
    small_out = (
        TxOutputSpec(_addr("recip"), 100_000, is_change=False),
        TxOutputSpec(chg_addr, 48_000, is_change=True),
    )
    tx_valid_no_time = _build_signed_tx(
        request_id="req-f6-swap",
        inputs=small_in,
        outputs=small_out,
        fee_sats=2_000,
        nonce=1,
        created_at_ms=now - 500,
        btc_priv=ctx["btc_priv"],
        btc_pub_hex=ctx["btc_pub"],
        pq_pair=ctx["honest_pq"],
        auth_intent=auth_bound,
    )
    dec_no_time = gov.evaluate(tx_valid_no_time, auth_bound)
    assert dec_no_time.execution_authorized is False
    assert dec_no_time.reason is Phase5DenialReason.EXPLICIT_EVAL_TIME_REQUIRED

    # (c) Advance clock with nominal tx, then test backward clock spoof fails
    ctx2 = _setup_hardened_governor(tmp_path / "sub_b")
    btc_priv2, btc_pub2 = _gen_secp256k1()
    gov2_policy = replace(
        ctx2["gov"].simulator.policy,
        enrolled_classical_pubkeys=(ctx2["btc_pub"], btc_pub2),
    )
    gov2_tmp = tmp_path / "sub_b2"
    gov2 = create_phase5c_governor(
        gov2_tmp / "state",
        wallet_id="cfr-v105-wallet-mono",
        classical_verifier=Secp256k1EcdsaVerifier(),
        intent_approvers=(ctx2["i1"].public_descriptor(), ctx2["i2"].public_descriptor()),
        recovery_approvers=(ctx2["r1"].public_descriptor(), ctx2["r2"].public_descriptor()),
        intent_min_quorum=2,
        recovery_min_quorum=2,
        policy=gov2_policy,
        pq_verifier=StandardsPQVerifier(),
        authority_secret=b"cfr-v105-authority-secret-32byte",
        integrity_key=b"cfr-v105-integrity-key-32bytes!!",
        witness=FileContinuityWitness(gov2_tmp / "w.json", b"witness-key-mono-32-bytes-000001"),
        require_witness=True,
        min_intent_quorum_floor=2,
        min_recovery_quorum_floor=2,
        known_bitcoin_pubkeys=(ctx2["btc_pub"], btc_pub2),
    )
    in1, out1, chg1 = _nominal_inputs_and_outputs(btc_pub=ctx2["btc_pub"], tag="c1")
    t1 = 1_800_000_100_000
    r1 = IntentRecord(
        request_id="req-f6-mono-1",
        expected_recipient_address=_addr("recip"),
        expected_spend_sats=100_000,
        max_fee_sats=2_000,
        owned_change_addresses=(chg1,),
        required_quorum_approvals=2,
        obtained_quorum_approvals=2,
        environment_attested_clean=True,
        current_time_ms=t1,
        expected_inputs_digest=compute_inputs_commitment_hex(in1),
    )
    a1 = assemble_quorum_intent(
        intent_id="int-f6-mono-1",
        wallet_id="cfr-v105-wallet-mono",
        intent=r1,
        approvers=(ctx2["i1"], ctx2["i2"]),
        issued_at_ms=t1 - 5_000,
        expires_at_ms=t1 + 60_000,
        policy_epoch=1,
    )
    tx1 = _build_signed_tx(
        request_id="req-f6-mono-1",
        inputs=in1,
        outputs=out1,
        fee_sats=2_000,
        nonce=1,
        created_at_ms=t1 - 1_000,
        btc_priv=ctx2["btc_priv"],
        btc_pub_hex=ctx2["btc_pub"],
        pq_pair=ctx2["honest_pq"],
        auth_intent=a1,
    )
    assert gov2.evaluate(tx1, a1, current_time_ms=t1).execution_authorized is True

    # Attempt backdated clock t0 < t1 (using fresh unexposed btc_pub2 so address reuse doesn't trigger first)
    in2, out2, chg2 = _nominal_inputs_and_outputs(btc_pub=btc_pub2, tag="c2")
    t_back = t1 - 10_000
    r2 = IntentRecord(
        request_id="req-f6-mono-2",
        expected_recipient_address=_addr("recip"),
        expected_spend_sats=100_000,
        max_fee_sats=2_000,
        owned_change_addresses=(chg2,),
        required_quorum_approvals=2,
        obtained_quorum_approvals=2,
        environment_attested_clean=True,
        current_time_ms=t_back,
        expected_inputs_digest=compute_inputs_commitment_hex(in2),
    )
    a2 = assemble_quorum_intent(
        intent_id="int-f6-mono-2",
        wallet_id="cfr-v105-wallet-mono",
        intent=r2,
        approvers=(ctx2["i1"], ctx2["i2"]),
        issued_at_ms=t_back - 1_000,
        expires_at_ms=t_back + 60_000,
        policy_epoch=1,
    )
    tx2 = _build_signed_tx(
        request_id="req-f6-mono-2",
        inputs=in2,
        outputs=out2,
        fee_sats=2_000,
        nonce=2,
        created_at_ms=t_back - 500,
        btc_priv=btc_priv2,
        btc_pub_hex=btc_pub2,
        pq_pair=ctx2["honest_pq"],
        auth_intent=a2,
    )
    dec_back = gov2.evaluate(tx2, a2, current_time_ms=t_back)
    assert dec_back.execution_authorized is False
    assert dec_back.reason is Phase5DenialReason.TX_REPLAY_OR_STALE


@pytest.mark.skipif(not _has_mldsa(), reason="ML-DSA requires cryptography with FIPS 204 support")
def test_quorum_witness_tolerance_and_two_phase_integrity_remediation(tmp_path: Path):
    """Verify M-of-N witness fault tolerance and two-phase integrity remediation."""
    # Part 1: 2-of-3 QuorumContinuityWitness survives corruption of 1 witness!
    ctx = _setup_hardened_governor(tmp_path / "quorum_case", use_quorum_witness=True)
    gov = ctx["gov"]
    now = 1_800_000_040_000
    # Corrupt witness w3 on disk
    w3 = ctx["witness"].witnesses[2]
    w3.witness_path.write_bytes(b"corrupted-witness-3")

    in1, out1, chg1 = _nominal_inputs_and_outputs(btc_pub=ctx["btc_pub"], tag="d1")
    rec1 = IntentRecord(
        request_id="req-q-wit-1",
        expected_recipient_address=_addr("recip"),
        expected_spend_sats=100_000,
        max_fee_sats=2_000,
        owned_change_addresses=(chg1,),
        required_quorum_approvals=2,
        obtained_quorum_approvals=2,
        environment_attested_clean=True,
        current_time_ms=now,
        expected_inputs_digest=compute_inputs_commitment_hex(in1),
    )
    a1 = assemble_quorum_intent(
        intent_id="int-q-wit-1",
        wallet_id="cfr-v105-wallet",
        intent=rec1,
        approvers=(ctx["i1"], ctx["i2"]),
        issued_at_ms=now - 1_000,
        expires_at_ms=now + 60_000,
        policy_epoch=1,
    )
    tx1 = _build_signed_tx(
        request_id="req-q-wit-1",
        inputs=in1,
        outputs=out1,
        fee_sats=2_000,
        nonce=1,
        created_at_ms=now - 500,
        btc_priv=ctx["btc_priv"],
        btc_pub_hex=ctx["btc_pub"],
        pq_pair=ctx["honest_pq"],
        auth_intent=a1,
    )
    assert gov.evaluate(tx1, a1, current_time_ms=now).execution_authorized is True

    # Corrupt witness w2 ALSO -> now 2-of-3 corrupted -> fails closed!
    ctx["witness"].witnesses[1].witness_path.write_bytes(b"corrupted-witness-2")
    in2, out2, chg2 = _nominal_inputs_and_outputs(btc_pub=ctx["btc_pub"], tag="d2")
    rec2 = replace(
        rec1,
        request_id="req-q-wit-2",
        owned_change_addresses=(chg2,),
        expected_inputs_digest=compute_inputs_commitment_hex(in2),
    )
    a2 = assemble_quorum_intent(
        intent_id="int-q-wit-2",
        wallet_id="cfr-v105-wallet",
        intent=rec2,
        approvers=(ctx["i1"], ctx["i2"]),
        issued_at_ms=now - 1_000,
        expires_at_ms=now + 60_000,
        policy_epoch=1,
    )
    tx2 = _build_signed_tx(
        request_id="req-q-wit-2",
        inputs=in2,
        outputs=out2,
        fee_sats=2_000,
        nonce=2,
        created_at_ms=now - 500,
        btc_priv=ctx["btc_priv"],
        btc_pub_hex=ctx["btc_pub"],
        pq_pair=ctx["honest_pq"],
        auth_intent=a2,
    )
    denied_2of3 = gov.evaluate(tx2, a2, current_time_ms=now + 100)
    assert denied_2of3.execution_authorized is False
    assert denied_2of3.reason is Phase5DenialReason.STATE_CONTINUITY_FAILED

    # Part 2: Single witness T=1 fault + two-phase quorum remediation heals WITHOUT dropping K=1
    ctx_s = _setup_hardened_governor(tmp_path / "single_remediate", use_quorum_witness=False)
    gov_s = ctx_s["gov"]
    gov_s.simulator.record_governed_denial(
        WalletDenialReason.ENVIRONMENT_COMPROMISED,
        trigger_containment=True,
        containment_reason="tamper_detected",
    )
    ctx_s["witness"].witness_path.write_bytes(b"corrupted-single-witness")
    st_t1 = gov_s.simulator.status()

    # Ordinary recovery fails closed with TRUSTED_STATE_REMEDIATION_REQUIRED
    rem_auth = assemble_quorum_recovery(
        recovery_id="rec-rem-1",
        wallet_id="cfr-v105-wallet",
        containment_reason=st_t1.containment_reason,
        expected_state_seq=st_t1.state_seq,
        expected_containment_epoch=st_t1.containment_epoch,
        expected_policy_epoch=st_t1.policy_epoch,
        recovery_nonce=1,
        issued_at_ms=now,
        expires_at_ms=now + 60_000,
        approvers=(ctx_s["r1"], ctx_s["r2"]),
        explicit_authorization=True,
        environment_attested_clean=True,
        acknowledge_integrity_fault=True,
    )
    blocked = gov_s.recover_with_quorum(rem_auth, current_time_ms=now + 10)
    assert blocked.recovered is False
    assert blocked.reason == "TRUSTED_STATE_REMEDIATION_REQUIRED"

    # Phase 1 remediation repairs integrity while keeping K=1 containment ACTIVE
    rem_dec = gov_s.remediate_integrity_with_quorum(
        rem_auth,
        current_time_ms=now + 20,
        known_revoked_pubkeys=("deadbeef" * 8,),
    )
    assert rem_dec.recovered is False
    assert rem_dec.containment_active is True
    assert rem_dec.integrity_compromised is False
    assert rem_dec.reason == "INTEGRITY_REMEDIATED_CONTAINMENT_PRESERVED"

    # Phase 2 ordinary recovery now succeeds cleanly at updated epoch/seq!
    st_healed = gov_s.simulator.status()
    rec_auth2 = assemble_quorum_recovery(
        recovery_id="rec-rem-2",
        wallet_id="cfr-v105-wallet",
        containment_reason=st_healed.containment_reason,
        expected_state_seq=st_healed.state_seq,
        expected_containment_epoch=st_healed.containment_epoch,
        expected_policy_epoch=st_healed.policy_epoch,
        recovery_nonce=2,
        issued_at_ms=now + 30,
        expires_at_ms=now + 60_000,
        approvers=(ctx_s["r1"], ctx_s["r2"]),
        explicit_authorization=True,
        environment_attested_clean=True,
        acknowledge_integrity_fault=False,
    )
    clear_dec = gov_s.recover_with_quorum(rec_auth2, current_time_ms=now + 40)
    assert clear_dec.recovered is True
    assert clear_dec.containment_active is False
    assert ("deadbeef" * 8) in gov_s.status().revoked_pubkeys


def test_pq_verifier_bounds_enforced_fail_closed():
    verifier = StandardsPQVerifier()
    oversized_msg = b"a" * 1_100_000
    assert (
        verifier.verify(
            PQSignatureAlgorithm.ML_DSA_65.value,
            oversized_msg,
            "00" * 1952,
            "00" * 64,
        )
        is False
    )


def test_phase5f_formal_safety_and_liveness_verified():
    from scripts.phase5f_verify_cfr import find_z3, run_verification

    if find_z3() is None:
        pytest.skip("z3 CLI not installed in CI image")
    report = run_verification()
    assert report["all_expected"] is True
    assert report["safety_obligations_discharged"] == report["safety_obligations_total"]
    assert report["liveness_checks_satisfiable"] == report["liveness_checks_total"]


@pytest.mark.skipif(not _has_mldsa(), reason="ML-DSA requires cryptography with FIPS 204 support")
def test_require_pq_hybrid_defaults_safe_fail_closed(tmp_path: Path):
    """Verify create_phase5_policy(require_pq_hybrid=True) enables all CFR locks by default."""
    from ailee.domains.wallet_governance import create_phase5_policy

    p = create_phase5_policy(require_pq_hybrid=True)
    assert p.require_pq_approvers is True
    assert p.enforce_enrolled_pubkeys is True
    assert p.require_hybrid_binding is True
    assert p.require_bound_inputs is True
    assert p.require_explicit_eval_time is True

    # Empty enrolled_pq_pubkeys fails closed if classical approvers or unpinned PQ keys are used
    ctx = _setup_hardened_governor(tmp_path)
    empty_allowlist_policy = create_phase5_policy(require_pq_hybrid=True)
    gov_empty = create_phase5c_governor(
        tmp_path / "empty_allow",
        wallet_id="cfr-empty-allow",
        classical_verifier=Secp256k1EcdsaVerifier(),
        intent_approvers=(ctx["i1"].public_descriptor(), ctx["i2"].public_descriptor()),
        recovery_approvers=(ctx["r1"].public_descriptor(), ctx["r2"].public_descriptor()),
        intent_min_quorum=2,
        recovery_min_quorum=2,
        policy=empty_allowlist_policy,
        pq_verifier=StandardsPQVerifier(),
        authority_secret=b"cfr-v105-authority-secret-32byte",
        integrity_key=b"cfr-v105-integrity-key-32bytes!!",
        witness=FileContinuityWitness(tmp_path / "w_empty.json", b"witness-key-empty-32-bytes-00001"),
        require_witness=True,
    )
    now = 1_800_000_200_000
    inputs, outputs, chg = _nominal_inputs_and_outputs(btc_pub=ctx["btc_pub"], tag="e1")
    rec = IntentRecord(
        request_id="req-empty-allow",
        expected_recipient_address=_addr("recip"),
        expected_spend_sats=100_000,
        max_fee_sats=2_000,
        owned_change_addresses=(chg,),
        required_quorum_approvals=2,
        obtained_quorum_approvals=2,
        environment_attested_clean=True,
        current_time_ms=now,
        expected_inputs_digest=compute_inputs_commitment_hex(inputs),
    )
    auth_int = assemble_quorum_intent(
        intent_id="int-empty-allow",
        wallet_id="cfr-empty-allow",
        intent=rec,
        approvers=(ctx["i1"], ctx["i2"]),
        issued_at_ms=now - 1_000,
        expires_at_ms=now + 60_000,
        policy_epoch=1,
    )
    tx = _build_signed_tx(
        request_id="req-empty-allow",
        inputs=inputs,
        outputs=outputs,
        fee_sats=2_000,
        nonce=1,
        created_at_ms=now - 500,
        btc_priv=ctx["btc_priv"],
        btc_pub_hex=ctx["btc_pub"],
        pq_pair=ctx["honest_pq"],
        auth_intent=auth_int,
    )
    dec = gov_empty.evaluate(tx, auth_int, current_time_ms=now)
    assert dec.execution_authorized is False
    assert dec.reason is Phase5DenialReason.UNENROLLED_SIGNING_KEY


def test_policy_allowlist_canonical_normalization_across_snapshots(tmp_path: Path):
    """Unsorted, mixed-case, or duplicate enrolled pubkeys normalize deterministically."""
    from ailee.domains.wallet_governance import WalletPolicyConfig, policy_from_snapshot
    from ailee.domains.wallet_governance.persistence import policy_to_snapshot

    low_k = "02" + "aa" * 32
    high_k = "03" + "bb" * 32
    p = WalletPolicyConfig(
        allow_geometric_veto=False,
        require_pq_hybrid=True,
        require_pq_approvers=True,
        enforce_enrolled_pubkeys=True,
        enrolled_pq_pubkeys=("FF" * 32, "11" * 32, "ff" * 32, " "),
        enrolled_classical_pubkeys=(high_k.upper(), low_k, high_k),
    )
    assert p.enrolled_pq_pubkeys == ("11" * 32, "ff" * 32)
    assert p.enrolled_classical_pubkeys == (low_k, high_k)
    assert policy_from_snapshot(policy_to_snapshot(p)) == p

    p_rev = replace(p, enrolled_classical_pubkeys=(high_k, low_k))
    assert p_rev == p

    if _has_mldsa():
        ctx = _setup_hardened_governor(tmp_path / "canon")
        p_rev_gov = replace(
            ctx["gov"].simulator.policy,
            enrolled_classical_pubkeys=(high_k, low_k),
        )
        gov_rev = create_phase5c_governor(
            tmp_path / "canon_gov",
            wallet_id="cfr-canon-wallet",
            classical_verifier=Secp256k1EcdsaVerifier(),
            intent_approvers=(ctx["i1"].public_descriptor(), ctx["i2"].public_descriptor()),
            recovery_approvers=(ctx["r1"].public_descriptor(), ctx["r2"].public_descriptor()),
            intent_min_quorum=2,
            recovery_min_quorum=2,
            policy=p_rev_gov,
            pq_verifier=StandardsPQVerifier(),
            authority_secret=b"cfr-v105-authority-secret-32byte",
            integrity_key=b"cfr-v105-integrity-key-32bytes!!",
            witness=FileContinuityWitness(tmp_path / "w_canon.json", b"witness-key-canon-32-bytes-00001"),
            require_witness=True,
            min_intent_quorum_floor=2,
            min_recovery_quorum_floor=2,
            known_bitcoin_pubkeys=(high_k, low_k),
        )
        assert gov_rev.simulator.policy.enrolled_classical_pubkeys == (low_k, high_k)
