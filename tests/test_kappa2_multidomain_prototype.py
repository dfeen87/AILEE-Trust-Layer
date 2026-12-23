# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 6 prototype tests for kappa >= 2 multi-domain resilience strengthening.

Exercises offline process isolation, Domain B (Node.js) raw-tx/ledger checks,
cross-domain co-authorization on policy rotation & T=1 remediation, watermark
preservation across T=1, pure-Rust + Node.js + Python unanimous verification,
hardware-ready SignerAdapterProtocol boundary, Z3 formal verification/trace
conformance, and isolated Bitcoin Core regtest 2-of-2 P2WSH enforcement.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace
import hashlib
import importlib.util
from pathlib import Path
import shutil
import struct
import tempfile
import pytest

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    CrossRuntimeVerifier,
    DomainBProcessHandle,
    FileContinuityWitness,
    HybridBindingContext,
    HybridDualAuthorizer,
    IntentApprovalAlgorithm,
    IntentRecord,
    NetworkMode,
    PQKeyPair,
    PQSignatureAlgorithm,
    Phase5DenialReason,
    PolicyTransitionRequest,
    ProcessIsolatedSigner,
    ProcessWitnessDaemon,
    QuorumContinuityWitness,
    ScriptType,
    Secp256k1EcdsaVerifier,
    SignerAdapterProtocol,
    StandardsPQVerifier,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    assemble_cross_domain_policy_transition,
    assemble_policy_transition,
    assemble_quorum_recovery,
    compute_governed_signing_message,
    compute_inputs_commitment_hex,
    compute_outputs_commitment_hex,
    create_kappa2_hardened_policy,
    create_phase5_policy,
    create_phase5c_governor,
    open_phase5c_governor,
)
from ailee.domains.wallet_governance.domain_separation_ipc import find_rust_verifier_binary
from ailee.domains.wallet_governance.pqc_hybrid import _find_pqc_openssl
from ailee.domains.wallet_governance.trust_separation import (
    _verify_asymmetric_signature,
)

NOW = 1_800_300_000_000


# Minimal pure-Python SegWit Bech32 helper to craft real binary test rawtx fixtures
_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"


def _bech32_decode_witness_prog(addr: str) -> tuple[int, bytes]:
    pos = addr.rfind("1")
    data = [_CHARSET.index(c) for c in addr[pos + 1 :]]
    ver = data[0]
    acc, bits, out = 0, 0, []
    for v in data[1:-6]:
        acc = (acc << 5) | v
        bits += 5
        while bits >= 8:
            bits -= 8
            out.append((acc >> bits) & 0xFF)
    return ver, bytes(out)


def _encode_p2wpkh_raw_tx(inputs: tuple[TxInputSpec, ...], outputs: tuple[TxOutputSpec, ...]) -> str:
    parts = [struct.pack("<I", 2), b"\x00\x01", bytes([len(inputs)])]
    for inp in inputs:
        parts.append(bytes.fromhex(inp.txid)[::-1])
        parts.append(struct.pack("<I", inp.vout))
        parts.append(b"\x00")
        parts.append(struct.pack("<I", 0xFFFFFFFD))
    parts.append(bytes([len(outputs)]))
    for out in outputs:
        ver, prog = _bech32_decode_witness_prog(out.address)
        op = b"\x00" if ver == 0 else bytes([0x50 + ver])
        spk = op + bytes([len(prog)]) + prog
        parts.append(struct.pack("<Q", out.amount_sats))
        parts.append(bytes([len(spk)]) + spk)
    for _ in inputs:
        parts.append(b"\x02\x01\xaa\x01\xbb")
    parts.append(struct.pack("<I", 0))
    return b"".join(parts).hex()


def _valid_regtest_bech32(tag_byte: int, len_bytes: int = 20) -> str:
    prog = bytes([tag_byte]) * len_bytes
    acc, bits, words = 0, 0, [0]
    for b in prog:
        acc = (acc << 8) | b
        bits += 8
        while bits >= 5:
            bits -= 5
            words.append((acc >> bits) & 31)
    if bits:
        words.append((acc << (5 - bits)) & 31)
    gen = [0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3]

    def polymod(vals: list[int]) -> int:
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


ADDR_IN_1 = _valid_regtest_bech32(0x11)
ADDR_IN_2 = _valid_regtest_bech32(0x12)
ADDR_DST_1 = _valid_regtest_bech32(0x22)
ADDR_CHG_1 = _valid_regtest_bech32(0x33)
ADDR_DST_2 = _valid_regtest_bech32(0x44)
ADDR_CHG_2 = _valid_regtest_bech32(0x55)
ADDR_ROGUE = _valid_regtest_bech32(0x99)


def _has_cryptography() -> bool:
    return importlib.util.find_spec("cryptography") is not None


def _has_ecdsa() -> bool:
    return importlib.util.find_spec("ecdsa") is not None


def _has_secp256k1_backend() -> bool:
    return _has_cryptography() or _has_ecdsa()


def _has_pqc_openssl() -> bool:
    return _find_pqc_openssl() is not None


def _has_mldsa() -> bool:
    if _has_pqc_openssl():
        return True
    if not _has_cryptography():
        return False
    try:
        return (
            importlib.util.find_spec("cryptography.hazmat.primitives.asymmetric.mldsa")
            is not None
        )
    except Exception:
        return False


def _has_ed25519_verify_backend() -> bool:
    return _has_cryptography() or shutil.which("openssl") is not None


def _has_node_and_rust() -> bool:
    return shutil.which("node") is not None and find_rust_verifier_binary() is not None


def _has_z3() -> bool:
    return any(
        cand is not None and Path(cand).is_file()
        for cand in (
            shutil.which("z3"),
            "/opt/homebrew/bin/z3",
            "/usr/local/bin/z3",
            "/usr/bin/z3",
        )
    )


def _gen_secp256k1_signer():
    """Return (compressed_pubkey_hex, sign_der_sha256_fn) using cryptography or ecdsa."""
    try:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        priv = ec.generate_private_key(ec.SECP256K1())
        pub_hex = (
            priv.public_key()
            .public_bytes(
                serialization.Encoding.X962,
                serialization.PublicFormat.CompressedPoint,
            )
            .hex()
        )
        return pub_hex, lambda msg: bytes(priv.sign(msg, ec.ECDSA(hashes.SHA256())))
    except ImportError:
        import ecdsa  # type: ignore[import-untyped]

        sk = ecdsa.SigningKey.generate(curve=ecdsa.SECP256k1)
        pub_hex = sk.verifying_key.to_string("compressed").hex()
        return pub_hex, lambda msg: bytes(
            sk.sign_deterministic(
                msg, hashfunc=hashlib.sha256, sigencode=ecdsa.util.sigencode_der
            )
        )


@pytest.mark.skipif(
    not (_has_pqc_openssl() and _has_secp256k1_backend()),
    reason="Requires OpenSSL >= 3.5 CLI (ML-DSA/SLH-DSA) and secp256k1 backend",
)
def test_openssl_mldsa_ed25519_ecdsa_slhdsa_fallbacks_work():
    pq_v = StandardsPQVerifier()
    msg = b"kappa2-crypto-fallback-vector"
    for alg in (
        PQSignatureAlgorithm.ML_DSA_44,
        PQSignatureAlgorithm.ML_DSA_65,
        PQSignatureAlgorithm.ML_DSA_87,
        PQSignatureAlgorithm.SLH_DSA_SHA2_128S,
    ):
        kp = PQKeyPair(alg)
        sig = kp.sign(msg)
        assert pq_v.verify(alg.value, msg, kp.public_key_bytes.hex(), sig.hex())
        assert not pq_v.verify(alg.value, msg + b"!", kp.public_key_bytes.hex(), sig.hex())

    for ialg in (
        IntentApprovalAlgorithm.ED25519,
        IntentApprovalAlgorithm.SECP256K1_ECDSA,
        IntentApprovalAlgorithm.ML_DSA_65,
        IntentApprovalAlgorithm.SLH_DSA_SHA2_128S,
    ):
        app = AsymmetricIntentApprover.generate(f"id-{ialg.name}", algorithm=ialg)
        s = app.sign_commitment(msg)
        assert _verify_asymmetric_signature(ialg, app.pubkey_hex, msg, s.signature_hex)
        assert not _verify_asymmetric_signature(ialg, app.pubkey_hex, msg + b"x", s.signature_hex)


@pytest.mark.skipif(
    not _has_secp256k1_backend(),
    reason="Requires cryptography or ecdsa secp256k1 backend",
)
def test_quorum_witness_rejects_duplicate_keys_and_in_dir_children(tmp_path: Path):
    w_a = FileContinuityWitness(tmp_path / "wa.json", b"same-key-32-bytes-00000000000001")
    w_b = FileContinuityWitness(tmp_path / "wb.json", b"same-key-32-bytes-00000000000001")
    with pytest.raises(ValueError, match="integrity keys must be distinct"):
        QuorumContinuityWitness((w_a, w_b), min_quorum=2)

    state_dir = tmp_path / "state"
    inside_w = FileContinuityWitness(state_dir / "bad.json", b"distinct-k1-32-bytes-00000000001")
    outside_w = FileContinuityWitness(tmp_path / "ok.json", b"distinct-k2-32-bytes-00000000002")
    qw = QuorumContinuityWitness((inside_w, outside_w), min_quorum=2)
    i1 = AsymmetricIntentApprover.generate("i1", algorithm=IntentApprovalAlgorithm.SECP256K1_ECDSA)
    r1 = AsymmetricIntentApprover.generate("r1", algorithm=IntentApprovalAlgorithm.SECP256K1_ECDSA)
    with pytest.raises(ValueError, match="outside the state directory"):
        create_phase5c_governor(
            state_dir,
            wallet_id="dup-check",
            classical_verifier=Secp256k1EcdsaVerifier(),
            pq_verifier=StandardsPQVerifier(),
            intent_approvers=(i1.public_descriptor(),),
            recovery_approvers=(r1.public_descriptor(),),
            intent_min_quorum=1,
            recovery_min_quorum=1,
            witness=qw,
            require_witness=True,
        )


@pytest.mark.skipif(
    not (_has_pqc_openssl() and _has_node_and_rust() and _has_secp256k1_backend()),
    reason="Requires OpenSSL >= 3.5 CLI, Node.js, Rust verifier binary, and secp256k1 backend",
)
def test_cross_process_witness_and_domain_b_and_cross_runtime(tmp_path: Path):
    wallet_id = "kappa2-e2e-wallet"
    with contextlib.ExitStack() as stack:
        sock_tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="k2s-"))
        wd1 = stack.enter_context(
            ProcessWitnessDaemon.start(
                socket_path=Path(sock_tmp) / "w1.sock",
                witness_path=tmp_path / "w1" / "cp.json",
                integrity_key=b"wit-key-1-32bytes-padding-000001",
            )
        )
        wd2 = stack.enter_context(
            ProcessWitnessDaemon.start(
                socket_path=Path(sock_tmp) / "w2.sock",
                witness_path=tmp_path / "w2" / "cp.json",
                integrity_key=b"wit-key-2-32bytes-padding-000002",
            )
        )
        wd3 = stack.enter_context(
            ProcessWitnessDaemon.start(
                socket_path=Path(sock_tmp) / "w3.sock",
                witness_path=tmp_path / "w3" / "cp.json",
                integrity_key=b"wit-key-3-32bytes-padding-000003",
            )
        )
        sig_c = stack.enter_context(
            ProcessIsolatedSigner.start(
                socket_path=Path(sock_tmp) / "sig_c.sock",
                key_id="btc-c",
                algorithm="secp256k1-ECDSA-SHA256",
            )
        )
        sig_c2 = stack.enter_context(
            ProcessIsolatedSigner.start(
                socket_path=Path(sock_tmp) / "sig_c2.sock",
                key_id="btc-c2",
                algorithm="secp256k1-ECDSA-SHA256",
            )
        )
        sig_pq = stack.enter_context(
            ProcessIsolatedSigner.start(
                socket_path=Path(sock_tmp) / "sig_pq.sock",
                key_id="btc-pq",
                algorithm="ML-DSA-65",
            )
        )
        domb = stack.enter_context(
            DomainBProcessHandle.start(
                socket_path=Path(sock_tmp) / "domb.sock",
                state_dir=tmp_path / "domb_state",
                wallet_id=wallet_id,
                policy=create_kappa2_hardened_policy(
                    enrolled_pq_pubkeys=(sig_pq.pubkey_hex,),
                    enrolled_classical_pubkeys=(sig_c.pubkey_hex, sig_c2.pubkey_hex),
                    daily_velocity_limit_sats=150_000,
                ),
            )
        )
        # Verify SignerAdapterProtocol & honest hardware metadata
        assert isinstance(sig_c, SignerAdapterProtocol)
        att = sig_c.attestation_metadata()
        assert att["hardware_rooted"] is False
        assert att["attestation_type"] == "software_process_isolation_only"
        assert att["hsm_protocol_compatible"] is True

        # Verify HybridDualAuthorizer still binds cleanly with ProcessIsolatedSigner
        r1 = AsymmetricIntentApprover.generate("rec-1", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
        r2 = AsymmetricIntentApprover.generate("rec-2", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
        pol = create_kappa2_hardened_policy(
            enrolled_pq_pubkeys=(sig_pq.pubkey_hex,),
            enrolled_classical_pubkeys=(sig_c.pubkey_hex, sig_c2.pubkey_hex),
            daily_velocity_limit_sats=150_000,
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
            authority_secret=b"dom-a-auth-secret-32-bytes-00001",
            integrity_key=b"dom-a-int-key-32-bytes-000000001",
            witness=qw,
            require_witness=True,
            min_intent_quorum_floor=2,
            min_recovery_quorum_floor=2,
        )

        # Build tx #1 + real raw tx binary fixture
        ins1 = (TxInputSpec("aa" * 32, 0, 5_000_000, ScriptType.P2WPKH_UNEXPOSED, sig_c.pubkey_hex, ADDR_IN_1),)
        outs1 = (
            TxOutputSpec(ADDR_DST_1, 100_000, is_change=False),
            TxOutputSpec(ADDR_CHG_1, 4_898_000, is_change=True),
        )
        raw1 = _encode_p2wpkh_raw_tx(ins1, outs1)
        draft1 = WalletCandidateTx(
            "req-1",
            NetworkMode.REGTEST,
            WalletActionKind.SPEND,
            ins1,
            outs1,
            2_000,
            200,
            1,
            NOW - 100,
            2,
            sig_c.pubkey_hex,
            "00",
            "ML-DSA-65",
            sig_pq.pubkey_hex,
            "00",
        )

        # Rogue destination spoofed by compromised Domain A against actual raw tx must fail in Domain B
        rogue_outs = (
            TxOutputSpec(ADDR_ROGUE, 100_000, is_change=False),
            TxOutputSpec(ADDR_CHG_1, 4_898_000, is_change=True),
        )
        rogue_intent = IntentRecord(
            "req-rogue",
            ADDR_ROGUE,
            100_000,
            2_000,
            (ADDR_CHG_1,),
            2,
            2,
            True,
            NOW,
            compute_inputs_commitment_hex(ins1),
            compute_outputs_commitment_hex(rogue_outs),
        )
        ok_rogue, _, rsn_rogue = domb.evaluate_intent(
            tx=replace(draft1, request_id="req-rogue", outputs=rogue_outs),
            intent_id="int-rogue",
            wallet_id=wallet_id,
            issued_at_ms=NOW - 50,
            expires_at_ms=NOW + 60_000,
            intent=rogue_intent,
            policy_epoch=1,
            raw_tx_hex=raw1,
        )
        assert not ok_rogue and rsn_rogue == "RAW_TX_OUTPUT_MISMATCH"

        # Legitimate tx #1 signed by Node Domain B, verified by Python + Rust + Node
        irec1 = IntentRecord(
            "req-1",
            ADDR_DST_1,
            100_000,
            2_000,
            (ADDR_CHG_1,),
            2,
            2,
            True,
            NOW,
            compute_inputs_commitment_hex(ins1),
            compute_outputs_commitment_hex(outs1),
        )
        ok1, auth1, _ = domb.evaluate_intent(
            tx=draft1,
            intent_id="int-1",
            wallet_id=wallet_id,
            issued_at_ms=NOW - 50,
            expires_at_ms=NOW + 60_000,
            intent=irec1,
            policy_epoch=1,
            raw_tx_hex=raw1,
        )
        assert ok1 and auth1 is not None
        msg1 = compute_governed_signing_message(draft1, auth1, policy_epoch=1, require_hybrid_binding=True)
        signed1 = replace(
            draft1,
            classical_signature_hex=sig_c.sign_digest(msg1).hex(),
            pq_signature_hex=sig_pq.sign_digest(msg1).hex(),
        )
        cr = CrossRuntimeVerifier().verify_unanimous(
            tx=signed1, auth_intent=auth1, signing_message=msg1, raw_tx_hex=raw1, policy=pol
        )
        assert cr.agreed and cr.python_ok and cr.rust_ok and cr.node_ok, cr.violations

        # Tampered tx caught cleanly by CrossRuntimeVerifier (Python, Rust, AND Node!)
        cr_bad = CrossRuntimeVerifier().verify_unanimous(
            tx=replace(signed1, fee_sats=3_000),
            auth_intent=auth1,
            signing_message=msg1,
            raw_tx_hex=raw1,
            policy=pol,
        )
        assert (
            not cr_bad.agreed
            and not cr_bad.python_ok
            and not cr_bad.rust_ok
            and not cr_bad.node_ok
        )

        # Check HybridDualAuthorizer verifies signatures produced by ProcessIsolatedSigner
        hctx = HybridBindingContext(
            network=NetworkMode.REGTEST,
            tx_commitment_bytes=signed1.canonical_message_bytes(),
            classical_alg="secp256k1-ECDSA-SHA256",
            pq_alg=PQSignatureAlgorithm.ML_DSA_65,
            classical_pubkey_bytes=sig_c.public_key_bytes,
            pq_pubkey_bytes=sig_pq.public_key_bytes,
            policy_epoch=1,
            intent_digest_hex=cr.outputs_digest_hex,  # arbitrary domain digest for local API check
        )
        hmsg = hctx.canonical_message()
        hres = HybridDualAuthorizer(Secp256k1EcdsaVerifier().verify, StandardsPQVerifier()).verify_hybrid(
            hctx,
            sig_c.sign_digest(hmsg).hex(),
            sig_pq.sign_digest(hmsg).hex(),
            claimed_pq_alg=PQSignatureAlgorithm.ML_DSA_65,
        )
        assert hres.authorized

        dec1 = gov.evaluate(signed1, auth1, current_time_ms=NOW)
        assert dec1.execution_authorized

        # Kill 1-of-3 witness daemon -> 2-of-3 quorum still passes tx #2 (40k sats <= 150k limit)!
        wd3.witness_path.write_bytes(b"corrupt-w3")
        ins2 = (TxInputSpec("bb" * 32, 0, 5_000_000, ScriptType.P2WPKH_UNEXPOSED, sig_c2.pubkey_hex, ADDR_IN_2),)
        outs2 = (
            TxOutputSpec(ADDR_DST_2, 40_000, is_change=False),
            TxOutputSpec(ADDR_CHG_2, 4_958_000, is_change=True),
        )
        raw2 = _encode_p2wpkh_raw_tx(ins2, outs2)
        irec2 = IntentRecord(
            "req-2",
            ADDR_DST_2,
            40_000,
            2_000,
            (ADDR_CHG_2,),
            2,
            2,
            True,
            NOW + 500,
            compute_inputs_commitment_hex(ins2),
            compute_outputs_commitment_hex(outs2),
        )
        draft2 = WalletCandidateTx(
            "req-2",
            NetworkMode.REGTEST,
            WalletActionKind.SPEND,
            ins2,
            outs2,
            2_000,
            200,
            2,
            NOW + 400,
            2,
            sig_c2.pubkey_hex,
            "00",
            "ML-DSA-65",
            sig_pq.pubkey_hex,
            "00",
        )
        ok2, auth2, _ = domb.evaluate_intent(
            tx=draft2,
            intent_id="int-2",
            wallet_id=wallet_id,
            issued_at_ms=NOW + 450,
            expires_at_ms=NOW + 60_000,
            intent=irec2,
            policy_epoch=1,
            raw_tx_hex=raw2,
        )
        assert ok2 and auth2 is not None
        msg2 = compute_governed_signing_message(draft2, auth2, policy_epoch=1, require_hybrid_binding=True)
        signed2 = replace(
            draft2,
            classical_signature_hex=sig_c2.sign_digest(msg2).hex(),
            pq_signature_hex=sig_pq.sign_digest(msg2).hex(),
        )
        dec2 = gov.evaluate(signed2, auth2, current_time_ms=NOW + 500)
        assert dec2.execution_authorized, dec2

        # Domain B independently blocks tx #3 pushing rolling_spent > 150k (140k + 20k = 160k > 150k)
        outs3 = (
            TxOutputSpec(_valid_regtest_bech32(0x66), 20_000, is_change=False),
            TxOutputSpec(_valid_regtest_bech32(0x77), 4_978_000, is_change=True),
        )
        ok3, _, rsn3 = domb.evaluate_intent(
            tx=replace(draft2, request_id="req-3", nonce=3, outputs=outs3),
            intent_id="int-3",
            wallet_id=wallet_id,
            issued_at_ms=NOW + 600,
            expires_at_ms=NOW + 60_000,
            intent=IntentRecord(
                "req-3",
                outs3[0].address,
                20_000,
                2_000,
                (outs3[1].address,),
                2,
                2,
                True,
                NOW + 700,
            ),
            policy_epoch=1,
        )
        assert not ok3 and rsn3 == "DAILY_VELOCITY_LIMIT_EXCEEDED"

        # Kill 2nd witness daemon -> 1-of-3 healthy witness cannot reach 2-of-3 quorum -> fail closed!
        wd2.witness_path.write_bytes(b"corrupt-w2")
        dec_fail = gov.evaluate(
            replace(signed2, request_id="req-fail", nonce=3),
            auth2,
            current_time_ms=NOW + 800,
        )
        assert not dec_fail.execution_authorized


@pytest.mark.skipif(
    not (_has_pqc_openssl() and _has_node_and_rust() and _has_secp256k1_backend()),
    reason="Requires OpenSSL >= 3.5 CLI, Node.js, Rust verifier binary, and secp256k1 backend",
)
def test_cross_domain_policy_transition_and_t1_remediation_watermark_floors(tmp_path: Path):
    wallet_id = "kappa2-governance-wallet"
    with contextlib.ExitStack() as stack:
        sock_tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="k2g-"))
        wd1 = stack.enter_context(
            ProcessWitnessDaemon.start(
                socket_path=Path(sock_tmp) / "w1.sock",
                witness_path=tmp_path / "w1" / "cp.json",
                integrity_key=b"gov-w1-key-32-bytes-000000000001",
            )
        )
        wd2 = stack.enter_context(
            ProcessWitnessDaemon.start(
                socket_path=Path(sock_tmp) / "w2.sock",
                witness_path=tmp_path / "w2" / "cp.json",
                integrity_key=b"gov-w2-key-32-bytes-000000000002",
            )
        )
        wd3 = stack.enter_context(
            ProcessWitnessDaemon.start(
                socket_path=Path(sock_tmp) / "w3.sock",
                witness_path=tmp_path / "w3" / "cp.json",
                integrity_key=b"gov-w3-key-32-bytes-000000000003",
            )
        )
        domb = stack.enter_context(
            DomainBProcessHandle.start(
                socket_path=Path(sock_tmp) / "domb.sock",
                state_dir=tmp_path / "domb_state",
                wallet_id=wallet_id,
            )
        )
        btc_priv = PQKeyPair(PQSignatureAlgorithm.ML_DSA_65)
        ec_pub, sign_ec = _gen_secp256k1_signer()
        pq_pub = btc_priv.public_key_bytes.hex()

        r1 = AsymmetricIntentApprover.generate("rec-1", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
        r2 = AsymmetricIntentApprover.generate("rec-2", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
        pol = create_kappa2_hardened_policy(
            enrolled_pq_pubkeys=(pq_pub,),
            enrolled_classical_pubkeys=(ec_pub,),
            daily_velocity_limit_sats=150_000,
        )
        state_dir = tmp_path / "dom_a_state"
        auth_sec = b"kappa2-gov-auth-secret-32-bytes!"
        int_key = b"kappa2-gov-int-key-32-bytes-0001"
        qw = QuorumContinuityWitness((wd1.client(), wd2.client(), wd3.client()), min_quorum=2)
        gov = create_phase5c_governor(
            state_dir,
            wallet_id=wallet_id,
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

        # 1. Execute one nominal tx (nonce=1, spent=100_000)
        ins = (TxInputSpec("cc" * 32, 0, 5_000_000, ScriptType.P2WPKH_UNEXPOSED, ec_pub, ADDR_IN_1),)
        outs = (
            TxOutputSpec(ADDR_DST_1, 100_000, is_change=False),
            TxOutputSpec(ADDR_CHG_1, 4_898_000, is_change=True),
        )
        irec = IntentRecord(
            "req-g1",
            ADDR_DST_1,
            100_000,
            2_000,
            (ADDR_CHG_1,),
            2,
            2,
            True,
            NOW,
            compute_inputs_commitment_hex(ins),
            compute_outputs_commitment_hex(outs),
        )
        draft = WalletCandidateTx(
            "req-g1",
            NetworkMode.REGTEST,
            WalletActionKind.SPEND,
            ins,
            outs,
            2_000,
            200,
            1,
            NOW - 100,
            2,
            ec_pub,
            "00",
            "ML-DSA-65",
            pq_pub,
            "00",
        )
        ok_b, auth, _ = domb.evaluate_intent(
            tx=draft,
            intent_id="int-g1",
            wallet_id=wallet_id,
            issued_at_ms=NOW - 50,
            expires_at_ms=NOW + 60_000,
            intent=irec,
            policy_epoch=1,
        )
        assert ok_b and auth is not None
        msg = compute_governed_signing_message(draft, auth, policy_epoch=1, require_hybrid_binding=True)
        signed = replace(
            draft,
            classical_signature_hex=sign_ec(msg).hex(),
            pq_signature_hex=btc_priv.sign(msg).hex(),
        )
        assert gov.evaluate(signed, auth, current_time_ms=NOW).execution_authorized

        # 2. Compromised R ALONE attempts to rotate/add intent approver WITHOUT Domain B co-auth -> DENIED!
        rogue_app = AsymmetricIntentApprover.generate("rogue-i", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
        unilateral_req = PolicyTransitionRequest(
            transition_id="tr-rogue-1",
            wallet_id=wallet_id,
            expected_state_seq=gov.status().state_seq,
            expected_policy_epoch=1,
            target_policy_epoch=2,
            add_intent_approvers=(rogue_app.public_descriptor(),),
            issued_at_ms=NOW,
            expires_at_ms=NOW + 60_000,
        )
        r_only_auth = assemble_policy_transition(request=unilateral_req, recovery_approvers=(r1, r2))
        denied_pol = gov.transition_policy(r_only_auth, current_time_ms=NOW + 10)
        assert not denied_pol.transitioned
        assert denied_pol.detail.startswith("CROSS_DOMAIN_INTENT_COAUTH_REQUIRED")

        # 3. Attempt to disable kappa2 locks fails in BOTH Node Domain B and Python
        downgrade_req = PolicyTransitionRequest(
            transition_id="tr-downgrade",
            wallet_id=wallet_id,
            expected_state_seq=gov.status().state_seq,
            expected_policy_epoch=1,
            target_policy_epoch=2,
            new_policy=replace(pol, require_cross_domain_policy_transition=False),
            issued_at_ms=NOW,
            expires_at_ms=NOW + 60_000,
        )
        ok_co_dg, _, rsn_dg = domb.request_policy_coauth(downgrade_req, commit_epoch=False)
        assert not ok_co_dg and rsn_dg == "DOMAIN_B_REFUSES_POLICY_DOWNGRADE"
        # Even if adversary somehow obtained Python intent approver co-sigs outside Node, Python refuses too!
        local_i1 = AsymmetricIntentApprover.generate("li1", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
        forged_dg = assemble_cross_domain_policy_transition(
            request=downgrade_req,
            recovery_approvers=(r1, r2),
            intent_approvers=(local_i1,),
        )
        assert not gov.transition_policy(forged_dg, current_time_ms=NOW + 20).transitioned

        # 4. Corrupt primary state_dir AND trigger T=1 integrity fault!
        (state_dir / "wallet_state.json").write_bytes(b"corrupt-primary-state")
        reopened = open_phase5c_governor(
            state_dir,
            wallet_id=wallet_id,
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
        st_fault = reopened.status()
        assert st_fault.integrity_compromised and st_fault.containment_active

        # 4a. R ALONE attempting T=1 remediation without Domain B co-auth fails closed
        rem_req = assemble_quorum_recovery(
            recovery_id="rem-k2-1",
            wallet_id=wallet_id,
            recovery_nonce=1,
            containment_reason=st_fault.containment_reason,
            expected_state_seq=st_fault.state_seq,
            expected_containment_epoch=st_fault.containment_epoch,
            expected_policy_epoch=st_fault.policy_epoch,
            approvers=(r1, r2),
            issued_at_ms=NOW,
            expires_at_ms=NOW + 60_000,
            acknowledge_integrity_fault=True,
        )
        unilateral_rem = reopened.remediate_integrity_with_quorum(rem_req, current_time_ms=NOW + 100)
        assert unilateral_rem.integrity_compromised and unilateral_rem.reason.startswith(
            "CROSS_DOMAIN_REMEDIATION_COAUTH_FAILED"
        )

        # 4b. Domain B refuses watermark regression floor=0 when Domain B observed last_nonce=1 & spent=100k
        ok_bad_flr, _, _, _, bad_flr_rsn = domb.request_remediation_coauth(
            rem_req, min_last_tx_nonce_floor=0, min_rolling_spent_sats_floor=0
        )
        assert not ok_bad_flr and bad_flr_rsn == "DOMAIN_B_REFUSES_WATERMARK_REGRESSION"

        # 4c. Valid R + Domain B co-auth remediation clears T=1->0, keeps K=1, preserves nonce=1 & spent=100k!
        ok_co_rem, co_sigs_rem, fl_nonce, fl_spent, _ = domb.request_remediation_coauth(rem_req)
        assert ok_co_rem and fl_nonce == 1 and fl_spent == 100_000
        good_rem = reopened.remediate_integrity_with_quorum(
            rem_req,
            current_time_ms=NOW + 200,
            co_auth_signatures=co_sigs_rem,
            min_last_tx_nonce_floor=fl_nonce,
            min_rolling_spent_sats_floor=fl_spent,
        )
        assert not good_rem.integrity_compromised and good_rem.containment_active
        post_rem = reopened.status()
        assert post_rem.last_tx_nonce == 1 and post_rem.rolling_spent_sats == 100_000

        # 5. Phase 2 recovery + valid cross-domain policy rotation (R + Node Domain B co-auth)
        rec_p2 = assemble_quorum_recovery(
            recovery_id="rec-k2-2",
            wallet_id=wallet_id,
            recovery_nonce=2,
            containment_reason=post_rem.containment_reason,
            expected_state_seq=post_rem.state_seq,
            expected_containment_epoch=post_rem.containment_epoch,
            expected_policy_epoch=post_rem.policy_epoch,
            approvers=(r1, r2),
            issued_at_ms=NOW,
            expires_at_ms=NOW + 60_000,
            acknowledge_integrity_fault=False,
        )
        p2_dec = reopened.recover_with_quorum(rec_p2, current_time_ms=NOW + 300)
        assert p2_dec.recovered and not p2_dec.containment_active

        # Cross-domain policy epoch rotation (post-remediation policy_epoch=2 -> 3)
        extra_app = AsymmetricIntentApprover.generate("extra-b", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
        st_clean = reopened.status()
        rot_req = PolicyTransitionRequest(
            transition_id="tr-valid-1",
            wallet_id=wallet_id,
            expected_state_seq=st_clean.state_seq,
            expected_policy_epoch=st_clean.policy_epoch,
            target_policy_epoch=st_clean.policy_epoch + 1,
            add_intent_approvers=(extra_app.public_descriptor(),),
            issued_at_ms=NOW,
            expires_at_ms=NOW + 60_000,
        )
        ok_rot_b, b_co_sigs, _ = domb.request_policy_coauth(rot_req, commit_epoch=True)
        assert ok_rot_b
        r_auth = assemble_policy_transition(request=rot_req, recovery_approvers=(r1, r2))
        joint_auth = replace(r_auth, intent_co_signatures=b_co_sigs)
        rot_dec = reopened.transition_policy(joint_auth, current_time_ms=NOW + 400)
        assert rot_dec.transitioned and rot_dec.policy_epoch == st_clean.policy_epoch + 1
        assert extra_app.approver_id in reopened.status().active_intent_approver_ids


@pytest.mark.skipif(
    not (_has_z3() and _has_mldsa() and _has_secp256k1_backend()),
    reason="Requires z3 binary, ML-DSA backend (cryptography >= 45 or OpenSSL >= 3.5), and secp256k1 backend",
)
def test_formal_z3_models_traces_and_regtest_2of2_multisig():
    from scripts import phase5f_verify_cfr, phase5f_implementation_trace, phase6_kappa2_verify

    assert phase5f_verify_cfr.run_verification()["all_expected"] is True
    k2 = phase6_kappa2_verify.run_verification()
    assert k2["all_passed"] is True and k2["safety_unsat_count"] == 5 and k2["liveness_sat_count"] == 2
    tr = phase5f_implementation_trace.run_trace()
    assert tr["all_matched"] is True and tr["steps_verified"] == 6

    if shutil.which("bitcoind") and shutil.which("bitcoin-cli"):
        from scripts import phase6_regtest_multisig_demo

        ms = phase6_regtest_multisig_demo.run_demo()
        assert ms["signer_a_alone_complete"] is False
        assert ms["signer_b_alone_complete"] is False
        assert ms["combined_2of2_complete"] is True
        assert ms["l1_testmempoolaccept_allowed"] is True
        assert ms["bitcoin_broadcast_performed"] is False
        assert ms["node_mempool_empty"] is True
        assert ms["temporary_state_removed"] is True


@pytest.mark.skipif(
    not (_has_secp256k1_backend() and _has_ed25519_verify_backend() and _has_node_and_rust()),
    reason="Requires secp256k1/Ed25519 backend, Node.js, and built Rust verifier binary",
)
def test_portable_cross_runtime_ed25519_rust_node_coauth(tmp_path: Path):
    """Portable end-to-end multi-process IPC + Rust + Node + Co-Auth + T=1 check (no OpenSSL 3.5 CLI required)."""
    wallet_id = "kappa2-portable-wallet"
    with contextlib.ExitStack() as stack:
        sock_tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="k2p-"))
        wd1 = stack.enter_context(
            ProcessWitnessDaemon.start(
                socket_path=Path(sock_tmp) / "w1.sock",
                witness_path=tmp_path / "w1" / "cp.json",
                integrity_key=b"port-w1-key-32-bytes-00000000001",
            )
        )
        wd2 = stack.enter_context(
            ProcessWitnessDaemon.start(
                socket_path=Path(sock_tmp) / "w2.sock",
                witness_path=tmp_path / "w2" / "cp.json",
                integrity_key=b"port-w2-key-32-bytes-00000000002",
            )
        )
        wd3 = stack.enter_context(
            ProcessWitnessDaemon.start(
                socket_path=Path(sock_tmp) / "w3.sock",
                witness_path=tmp_path / "w3" / "cp.json",
                integrity_key=b"port-w3-key-32-bytes-00000000003",
            )
        )
        sig_c = stack.enter_context(
            ProcessIsolatedSigner.start(
                socket_path=Path(sock_tmp) / "sig_c.sock",
                key_id="btc-port-c",
                algorithm="secp256k1-ECDSA-SHA256",
            )
        )
        assert isinstance(sig_c, SignerAdapterProtocol)
        att = sig_c.attestation_metadata()
        assert att["hardware_rooted"] is False and att["hsm_protocol_compatible"] is True

        pol = create_phase5_policy(
            require_pq_hybrid=False,
            min_policy_version=2,
            daily_velocity_limit_sats=150_000,
            require_pq_approvers=False,
            enforce_enrolled_pubkeys=True,
            enrolled_classical_pubkeys=(sig_c.pubkey_hex,),
            require_hybrid_binding=False,
            require_bound_inputs=True,
            require_explicit_eval_time=True,
            require_cross_domain_policy_transition=True,
            require_cross_domain_remediation=True,
        )
        domb = stack.enter_context(
            DomainBProcessHandle.start(
                socket_path=Path(sock_tmp) / "domb.sock",
                state_dir=tmp_path / "domb_state",
                wallet_id=wallet_id,
                policy=pol,
                approvers=(("node-b-1", "Ed25519"), ("node-b-2", "Ed25519")),
            )
        )

        r1 = AsymmetricIntentApprover.generate("rec-ed-1", algorithm=IntentApprovalAlgorithm.SECP256K1_ECDSA)
        r2 = AsymmetricIntentApprover.generate("rec-ed-2", algorithm=IntentApprovalAlgorithm.SECP256K1_ECDSA)
        state_dir = tmp_path / "dom_a_state"
        auth_sec = b"port-doma-auth-32-bytes-00000001"
        int_key = b"port-doma-int-32-bytes-000000001"
        qw = QuorumContinuityWitness((wd1.client(), wd2.client(), wd3.client()), min_quorum=2)
        gov = create_phase5c_governor(
            state_dir,
            wallet_id=wallet_id,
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

        ins1 = (TxInputSpec("ee" * 32, 0, 5_000_000, ScriptType.P2WPKH_UNEXPOSED, sig_c.pubkey_hex, ADDR_IN_1),)
        outs1 = (
            TxOutputSpec(ADDR_DST_1, 100_000, is_change=False),
            TxOutputSpec(ADDR_CHG_1, 4_898_000, is_change=True),
        )
        raw1 = _encode_p2wpkh_raw_tx(ins1, outs1)
        draft1 = WalletCandidateTx(
            "req-port-1",
            NetworkMode.REGTEST,
            WalletActionKind.SPEND,
            ins1,
            outs1,
            2_000,
            200,
            1,
            NOW - 100,
            2,
            sig_c.pubkey_hex,
            "00",
            "",
            "",
            "",
        )

        rogue_outs = (
            TxOutputSpec(ADDR_ROGUE, 100_000, is_change=False),
            TxOutputSpec(ADDR_CHG_1, 4_898_000, is_change=True),
        )
        rogue_intent = IntentRecord(
            "req-port-rogue",
            ADDR_ROGUE,
            100_000,
            2_000,
            (ADDR_CHG_1,),
            2,
            2,
            True,
            NOW,
            compute_inputs_commitment_hex(ins1),
            compute_outputs_commitment_hex(rogue_outs),
        )
        ok_rogue, _, rsn_rogue = domb.evaluate_intent(
            tx=replace(draft1, request_id="req-port-rogue", outputs=rogue_outs),
            intent_id="int-port-rogue",
            wallet_id=wallet_id,
            issued_at_ms=NOW - 50,
            expires_at_ms=NOW + 60_000,
            intent=rogue_intent,
            policy_epoch=1,
            raw_tx_hex=raw1,
        )
        assert not ok_rogue and rsn_rogue == "RAW_TX_OUTPUT_MISMATCH"

        irec1 = IntentRecord(
            "req-port-1",
            ADDR_DST_1,
            100_000,
            2_000,
            (ADDR_CHG_1,),
            2,
            2,
            True,
            NOW,
            compute_inputs_commitment_hex(ins1),
            compute_outputs_commitment_hex(outs1),
        )
        ok1, auth1, _ = domb.evaluate_intent(
            tx=draft1,
            intent_id="int-port-1",
            wallet_id=wallet_id,
            issued_at_ms=NOW - 50,
            expires_at_ms=NOW + 60_000,
            intent=irec1,
            policy_epoch=1,
            raw_tx_hex=raw1,
        )
        assert ok1 and auth1 is not None
        msg1 = compute_governed_signing_message(draft1, auth1, policy_epoch=1, require_hybrid_binding=False)
        signed1 = replace(draft1, classical_signature_hex=sig_c.sign_digest(msg1).hex())
        cr = CrossRuntimeVerifier().verify_unanimous(
            tx=signed1, auth_intent=auth1, signing_message=msg1, raw_tx_hex=raw1, policy=pol
        )
        assert cr.agreed and cr.python_ok and cr.rust_ok and cr.node_ok, cr.violations
        assert gov.evaluate(signed1, auth1, current_time_ms=NOW).execution_authorized

        # Unilateral R-only policy rotation denied; Node Domain B refuses downgrade
        rogue_app = AsymmetricIntentApprover.generate("rogue-ed", algorithm=IntentApprovalAlgorithm.SECP256K1_ECDSA)
        unilateral_req = PolicyTransitionRequest(
            transition_id="tr-port-rogue",
            wallet_id=wallet_id,
            expected_state_seq=gov.status().state_seq,
            expected_policy_epoch=1,
            target_policy_epoch=2,
            add_intent_approvers=(rogue_app.public_descriptor(),),
            issued_at_ms=NOW,
            expires_at_ms=NOW + 60_000,
        )
        r_only_auth = assemble_policy_transition(request=unilateral_req, recovery_approvers=(r1, r2))
        denied_pol = gov.transition_policy(r_only_auth, current_time_ms=NOW + 10)
        assert not denied_pol.transitioned and denied_pol.detail.startswith("CROSS_DOMAIN_INTENT_COAUTH_REQUIRED")

        downgrade_req = PolicyTransitionRequest(
            transition_id="tr-port-downgrade",
            wallet_id=wallet_id,
            expected_state_seq=gov.status().state_seq,
            expected_policy_epoch=1,
            target_policy_epoch=2,
            new_policy=replace(pol, require_cross_domain_policy_transition=False),
            issued_at_ms=NOW,
            expires_at_ms=NOW + 60_000,
        )
        ok_co_dg, _, rsn_dg = domb.request_policy_coauth(downgrade_req, commit_epoch=False)
        assert not ok_co_dg and rsn_dg == "DOMAIN_B_REFUSES_POLICY_DOWNGRADE"

        # Primary state corruption triggers T=1; unilateral R denied; watermark regression denied; R+B clears T=1
        (state_dir / "wallet_state.json").write_bytes(b"corrupt-primary-state")
        reopened = open_phase5c_governor(
            state_dir,
            wallet_id=wallet_id,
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
        st_fault = reopened.status()
        assert st_fault.integrity_compromised and st_fault.containment_active

        rem_req = assemble_quorum_recovery(
            recovery_id="rem-port-1",
            wallet_id=wallet_id,
            recovery_nonce=1,
            containment_reason=st_fault.containment_reason,
            expected_state_seq=st_fault.state_seq,
            expected_containment_epoch=st_fault.containment_epoch,
            expected_policy_epoch=st_fault.policy_epoch,
            approvers=(r1, r2),
            issued_at_ms=NOW,
            expires_at_ms=NOW + 60_000,
            acknowledge_integrity_fault=True,
        )
        unilateral_rem = reopened.remediate_integrity_with_quorum(rem_req, current_time_ms=NOW + 100)
        assert unilateral_rem.integrity_compromised and unilateral_rem.reason.startswith(
            "CROSS_DOMAIN_REMEDIATION_COAUTH_FAILED"
        )
        ok_bad_flr, _, _, _, bad_flr_rsn = domb.request_remediation_coauth(
            rem_req, min_last_tx_nonce_floor=0, min_rolling_spent_sats_floor=0
        )
        assert not ok_bad_flr and bad_flr_rsn == "DOMAIN_B_REFUSES_WATERMARK_REGRESSION"

        ok_co_rem, co_sigs_rem, fl_nonce, fl_spent, _ = domb.request_remediation_coauth(rem_req)
        assert ok_co_rem and fl_nonce == 1 and fl_spent == 100_000
        good_rem = reopened.remediate_integrity_with_quorum(
            rem_req,
            current_time_ms=NOW + 200,
            co_auth_signatures=co_sigs_rem,
            min_last_tx_nonce_floor=fl_nonce,
            min_rolling_spent_sats_floor=fl_spent,
        )
        assert not good_rem.integrity_compromised and good_rem.containment_active
        post_rem = reopened.status()
        assert post_rem.last_tx_nonce == 1 and post_rem.rolling_spent_sats == 100_000

        # Phase 2 recovery + valid R + Node Domain B policy rotation
        rec_p2 = assemble_quorum_recovery(
            recovery_id="rec-port-2",
            wallet_id=wallet_id,
            recovery_nonce=2,
            containment_reason=post_rem.containment_reason,
            expected_state_seq=post_rem.state_seq,
            expected_containment_epoch=post_rem.containment_epoch,
            expected_policy_epoch=post_rem.policy_epoch,
            approvers=(r1, r2),
            issued_at_ms=NOW,
            expires_at_ms=NOW + 60_000,
            acknowledge_integrity_fault=False,
        )
        p2_dec = reopened.recover_with_quorum(rec_p2, current_time_ms=NOW + 300)
        assert p2_dec.recovered and not p2_dec.containment_active

        extra_app = AsymmetricIntentApprover.generate("extra-ed-b", algorithm=IntentApprovalAlgorithm.SECP256K1_ECDSA)
        st_clean = reopened.status()
        rot_req = PolicyTransitionRequest(
            transition_id="tr-port-valid",
            wallet_id=wallet_id,
            expected_state_seq=st_clean.state_seq,
            expected_policy_epoch=st_clean.policy_epoch,
            target_policy_epoch=st_clean.policy_epoch + 1,
            add_intent_approvers=(extra_app.public_descriptor(),),
            issued_at_ms=NOW,
            expires_at_ms=NOW + 60_000,
        )
        ok_rot_b, b_co_sigs, _ = domb.request_policy_coauth(rot_req, commit_epoch=True)
        assert ok_rot_b
        r_auth = assemble_policy_transition(request=rot_req, recovery_approvers=(r1, r2))
        joint_auth = replace(r_auth, intent_co_signatures=b_co_sigs)
        rot_dec = reopened.transition_policy(joint_auth, current_time_ms=NOW + 400)
        assert rot_dec.transitioned and rot_dec.policy_epoch == st_clean.policy_epoch + 1
        assert extra_app.approver_id in reopened.status().active_intent_approver_ids
