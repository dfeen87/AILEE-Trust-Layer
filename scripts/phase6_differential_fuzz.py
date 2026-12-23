"""Deterministic cross-runtime differential fuzzer for Python, pure Rust, and Node.js (v10.6.1).

Exercises randomized SegWit raw transactions (P2WPKH/P2WSH/P2TR Bech32 & Bech32m),
BIP-174 base64 PSBTs with witness_utxo records, Unicode/ASCII canonical JSON serialization,
cryptographic signatures (secp256k1 + Ed25519), and 12 adversarial mutation classes across:
  1. Python canonical/signature/conservation verification
  2. Pure Rust `ailee_commitment_check --batch`
  3. Node.js `domain_b_approver_daemon.mjs --verify-only --batch`
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import shutil
import struct
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ailee.domains.wallet_governance.contracts import (
    NetworkMode,
    ScriptType,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    compute_inputs_commitment_hex,
    compute_outputs_commitment_hex,
)
from ailee.domains.wallet_governance.domain_separation_ipc import (
    NODE_DAEMON_SCRIPT,
    _tx_to_json,
    find_rust_verifier_binary,
)
from ailee.domains.wallet_governance.layers import Secp256k1EcdsaVerifier
from ailee.domains.wallet_governance.trust_separation import (
    AsymmetricIntentApprover,
    IntentApprovalAlgorithm,
    IntentRecord,
    _verify_asymmetric_signature,
    quorum_intent_commitment_bytes,
)

_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_BECH32_GEN = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)

MUTATION_FAMILIES: Tuple[str, ...] = (
    "satoshi_conservation_tamper",
    "expected_tx_commitment_tamper",
    "expected_inputs_digest_tamper",
    "expected_outputs_digest_tamper",
    "expected_intent_digest_tamper",
    "secp256k1_sig_bitflip",
    "ed25519_sig_bitflip",
    "raw_tx_output_amount_tamper",
    "raw_tx_output_address_tamper",
    "psbt_witness_utxo_tamper",
    "malformed_binary_or_hex_truncation",
    "unsafe_int_overflow_gt_2p53",
)

ALL_RUNTIME_FAMILIES = frozenset(
    {
        "satoshi_conservation_tamper",
        "expected_tx_commitment_tamper",
        "expected_inputs_digest_tamper",
        "expected_outputs_digest_tamper",
        "expected_intent_digest_tamper",
    }
)

SIGNATURE_FAMILIES = frozenset(
    {
        "secp256k1_sig_bitflip",
        "ed25519_sig_bitflip",
    }
)


def _polymod(vals: Sequence[int]) -> int:
    chk = 1
    for v in vals:
        top = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ v
        for i in range(5):
            if (top >> i) & 1:
                chk ^= _BECH32_GEN[i]
    return chk


def _encode_segwit_address(hrp: str, witver: int, program: bytes) -> str:
    acc, bits, words = 0, 0, [witver]
    for b in program:
        acc = (acc << 8) | b
        bits += 8
        while bits >= 5:
            bits -= 5
            words.append((acc >> bits) & 31)
    if bits:
        words.append((acc << (5 - bits)) & 31)
    hrp_exp = [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp]
    spec_const = 1 if witver == 0 else 0x2BC830A3
    pm = _polymod(hrp_exp + words + [0, 0, 0, 0, 0, 0]) ^ spec_const
    checksum = [(pm >> (5 * (5 - i))) & 31 for i in range(6)]
    return f"{hrp}1" + "".join(_CHARSET[d] for d in words + checksum)


def _decode_segwit_spk(addr: str) -> bytes:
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
    prog = bytes(out)
    op = b"\x00" if ver == 0 else bytes([0x50 + ver])
    return op + bytes([len(prog)]) + prog


def _encode_varint(n: int) -> bytes:
    if n < 0xFD:
        return bytes([n])
    if n <= 0xFFFF:
        return b"\xfd" + struct.pack("<H", n)
    if n <= 0xFFFFFFFF:
        return b"\xfe" + struct.pack("<I", n)
    return b"\xff" + struct.pack("<Q", n)


def _encode_raw_tx(
    inputs: Sequence[TxInputSpec],
    outputs: Sequence[TxOutputSpec],
    *,
    segwit: bool = True,
) -> bytes:
    parts: List[bytes] = [struct.pack("<I", 2)]
    if segwit:
        parts.append(b"\x00\x01")
    parts.append(_encode_varint(len(inputs)))
    for inp in inputs:
        parts.append(bytes.fromhex(inp.txid)[::-1])
        parts.append(struct.pack("<I", inp.vout))
        parts.append(b"\x00")
        parts.append(struct.pack("<I", 0xFFFFFFFD))
    parts.append(_encode_varint(len(outputs)))
    for out in outputs:
        spk = _decode_segwit_spk(out.address)
        parts.append(struct.pack("<Q", out.amount_sats))
        parts.append(_encode_varint(len(spk)) + spk)
    if segwit:
        for _ in inputs:
            parts.append(b"\x02\x01\xaa\x01\xbb")
    parts.append(struct.pack("<I", 0))
    return b"".join(parts)


def _encode_psbt_base64(
    inputs: Sequence[TxInputSpec],
    outputs: Sequence[TxOutputSpec],
    *,
    witness_amounts_override: Optional[Sequence[int]] = None,
) -> str:
    unsigned_tx = _encode_raw_tx(inputs, outputs, segwit=False)
    parts: List[bytes] = [b"psbt\xff"]
    # Global unsigned tx: key=0x00
    parts.append(_encode_varint(1) + b"\x00" + _encode_varint(len(unsigned_tx)) + unsigned_tx)
    parts.append(b"\x00")  # global separator
    for idx, inp in enumerate(inputs):
        spk = _decode_segwit_spk(inp.address)
        amt = witness_amounts_override[idx] if witness_amounts_override else inp.amount_sats
        utxo = struct.pack("<Q", amt) + _encode_varint(len(spk)) + spk
        parts.append(_encode_varint(1) + b"\x01" + _encode_varint(len(utxo)) + utxo)
        parts.append(b"\x00")  # per-input separator
    # BIP-174 requires one map for every unsigned transaction output,
    # even when there are no output metadata key/value entries.
    for _ in outputs:
        parts.append(b"\x00")
    return base64.b64encode(b"".join(parts)).decode("ascii")


def _gen_secp256k1_signer() -> Tuple[str, Callable[[bytes], bytes]]:
    try:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        priv = ec.generate_private_key(ec.SECP256K1())
        pub_hex = (
            priv.public_key()
            .public_bytes(serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint)
            .hex()
        )
        return pub_hex, lambda msg: bytes(priv.sign(msg, ec.ECDSA(hashes.SHA256())))
    except ImportError:
        import ecdsa  # type: ignore[import-untyped]

        sk = ecdsa.SigningKey.generate(curve=ecdsa.SECP256k1)
        pub_hex = sk.verifying_key.to_string("compressed").hex()
        return pub_hex, lambda msg: bytes(
            sk.sign_deterministic(msg, hashfunc=hashlib.sha256, sigencode=ecdsa.util.sigencode_der)
        )


def _rand_segwit_address(rng: random.Random) -> str:
    mode = rng.choice(("p2wpkh", "p2wsh", "p2tr"))
    if mode == "p2wpkh":
        return _encode_segwit_address("bcrt", 0, rng.randbytes(20))
    if mode == "p2wsh":
        return _encode_segwit_address("bcrt", 0, rng.randbytes(32))
    return _encode_segwit_address("bcrt", 1, rng.randbytes(32))


def _flip_hex_char(hex_str: str, rng: random.Random) -> str:
    idx = rng.randrange(len(hex_str))
    ch = hex_str[idx].lower()
    repl = "0" if ch != "0" else "f"
    return hex_str[:idx] + repl + hex_str[idx + 1 :]


def _python_verify_case(
    req: Dict[str, Any],
    secp_verifier: Secp256k1EcdsaVerifier,
) -> Tuple[bool, Optional[str], Optional[str], Optional[str], List[str]]:
    violations: List[str] = []
    tx_d = req["tx"]
    try:
        tx_obj = WalletCandidateTx(
            request_id=str(tx_d["request_id"]),
            network=NetworkMode(str(tx_d["network"])),
            action_kind=WalletActionKind(str(tx_d["action_kind"])),
            inputs=tuple(
                TxInputSpec(
                    txid=str(i["txid"]),
                    vout=int(i["vout"]),
                    amount_sats=int(i["amount_sats"]),
                    script_type=ScriptType(str(i["script_type"])),
                    pubkey_hex=str(i["pubkey_hex"]),
                    address=str(i["address"]),
                    already_exposed_on_chain=bool(i.get("already_exposed_on_chain", False)),
                )
                for i in tx_d["inputs"]
            ),
            outputs=tuple(
                TxOutputSpec(
                    address=str(o["address"]),
                    amount_sats=int(o["amount_sats"]),
                    is_change=bool(o["is_change"]),
                    script_type=ScriptType(str(o["script_type"])),
                )
                for o in tx_d["outputs"]
            ),
            fee_sats=int(tx_d["fee_sats"]),
            tx_vbytes=int(tx_d["tx_vbytes"]),
            nonce=int(tx_d["nonce"]),
            created_at_ms=int(tx_d["created_at_ms"]),
            policy_version_claimed=int(tx_d["policy_version_claimed"]),
            classical_pubkey_hex=str(tx_d.get("classical_pubkey_hex", "")),
            classical_signature_hex="00",
        )
        tx_hex = tx_obj.canonical_message_bytes().hex()
        in_hex = compute_inputs_commitment_hex(tx_obj.inputs)
        out_hex = compute_outputs_commitment_hex(tx_obj.outputs)
    except Exception as exc:
        return False, None, None, None, [f"py:tx_error:{exc}"]

    total_in = sum(i.amount_sats for i in tx_obj.inputs)
    total_out = sum(o.amount_sats for o in tx_obj.outputs)
    if total_in - total_out != tx_obj.fee_sats:
        violations.append("py:satoshi_conservation_mismatch")

    exp = req.get("expected") or {}
    if exp.get("tx_commitment_hex") and exp["tx_commitment_hex"].strip().lower() != tx_hex:
        violations.append("py:expected_tx_commitment_mismatch")
    if exp.get("inputs_digest_hex") and exp["inputs_digest_hex"].strip().lower() != in_hex:
        violations.append("py:expected_inputs_digest_mismatch")
    if exp.get("outputs_digest_hex") and exp["outputs_digest_hex"].strip().lower() != out_hex:
        violations.append("py:expected_outputs_digest_mismatch")

    env = req.get("intent_envelope")
    if env is not None:
        ir = env["intent"]
        irec = IntentRecord(
            request_id=str(ir["request_id"]),
            expected_recipient_address=str(ir["expected_recipient_address"]),
            expected_spend_sats=int(ir["expected_spend_sats"]),
            max_fee_sats=int(ir["max_fee_sats"]),
            owned_change_addresses=tuple(ir["owned_change_addresses"]),
            required_quorum_approvals=int(ir["required_quorum_approvals"]),
            obtained_quorum_approvals=1,
            environment_attested_clean=bool(ir["environment_attested_clean"]),
            current_time_ms=int(ir["current_time_ms"]),
            expected_inputs_digest=ir.get("expected_inputs_digest"),
            expected_outputs_digest=ir.get("expected_outputs_digest"),
        )
        cbytes = quorum_intent_commitment_bytes(
            intent_id=str(env["intent_id"]),
            wallet_id=str(env["wallet_id"]),
            network=tx_obj.network,
            action_kind=tx_obj.action_kind,
            issued_at_ms=int(env["issued_at_ms"]),
            expires_at_ms=int(env["expires_at_ms"]),
            intent=irec,
            policy_epoch=env.get("policy_epoch"),
        )
        int_dig = hashlib.sha256(cbytes).hexdigest()
        if exp.get("intent_digest_hex") and exp["intent_digest_hex"].strip().lower() != int_dig:
            violations.append("py:expected_intent_digest_mismatch")
        for s in req.get("intent_signatures") or ():
            if not _verify_asymmetric_signature(
                IntentApprovalAlgorithm(s["algorithm"]), s["pubkey_hex"], cbytes, s["signature_hex"]
            ):
                violations.append(f"py:invalid_intent_sig:{s['approver_id']}")

    if req.get("signing_message_hex") and req.get("tx_signatures"):
        msg_bytes = bytes.fromhex(req["signing_message_hex"])
        for ts in req["tx_signatures"]:
            if ts["algorithm"] == "secp256k1-ECDSA-SHA256":
                if not secp_verifier.verify(msg_bytes, ts["pubkey_hex"], ts["signature_hex"]):
                    violations.append("py:invalid_classical_tx_sig")

    return len(violations) == 0, tx_hex, in_hex, out_hex, violations


def _build_valid_case(
    idx: int,
    rng: random.Random,
    secp_pub: str,
    sign_secp: Callable[[bytes], bytes],
    ed_app: AsymmetricIntentApprover,
) -> Dict[str, Any]:
    now_ms = 1_800_400_000_000 + idx * 1_000
    n_in = rng.randint(1, 4)
    n_chg = rng.randint(0, 3)
    inputs: List[TxInputSpec] = []
    for v in range(n_in):
        amt = rng.randint(50_000, 5_000_000)
        in_addr = _encode_segwit_address("bcrt", 0, rng.randbytes(20))
        inputs.append(
            TxInputSpec(
                txid=rng.randbytes(32).hex(),
                vout=v,
                amount_sats=amt,
                script_type=ScriptType.P2WPKH_UNEXPOSED,
                pubkey_hex=secp_pub,
                address=in_addr,
            )
        )
    total_in = sum(i.amount_sats for i in inputs)
    fee = rng.randint(500, min(20_000, total_in // 10))
    spend_amt = rng.randint(5_000, (total_in - fee) // 2)
    rem = total_in - fee - spend_amt
    dst_addr = _rand_segwit_address(rng)
    outputs: List[TxOutputSpec] = [TxOutputSpec(dst_addr, spend_amt, is_change=False)]
    owned_change: List[str] = []
    if rem > 0 and n_chg == 0:
        outputs[0] = TxOutputSpec(dst_addr, spend_amt + rem, is_change=False)
        spend_amt += rem
    elif rem > 0:
        for c_idx in range(n_chg):
            chg_amt = rem if c_idx == n_chg - 1 else rng.randint(1_000, rem - (n_chg - 1 - c_idx) * 1_000)
            rem -= chg_amt
            c_addr = _rand_segwit_address(rng)
            owned_change.append(c_addr)
            outputs.append(TxOutputSpec(c_addr, chg_amt, is_change=True))

    req_suffix = rng.choice(
        [
            "ascii",
            'q"uote\\sl',
            "utf8-\u00e9-\u03a9",
            "astral-\U0001f680",
        ]
    )
    request_id = f"fuzz-{idx}-{req_suffix}"
    tx_obj = WalletCandidateTx(
        request_id=request_id,
        network=NetworkMode.REGTEST,
        action_kind=WalletActionKind.SPEND,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        fee_sats=fee,
        tx_vbytes=140 + n_in * 68 + len(outputs) * 34,
        nonce=idx + 1,
        created_at_ms=now_ms - 100,
        policy_version_claimed=2,
        classical_pubkey_hex=secp_pub,
        classical_signature_hex="00",
    )
    in_dig = compute_inputs_commitment_hex(tx_obj.inputs)
    out_dig = compute_outputs_commitment_hex(tx_obj.outputs)
    tx_commit = tx_obj.canonical_message_bytes()
    irec = IntentRecord(
        request_id=request_id,
        expected_recipient_address=dst_addr,
        expected_spend_sats=spend_amt,
        max_fee_sats=fee + 500,
        owned_change_addresses=tuple(owned_change),
        required_quorum_approvals=1,
        obtained_quorum_approvals=1,
        environment_attested_clean=True,
        current_time_ms=now_ms,
        expected_inputs_digest=in_dig,
        expected_outputs_digest=out_dig,
    )
    intent_id = f"int-{idx}"
    wallet_id = "fuzz-wallet"
    issued = now_ms - 50
    expires = now_ms + 60_000
    cbytes = quorum_intent_commitment_bytes(
        intent_id=intent_id,
        wallet_id=wallet_id,
        network=NetworkMode.REGTEST,
        action_kind=WalletActionKind.SPEND,
        issued_at_ms=issued,
        expires_at_ms=expires,
        intent=irec,
        policy_epoch=1,
    )
    ed_sig = ed_app.sign_commitment(cbytes)
    int_dig = hashlib.sha256(cbytes).hexdigest()
    tx_sig_hex = sign_secp(tx_commit).hex()

    use_psbt = (idx % 2) == 1
    raw_hex: Optional[str] = None
    psbt_b64: Optional[str] = None
    if use_psbt:
        psbt_b64 = _encode_psbt_base64(inputs, outputs)
    else:
        raw_hex = _encode_raw_tx(inputs, outputs, segwit=True).hex()

    payload = {
        "tx": _tx_to_json(tx_obj),
        "intent_envelope": {
            "intent_id": intent_id,
            "wallet_id": wallet_id,
            "issued_at_ms": issued,
            "expires_at_ms": expires,
            "policy_epoch": 1,
            "intent": {
                "request_id": request_id,
                "expected_recipient_address": dst_addr,
                "expected_spend_sats": spend_amt,
                "max_fee_sats": fee + 500,
                "owned_change_addresses": owned_change,
                "required_quorum_approvals": 1,
                "environment_attested_clean": True,
                "current_time_ms": now_ms,
                "expected_inputs_digest": in_dig,
                "expected_outputs_digest": out_dig,
            },
        },
        "intent_signatures": [
            {
                "approver_id": ed_sig.approver_id,
                "algorithm": ed_sig.algorithm.value,
                "pubkey_hex": ed_sig.pubkey_hex,
                "signature_hex": ed_sig.signature_hex,
            }
        ],
        "tx_signatures": [
            {
                "label": "classical",
                "algorithm": "secp256k1-ECDSA-SHA256",
                "pubkey_hex": secp_pub,
                "signature_hex": tx_sig_hex,
            }
        ],
        "signing_message_hex": tx_commit.hex(),
        "require_hybrid_binding": False,
        "raw_tx_hex": raw_hex,
        "psbt_base64": psbt_b64,
        "policy_bounds": {
            "prev_nonce": idx,
            "rolling_spent_sats": 0,
            "max_spend_sats": 50_000_000_000,
            "daily_velocity_limit_sats": 50_000_000_000,
            "max_fee_sats": 100_000,
            "max_fee_rate_sat_vb": 500.0,
            "require_hybrid_binding": False,
        },
        "expected": {
            "tx_commitment_hex": tx_commit.hex(),
            "inputs_digest_hex": in_dig,
            "outputs_digest_hex": out_dig,
            "intent_commitment_hex": cbytes.hex(),
            "intent_digest_hex": int_dig,
            "hybrid_signing_message_hex": None,
        },
    }
    return payload


def _mutate_case(
    base_case: Dict[str, Any],
    family: str,
    rng: random.Random,
    raw_inputs: Sequence[TxInputSpec],
    raw_outputs: Sequence[TxOutputSpec],
) -> Dict[str, Any]:
    case = json.loads(json.dumps(base_case))
    if family == "satoshi_conservation_tamper":
        case["tx"]["fee_sats"] = int(case["tx"]["fee_sats"]) + 1
    elif family == "expected_tx_commitment_tamper":
        case["expected"]["tx_commitment_hex"] = _flip_hex_char(case["expected"]["tx_commitment_hex"], rng)
    elif family == "expected_inputs_digest_tamper":
        case["expected"]["inputs_digest_hex"] = _flip_hex_char(case["expected"]["inputs_digest_hex"], rng)
    elif family == "expected_outputs_digest_tamper":
        case["expected"]["outputs_digest_hex"] = _flip_hex_char(case["expected"]["outputs_digest_hex"], rng)
    elif family == "expected_intent_digest_tamper":
        case["expected"]["intent_digest_hex"] = _flip_hex_char(case["expected"]["intent_digest_hex"], rng)
    elif family == "secp256k1_sig_bitflip":
        case["tx_signatures"][0]["signature_hex"] = _flip_hex_char(case["tx_signatures"][0]["signature_hex"], rng)
    elif family == "ed25519_sig_bitflip":
        case["intent_signatures"][0]["signature_hex"] = _flip_hex_char(
            case["intent_signatures"][0]["signature_hex"], rng
        )
    elif family == "raw_tx_output_amount_tamper":
        bad_outs = [replace(raw_outputs[0], amount_sats=raw_outputs[0].amount_sats + 1), *raw_outputs[1:]]
        if case["raw_tx_hex"] is not None:
            case["raw_tx_hex"] = _encode_raw_tx(raw_inputs, bad_outs, segwit=True).hex()
        else:
            case["psbt_base64"] = _encode_psbt_base64(raw_inputs, bad_outs)
    elif family == "raw_tx_output_address_tamper":
        rogue_addr = _rand_segwit_address(rng)
        bad_outs = [replace(raw_outputs[0], address=rogue_addr), *raw_outputs[1:]]
        if case["raw_tx_hex"] is not None:
            case["raw_tx_hex"] = _encode_raw_tx(raw_inputs, bad_outs, segwit=True).hex()
        else:
            case["psbt_base64"] = _encode_psbt_base64(raw_inputs, bad_outs)
    elif family == "psbt_witness_utxo_tamper":
        bad_amts = [raw_inputs[0].amount_sats + 17, *[i.amount_sats for i in raw_inputs[1:]]]
        case["raw_tx_hex"] = None
        case["psbt_base64"] = _encode_psbt_base64(raw_inputs, raw_outputs, witness_amounts_override=bad_amts)
    elif family == "malformed_binary_or_hex_truncation":
        variant = rng.randrange(4)
        if variant == 0:
            case["psbt_base64"] = None
            case["raw_tx_hex"] = _encode_raw_tx(raw_inputs, raw_outputs, segwit=True).hex() + "zz"
        elif variant == 1:
            raw = _encode_raw_tx(raw_inputs, raw_outputs, segwit=True).hex()
            case["psbt_base64"] = None
            case["raw_tx_hex"] = raw[:-3]
        elif variant == 2:
            raw_b = bytearray(base64.b64decode(_encode_psbt_base64(raw_inputs, raw_outputs)))
            raw_b[0] ^= 0x01
            case["raw_tx_hex"] = None
            case["psbt_base64"] = base64.b64encode(bytes(raw_b)).decode("ascii")
        else:
            # Non-standard witness program length (19 bytes)
            bad_raw = _encode_raw_tx(raw_inputs, raw_outputs, segwit=True)[:-6]
            case["psbt_base64"] = None
            case["raw_tx_hex"] = bad_raw.hex()
    elif family == "unsafe_int_overflow_gt_2p53":
        big_in = (1 << 53) + 123
        if rng.randrange(2) == 0:
            big_in = 1 << 64  # exceeds u64 too
        # Clear policy caps so safe-integer parsing/arithmetic itself must catch overflow.
        case["policy_bounds"] = {}
        case["tx"]["inputs"][0]["amount_sats"] = big_in
        case["tx"]["outputs"][0]["amount_sats"] = big_in - int(case["tx"]["fee_sats"])
    return case


def run_fuzz(*, valid_cases: int = 400, mutations_per_family: int = 50, seed: int = 10601) -> Dict[str, Any]:
    rust_bin = find_rust_verifier_binary()
    node_bin = shutil.which("node")
    if rust_bin is None or node_bin is None or not NODE_DAEMON_SCRIPT.is_file():
        raise RuntimeError("Built ailee_commitment_check binary and node runtime are required")

    t0 = time.perf_counter()
    rng = random.Random(seed)
    secp_pub, sign_secp = _gen_secp256k1_signer()
    ed_app = AsymmetricIntentApprover.generate("fuzz-ed", algorithm=IntentApprovalAlgorithm.ED25519)
    secp_verifier = Secp256k1EcdsaVerifier()

    records: List[Tuple[str, Dict[str, Any]]] = []
    valid_specs: List[Tuple[List[TxInputSpec], List[TxOutputSpec], Dict[str, Any]]] = []

    for idx in range(valid_cases):
        case = _build_valid_case(idx, rng, secp_pub, sign_secp, ed_app)
        records.append(("valid", case))
        ins = [
            TxInputSpec(
                i["txid"], i["vout"], i["amount_sats"], ScriptType(i["script_type"]), i["pubkey_hex"], i["address"]
            )
            for i in case["tx"]["inputs"]
        ]
        outs = [TxOutputSpec(o["address"], o["amount_sats"], o["is_change"]) for o in case["tx"]["outputs"]]
        valid_specs.append((ins, outs, case))

    for fam in MUTATION_FAMILIES:
        for m_idx in range(mutations_per_family):
            ins, outs, base = valid_specs[(len(records) + m_idx) % len(valid_specs)]
            mutated = _mutate_case(base, fam, rng, ins, outs)
            records.append((fam, mutated))

    ndjson_input = "".join(json.dumps(c, separators=(",", ":"), allow_nan=False) + "\n" for _, c in records)

    rust_proc = subprocess.run(
        [str(rust_bin), "--batch"],
        input=ndjson_input,
        text=True,
        capture_output=True,
        timeout=60,
        check=True,
    )
    node_proc = subprocess.run(
        [node_bin, str(NODE_DAEMON_SCRIPT), "--verify-only", "--batch"],
        input=ndjson_input,
        text=True,
        capture_output=True,
        timeout=60,
        check=True,
    )

    rust_lines = [json.loads(line) for line in rust_proc.stdout.splitlines() if line.strip()]
    node_lines = [json.loads(line) for line in node_proc.stdout.splitlines() if line.strip()]
    if len(rust_lines) != len(records) or len(node_lines) != len(records):
        raise RuntimeError(
            f"Batch line count mismatch: expected={len(records)} rust={len(rust_lines)} node={len(node_lines)}"
        )

    valid_unanimous_ok = 0
    valid_digest_mismatches = 0
    silent_false_accepts = 0
    cross_runtime_rejected_total = 0
    family_stats: Dict[str, Dict[str, int]] = {
        fam: {
            "total": 0,
            "py_rejected": 0,
            "rust_rejected": 0,
            "node_rejected": 0,
            "cross_runtime_rejected": 0,
            "silent_false_accepts": 0,
        }
        for fam in MUTATION_FAMILIES
    }

    for (label, req), r_res, n_res in zip(records, rust_lines, node_lines):
        py_ok, py_tx, py_in, py_out, _ = _python_verify_case(req, secp_verifier)
        rust_ok = bool(r_res.get("ok"))
        node_ok = bool(n_res.get("ok"))

        if label == "valid":
            dig_match = (
                py_tx == r_res.get("tx_commitment_hex") == n_res.get("tx_commitment_hex")
                and py_in == r_res.get("inputs_digest_hex") == n_res.get("inputs_digest_hex")
                and py_out == r_res.get("outputs_digest_hex") == n_res.get("outputs_digest_hex")
            )
            if not dig_match:
                valid_digest_mismatches += 1
            if py_ok and rust_ok and node_ok and dig_match:
                valid_unanimous_ok += 1
        else:
            st = family_stats[label]
            st["total"] += 1
            if not py_ok:
                st["py_rejected"] += 1
            if not rust_ok:
                st["rust_rejected"] += 1
            if not node_ok:
                st["node_rejected"] += 1
            if not (py_ok and rust_ok and node_ok):
                st["cross_runtime_rejected"] += 1
                cross_runtime_rejected_total += 1
            if label in ALL_RUNTIME_FAMILIES:
                if py_ok or rust_ok or node_ok:
                    st["silent_false_accepts"] += 1
                    silent_false_accepts += 1
            elif label in SIGNATURE_FAMILIES:
                # Rust verifier uses sha2+serde_json only; Python and Node.js enforce asymmetric sigs.
                if py_ok or node_ok:
                    st["silent_false_accepts"] += 1
                    silent_false_accepts += 1
            else:
                # Node.js Domain B enforces raw-tx / PSBT parsing & JS safe integer rejection.
                if node_ok:
                    st["silent_false_accepts"] += 1
                    silent_false_accepts += 1

    elapsed_s = round(time.perf_counter() - t0, 3)
    mutated_total = len(records) - valid_cases
    all_passed = (
        valid_unanimous_ok == valid_cases
        and valid_digest_mismatches == 0
        and silent_false_accepts == 0
        and cross_runtime_rejected_total == mutated_total
    )

    return {
        "protocol": "phase6-cross-runtime-differential-fuzz/v1",
        "seed": seed,
        "total_cases": len(records),
        "valid_cases": valid_cases,
        "valid_unanimous_ok": valid_unanimous_ok,
        "valid_digest_mismatches": valid_digest_mismatches,
        "mutated_cases": mutated_total,
        "cross_runtime_rejected_total": cross_runtime_rejected_total,
        "silent_false_accepts": silent_false_accepts,
        "elapsed_seconds": elapsed_s,
        "all_passed": all_passed,
        "mutation_families": family_stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-runtime Python/Rust/Node differential fuzzer.")
    parser.add_argument("--valid-cases", type=int, default=400)
    parser.add_argument("--mutations-per-family", type=int, default=50)
    parser.add_argument("--seed", type=int, default=10601)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    report = run_fuzz(
        valid_cases=args.valid_cases,
        mutations_per_family=args.mutations_per_family,
        seed=args.seed,
    )
    rendered = json.dumps(report, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
