"""Real Rust PSBT structure and fixed script-tree interoperability checks."""
import copy
import hashlib
import struct

import pytest

from tests.test_domain_c_descriptor import KEYS, NUMS_INTERNAL_KEY
from tests.test_domain_c_rust_boundary import executable, _fixture, _invoke, _sha


def _tagged(tag, data):
    tag_hash = hashlib.sha256(tag).digest()
    return hashlib.sha256(tag_hash + tag_hash + data).digest()


def _leaf(script):
    return _tagged(b"TapLeaf", bytes([0xc0, len(script)]) + script)


def _compact(n):
    return bytes([n]) if n < 253 else b"\xfd" + struct.pack("<H", n)


def _entry(key, value):
    return _compact(len(key)) + key + _compact(len(value)) + value


def _assemble(global_map, input_maps, output_maps):
    return (b"psbt\xff" + global_map + b"\x00" +
            b"".join(b"".join(m) + b"\x00" for m in input_maps + output_maps))


def _psbt_fixture():
    binding, commitments = _fixture()
    points = [bytes.fromhex(k) for k in KEYS]
    nums = bytes.fromhex(NUMS_INTERNAL_KEY)
    operational = b"\x20" + points[0] + b"\xad\x20" + points[1] + b"\xac"
    recovery = (b"\x20" + points[2] + b"\xac\x20" + points[3] +
                b"\xba\x20" + points[4] + b"\xba\x52\x9d\x5a\xb2")
    op, rec = _leaf(operational), _leaf(recovery)
    root = _tagged(b"TapBranch", b"".join(sorted((op, rec))))
    descriptor = (f"tr({NUMS_INTERNAL_KEY},{{and_v(v:pk({KEYS[0]}),pk({KEYS[1]})),"
                  f"and_v(v:multi_a(2,{','.join(KEYS[2:])}),older(10))}})")
    global_map = _entry(b"\x00", bytes.fromhex(binding["unsigned_tx_hex"]))
    input_maps = []
    for prevout in binding["prevouts"]:
        script = bytes.fromhex(prevout["script_pubkey_hex"])
        input_maps.append([
            _entry(b"\x01", struct.pack("<Q", prevout["amount_sats"]) + b"\x22" + script),
            _entry(b"\x03", bytes(4)),
            _entry(b"\x14" + points[1] + op, bytes(64)),
            _entry(b"\x15\xc1" + nums + rec, operational + b"\xc0"),
            _entry(b"\x17", nums),
            _entry(b"\x18", root),
        ])
    request = {"operation": "inspect_psbt", "role_keys": list(KEYS),
               "receipt": {**binding["receipt"], "descriptor_sha256": _sha(descriptor.encode()),
                           "operational_tapleaf_hash": op.hex()}}
    return request, global_map, input_maps, [[], []], commitments


def test_psbt_structure_matches_without_authorizing(executable):
    import json
    request, glob, ins, outs, commitments = _psbt_fixture()
    request["psbt_hex"] = _assemble(glob, ins, outs).hex()
    result = _invoke(executable, request)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "signing_enabled": False, "authorization_granted": False,
        "status": "psbt_structure_matches_only", "commitments": commitments,
    }


@pytest.mark.parametrize("attack", [
    "duplicate", "unknown", "key_path", "finalized", "missing_utxo",
    "missing_signature", "missing_leaf", "wrong_signer", "sighash",
    "long_signature", "leaf_version", "sibling", "root", "internal_key",
    "second_control_block", "amount", "missing_output_map", "output_metadata",
    "global_extra", "trailing", "truncated", "noncanonical_key_length",
    "duplicate_role", "role_order", "descriptor", "leaf_hash",
])
def test_psbt_rejections(executable, attack):
    request, glob, ins, outs, _ = _psbt_fixture()
    ins = copy.deepcopy(ins)
    first = ins[0]
    if attack == "duplicate":
        first.append(first[0])
    elif attack == "unknown":
        first.append(_entry(b"\xfc", b"x"))
    elif attack == "key_path":
        first.append(_entry(b"\x13", bytes(64)))
    elif attack == "finalized":
        first.append(_entry(b"\x08", b"\x00"))
    elif attack == "missing_utxo":
        first.pop(0)
    elif attack == "missing_signature":
        first.pop(2)
    elif attack == "missing_leaf":
        first.pop(3)
    elif attack == "wrong_signer":
        x = bytearray(first[2])
        x[2] ^= 1
        first[2] = bytes(x)
    elif attack == "sighash":
        first[1] = _entry(b"\x03", b"\x01\x00\x00\x00")
    elif attack == "long_signature":
        key = first[2][1:66]
        first[2] = _entry(key, bytes(65))
    elif attack == "leaf_version":
        first[3] = first[3][:-1] + b"\xc2"
    elif attack == "sibling":
        x = bytearray(first[3])
        x[66] ^= 1
        first[3] = bytes(x)
    elif attack == "root":
        first[5] = _entry(b"\x18", bytes(32))
    elif attack == "internal_key":
        first[4] = _entry(b"\x17", bytes(32))
    elif attack == "second_control_block":
        x = bytearray(first[3])
        x[2] ^= 1
        first.append(bytes(x))
    elif attack == "amount":
        x = bytearray(first[0])
        x[3] ^= 1
        first[0] = bytes(x)
    elif attack == "missing_output_map":
        outs.pop()
    elif attack == "output_metadata":
        outs[0].append(_entry(b"\x05", bytes(32)))
    elif attack == "global_extra":
        glob += _entry(b"\xfb", bytes(4))
    elif attack == "noncanonical_key_length":
        first[0] = b"\xfd\x01\x00" + first[0][1:]
    elif attack == "duplicate_role":
        request["role_keys"][1] = request["role_keys"][0]
    elif attack == "role_order":
        request["role_keys"][0], request["role_keys"][1] = (
            request["role_keys"][1], request["role_keys"][0])
    elif attack == "descriptor":
        request["receipt"]["descriptor_sha256"] = "ff" * 32
    elif attack == "leaf_hash":
        request["receipt"]["operational_tapleaf_hash"] = "ff" * 32
    raw = _assemble(glob, ins, outs)
    if attack == "trailing":
        raw += b"\x00"
    elif attack == "truncated":
        raw = raw[:-3]
    request["psbt_hex"] = raw.hex()
    result = _invoke(executable, request)
    assert result.returncode != 0, attack
    assert not result.stdout
