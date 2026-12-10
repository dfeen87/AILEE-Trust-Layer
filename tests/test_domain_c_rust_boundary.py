"""Exercise the restricted Rust boundary as a real executable."""
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

import pytest

from tests.test_domain_c_receipt import VECTOR


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _fixture():
    # Two different inputs, deliberately asymmetric txids to catch byte-order bugs.
    prevouts = [
        {"txid": bytes(range(1, 33)).hex(), "vout": 3,
         "amount_sats": 120_000, "script_pubkey_hex": "5120" + "11" * 32},
        {"txid": bytes(range(33, 65)).hex(), "vout": 7,
         "amount_sats": 90_000, "script_pubkey_hex": "5120" + "22" * 32},
    ]
    points = [bytes.fromhex(p["txid"])[::-1] + struct.pack("<I", p["vout"])
              for p in prevouts]
    seq = [struct.pack("<I", n) for n in (0xfffffffd, 0xfffffffe)]
    scripts = [bytes.fromhex(p["script_pubkey_hex"]) for p in prevouts]
    outputs = [struct.pack("<Q", 150_000) + b"\x22\x51\x20" + b"\x33" * 32,
               struct.pack("<Q", 59_000) + b"\x16\x00\x14" + b"\x44" * 20]
    tx = (b"\x02\x00\x00\x00\x02" +
          b"".join(p + b"\x00" + s for p, s in zip(points, seq)) +
          b"\x02" + b"".join(outputs) + b"\x00\x00\x00\x00")
    commitments = {
        "unsigned_txid": hashlib.sha256(hashlib.sha256(tx).digest()).digest()[::-1].hex(),
        "sha_prevouts": _sha(b"".join(points)),
        "sha_amounts": _sha(b"".join(struct.pack("<Q", p["amount_sats"]) for p in prevouts)),
        "sha_scriptpubkeys": _sha(b"".join(bytes([len(s)]) + s for s in scripts)),
        "sha_sequences": _sha(b"".join(seq)),
        "sha_outputs": _sha(b"".join(outputs)),
    }
    return {"operation": "inspect_binding", "unsigned_tx_hex": tx.hex(),
            "prevouts": prevouts, "receipt": {**VECTOR, **commitments}}, commitments


@pytest.fixture
def executable():
    root = Path(__file__).resolve().parents[1]
    suffix = ".exe" if os.name == "nt" else ""
    path = root / "target" / "debug" / ("ailee_domain_c_signer" + suffix)
    if not path.is_file():
        if os.environ.get("AILEE_REQUIRE_PSBT_RUNTIMES") == "1":
            pytest.fail("Required restricted Rust executable missing")
        pytest.skip("Build the restricted Rust executable first")
    return str(path)


def _invoke(executable, request):
    return subprocess.run([executable], input=json.dumps(request), text=True,
                          capture_output=True, timeout=10)


def test_status_is_disabled(executable):
    result = _invoke(executable, {"operation": "status"})
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "signing_enabled": False, "authorization_granted": False,
        "status": "disabled", "commitments": None,
    }


def test_real_rust_commitments(executable):
    request, commitments = _fixture()
    result = _invoke(executable, request)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "signing_enabled": False, "authorization_granted": False,
        "status": "binding_matches_only", "commitments": commitments,
    }


@pytest.mark.parametrize("operation", [
    "sign", "sign_digest", "authorize_and_cosign", "export_key",
    "load_key", "activate_containment", "reset_containment",
])
def test_unsupported_operations(executable, operation):
    result = _invoke(executable, {"operation": operation})
    assert result.returncode != 0
    assert not result.stdout


@pytest.mark.parametrize("attack", [
    "amount", "script", "order", "outpoint", "txid", "output", "sequence",
    "locktime", "trailing", "truncated", "noncanonical_count", "witness_marker",
    "duplicate", "extra_field", "receipt_hash", "receipt_extra", "network",
    "sighash", "oversize", "invalid_script", "overspend",
])
def test_reject_malformed_or_unbound(executable, attack):
    request, _ = _fixture()
    r = copy.deepcopy(request)
    tx = bytearray.fromhex(r["unsigned_tx_hex"])
    if attack == "amount":
        r["prevouts"][0]["amount_sats"] += 1
    elif attack == "script":
        r["prevouts"][0]["script_pubkey_hex"] = "5120" + "55" * 32
    elif attack == "order":
        r["prevouts"].reverse()
    elif attack == "outpoint":
        r["prevouts"][0]["vout"] += 1
    elif attack == "txid":
        r["prevouts"][0]["txid"] = "aa" * 32
    elif attack == "output":
        tx[88] ^= 1
    elif attack == "sequence":
        tx[42] ^= 1
    elif attack == "locktime":
        tx[-1] ^= 1
    elif attack == "trailing":
        tx.append(0)
    elif attack == "truncated":
        tx.pop()
    elif attack == "noncanonical_count":
        tx[4:5] = b"\xfd\x02\x00"
    elif attack == "witness_marker":
        tx[4:5] = b"\x00\x01\x02"
    elif attack == "duplicate":
        tx[46:82] = tx[5:41]
        r["prevouts"][1] = copy.deepcopy(r["prevouts"][0])
    elif attack == "extra_field":
        r["private_key"] = "00" * 32
    elif attack == "receipt_hash":
        r["receipt"]["sha_outputs"] = "ff" * 32
    elif attack == "receipt_extra":
        r["receipt"]["approved"] = True
    elif attack == "network":
        r["receipt"]["network_genesis_hash"] = "00" * 32
    elif attack == "sighash":
        r["receipt"]["sighash_type"] = 1
    elif attack == "oversize":
        tx = bytearray(65_537)
    elif attack == "invalid_script":
        r["prevouts"][0]["script_pubkey_hex"] = "0014" + "aa" * 20
    elif attack == "overspend":
        r["prevouts"][0]["amount_sats"] = 1
    r["unsigned_tx_hex"] = tx.hex()
    result = _invoke(executable, r)
    assert result.returncode != 0, attack
    assert not result.stdout
