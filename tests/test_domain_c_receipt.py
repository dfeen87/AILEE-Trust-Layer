"""Independent reference bytes and real cross-language codec checks."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from ailee.domains.wallet_governance.domain_c_receipt import (
    DomainCReceiptError, encode_presign_receipt, presign_receipt_sha256,
)

VECTOR = {
    "schema_version": 1,
    "network_genesis_hash": "0f9188f13cb7b2c71f2a335e3a4fc328bf5beb436012afca590b1a11466e2206",
    "wallet_id": "wallet-fixture-01",
    "descriptor_sha256": "0101010101010101010101010101010101010101010101010101010101010101",
    "operational_tapleaf_hash": "0202020202020202020202020202020202020202020202020202020202020202",
    "domain_c_key_id": "0303030303030303030303030303030303030303030303030303030303030303",
    "unsigned_txid": "0404040404040404040404040404040404040404040404040404040404040404",
    "sha_prevouts": "0505050505050505050505050505050505050505050505050505050505050505",
    "sha_amounts": "0606060606060606060606060606060606060606060606060606060606060606",
    "sha_scriptpubkeys": "0707070707070707070707070707070707070707070707070707070707070707",
    "sha_sequences": "0808080808080808080808080808080808080808080808080808080808080808",
    "sha_outputs": "0909090909090909090909090909090909090909090909090909090909090909",
    "intent_commitment_sha256": "0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a",
    "policy_commitment_sha256": "0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b",
    "policy_epoch": "9007199254740993",
    "reservation_nonce": "18446744073709551615",
    "issued_at_ms": "1700000000000",
    "expires_at_ms": "1700000060000",
    "domain_c_challenge": "0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c",
    "sighash_type": 0
}
EXPECTED_SHA256 = "1d3f40f41dac65e289568a393744607b2d28d1b5a89ff7ff82950d9eeddbfc25"
# Independently calculated reference byte layout; all hash fields are synthetic.
EXPECTED_HEX = (
    "61696c65652d6274632d7072657369676e2d7265736572766174696f6e2f76310001"
    "0f9188f13cb7b2c71f2a335e3a4fc328bf5beb436012afca590b1a11466e2206"
    "001177616c6c65742d666978747572652d3031"
    + "".join(f"{i:02x}" * 32 for i in range(1, 12))
    + "0020000000000001ffffffffffffffff0000018bcfe568000000018bcfe65260"
    + "0c" * 32 + "00"
)


def test_receipt_golden_vector():
    message = encode_presign_receipt(VECTOR)
    assert len(message) == 502
    assert message.hex() == EXPECTED_HEX
    assert hashlib.sha256(message).hexdigest() == EXPECTED_SHA256
    assert presign_receipt_sha256(VECTOR) == EXPECTED_SHA256
    assert encode_presign_receipt(dict(reversed(list(VECTOR.items())))) == message


INVALID = [
    ("schema_version", 2), ("schema_version", True), ("sighash_type", 1),
    ("sighash_type", False), ("network_genesis_hash", "00" * 32),
    ("wallet_id", ""), ("wallet_id", "a" * 65), ("wallet_id", "a\n"),
    ("wallet_id", "é"), ("unsigned_txid", "AA" * 32), ("sha_amounts", "0" * 63),
    ("domain_c_challenge", "gg" * 32), ("reservation_nonce", "0"),
    ("reservation_nonce", "01"), ("reservation_nonce", "-1"),
    ("reservation_nonce", 1), ("reservation_nonce", "18446744073709551616"),
    ("reservation_nonce", "1\n"), ("reservation_nonce", "１"),
    ("expires_at_ms", VECTOR["issued_at_ms"]),
    ("issued_at_ms", "1700000060001"),
]


@pytest.mark.parametrize("field,value", INVALID)
def test_reject_invalid_fields(field, value):
    with pytest.raises(DomainCReceiptError):
        encode_presign_receipt({**VECTOR, field: value})


def test_exact_field_set():
    for field in VECTOR:
        incomplete = dict(VECTOR)
        del incomplete[field]
        with pytest.raises(DomainCReceiptError):
            encode_presign_receipt(incomplete)
    with pytest.raises(DomainCReceiptError):
        encode_presign_receipt({**VECTOR, "finalized_sha256": "00" * 32})


def test_each_mutable_field_changes_message():
    original = encode_presign_receipt(VECTOR)
    for field, value in VECTOR.items():
        if field in ("schema_version", "sighash_type", "network_genesis_hash"):
            continue
        if field == "wallet_id":
            changed = "another-wallet"
        elif field in ("policy_epoch", "reservation_nonce", "issued_at_ms", "expires_at_ms"):
            changed = str(int(value) - 1)
        else:
            changed = "ff" * 32
        assert encode_presign_receipt({**VECTOR, field: changed}) != original


def test_real_rust_node_interoperability():
    root = Path(__file__).resolve().parents[1]
    suffix = ".exe" if os.name == "nt" else ""
    rust = root / "target" / "debug" / ("ailee_presign_receipt_check" + suffix)
    node = shutil.which("node")
    script = root / "ailee/domains/wallet_governance/domain_c_receipt.mjs"
    if not (rust.is_file() and node and script.is_file()):
        if os.environ.get("AILEE_REQUIRE_PSBT_RUNTIMES") == "1":
            pytest.fail("Required receipt codec runtime missing")
        pytest.skip("Build Rust codec and install Node for interoperability test")

    def compact(value):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=True)

    valid = compact(VECTOR)
    invalid = [compact({**VECTOR, field: value}) for field, value in INVALID]
    invalid += [
        valid[:-1] + ',"schema_version":1}', valid + "\n", " " + valid,
        compact(dict(reversed(list(VECTOR.items())))),
        compact({**VECTOR, "extra": "x"}), "x" * 4097,
        valid.replace('"schema_version":1', '"schema_version":1.0'),
    ]
    for command in ([str(rust)], [node, str(script)]):
        result = subprocess.run(command, input=valid, text=True, capture_output=True, timeout=10)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == EXPECTED_HEX
        for malformed in invalid:
            rejected = subprocess.run(command, input=malformed, text=True,
                                      capture_output=True, timeout=10)
            assert rejected.returncode != 0, malformed
            assert not rejected.stdout
