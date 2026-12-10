"""Real independent Schnorr signing fixtures for the public Rust verifier.

Only known synthetic key scalars, never funded or used outside regtest research.
"""
import copy
import hashlib
import json
import struct
import subprocess
import sys

from coincurve import PrivateKey

from ailee.domains.wallet_governance.domain_c_descriptor import build_domain_c_descriptor
from tests.test_domain_c_descriptor import KEYS
from tests.test_domain_c_rust_boundary import _fixture
from tests.test_domain_c_rust_psbt import _assemble, _entry, _psbt_fixture, _tagged


def signed_fixture(roles=KEYS, enrolled=False, operator=None):
    descriptor = build_domain_c_descriptor(roles[0], roles[1], tuple(roles[2:]))
    script = bytes.fromhex(descriptor.script_pubkey_hex)
    op_leaf = bytes.fromhex(descriptor.operational_tapleaf_hash)
    operator = operator or PrivateKey.from_int(2)
    request, glob, ins, outs, commitments = _psbt_fixture()
    raw_tx = bytes.fromhex(_fixture()[0]["unsigned_tx_hex"])
    request["role_keys"] = list(roles)
    if enrolled:
        tx = bytearray(raw_tx)
        for i, start in enumerate((5, 46)):
            tx[start:start + 32] = hashlib.sha256(b"ailee-domain-c-synthetic-outpoint/v1\x00" + bytes.fromhex(roles[0]) + bytes([i])).digest()[::-1]
        raw_tx = bytes(tx)
        glob = _entry(b"\x00", raw_tx)
        commitments["unsigned_txid"] = hashlib.sha256(hashlib.sha256(raw_tx).digest()).digest()[::-1].hex()
        commitments["sha_prevouts"] = hashlib.sha256(raw_tx[5:41] + raw_tx[46:82]).hexdigest()
    # Independent BIP341/342 message using Python hashlib and struct.
    # The transaction fixture has two inputs and two outputs.
    commitments["sha_scriptpubkeys"] = hashlib.sha256((b"\x22" + script) * 2).hexdigest()
    request["receipt"].update(commitments)
    request["receipt"]["descriptor_sha256"] = descriptor.descriptor_sha256
    request["receipt"]["operational_tapleaf_hash"] = descriptor.operational_tapleaf_hash
    for i, amount in enumerate((120_000, 90_000)):
        ins[i][0] = _entry(b"\x01", struct.pack("<Q", amount) + b"\x22" + script)
        common = (b"\x00\x00" + raw_tx[:4] + raw_tx[-4:] +
                  b"".join(bytes.fromhex(commitments[k]) for k in (
                      "sha_prevouts", "sha_amounts", "sha_scriptpubkeys",
                      "sha_sequences", "sha_outputs")) +
                  b"\x02" + struct.pack("<I", i) + op_leaf + b"\x00" + b"\xff" * 4)
        sighash = _tagged(b"TapSighash", common)
        sig = operator.sign_schnorr(sighash, aux_randomness=bytes(32))
        ins[i][2] = _entry(b"\x14" + bytes.fromhex(roles[1]) + op_leaf, sig)
        ins[i][3] = _entry(b"\x15" + bytes.fromhex(descriptor.operational_control_block_hex),
                          bytes.fromhex(descriptor.operational_script_hex) + b"\xc0")
        ins[i][5] = _entry(b"\x18", bytes.fromhex(descriptor.merkle_root))

    return request, glob, ins, outs, commitments, raw_tx, script

def main():
    executable = sys.argv[1]
    request, glob, ins, outs, commitments, raw_tx, script = signed_fixture()

    def check(label, req, g, inputs, outputs, expected):
        candidate = {**req, "psbt_hex": _assemble(g, inputs, outputs).hex()}
        result = subprocess.run([executable], input=json.dumps(candidate), text=True,
                                capture_output=True, timeout=20)
        if expected:
            assert result.returncode == 0, (label, result.stderr)
            report = json.loads(result.stdout)
            assert report["status"] == "operator_signatures_verified_only"
            assert report["signing_enabled"] is False and report["authorization_granted"] is False
        else:
            assert result.returncode != 0 and not result.stdout, (label, result.stdout)
        print(label + ": passed")

    check("valid two-input operator signatures", request, glob, ins, outs, True)
    bad = copy.deepcopy(ins)
    bad[0][2] = bad[0][2][:-1] + bytes([bad[0][2][-1] ^ 1])
    check("forged operator signature", request, glob, bad, outs, False)
    bad = copy.deepcopy(ins)
    bad[0][2], bad[1][2] = bad[1][2], bad[0][2]
    check("signature moved to another input", request, glob, bad, outs, False)
    bad = copy.deepcopy(ins)
    control = bytearray(bad[0][3])
    control[2] ^= 1
    bad[0][3] = bytes(control)
    check("control block parity substitution", request, glob, bad, outs, False)

    # Mutate a prevout amount AND update the unsigned receipt claim; the
    # earlier binding gate agrees but old operator signatures must fail.
    bad = copy.deepcopy(ins)
    changed = copy.deepcopy(request)
    bad[0][0] = _entry(b"\x01", struct.pack("<Q", 120_001) + b"\x22" + script)
    changed["receipt"]["sha_amounts"] = hashlib.sha256(
        struct.pack("<QQ", 120_001, 90_000)).hexdigest()
    check("amount mutation with matching receipt", changed, glob, bad, outs, False)

    # Replace output-key script and update receipt, retaining the claimed tree.
    bad = copy.deepcopy(ins)
    changed = copy.deepcopy(request)
    other = b"\x51\x20" + b"\x11" * 32
    bad[0][0] = _entry(b"\x01", struct.pack("<Q", 120_000) + b"\x22" + other)
    changed["receipt"]["sha_scriptpubkeys"] = hashlib.sha256(
        b"\x22" + other + b"\x22" + script).hexdigest()
    check("wrong prevout output key with matching receipt", changed, glob, bad, outs, False)

    # Change output value and recompute both unsigned txid and output commitment.
    bad_tx = bytearray(raw_tx)
    bad_tx[88] ^= 1
    changed = copy.deepcopy(request)
    changed["receipt"]["unsigned_txid"] = hashlib.sha256(
        hashlib.sha256(bad_tx).digest()).digest()[::-1].hex()
    changed["receipt"]["sha_outputs"] = hashlib.sha256(bad_tx[88:-4]).hexdigest()
    check("output mutation with matching receipt", changed, _entry(b"\x00", bad_tx), ins, outs, False)


if __name__ == "__main__":
    main()
