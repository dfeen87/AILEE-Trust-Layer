"""Required native Rust/Python ML-DSA-65 interoperability experiment.

No real wallet credentials. Temporary public enrollment and ephemeral
independent Python test keys only. Nonzero exit on any failed experiment.
"""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey

from ailee.domains.wallet_governance.domain_c_receipt import encode_presign_receipt
from tests.test_domain_c_receipt import VECTOR


def main():
    executable = sys.argv[1]
    payload = dict(VECTOR)
    keys = [MLDSA65PrivateKey.generate() for _ in range(3)]
    public = [k.public_key().public_bytes_raw() for k in keys]
    pins = {k: payload[k] for k in (
        "wallet_id", "descriptor_sha256", "operational_tapleaf_hash",
        "domain_c_key_id", "policy_commitment_sha256", "policy_epoch")}
    pins.update(quorum=2, reservation_keys=[k.hex() for k in public])
    message = encode_presign_receipt(payload)
    approvals = [
        {"key_id": hashlib.sha256(pk).hexdigest(), "signature_hex": key.sign(message).hex()}
        for key, pk in zip(keys, public)
    ]
    request = {"receipt": payload, "approvals": approvals[:2]}
    passed = 0
    with tempfile.TemporaryDirectory() as directory:
        enrollment = Path(directory) / "enrollment.json"

        def check(label, candidate, expected, config=pins):
            nonlocal passed
            enrollment.write_text(json.dumps(config), encoding="utf-8")
            result = subprocess.run([executable, str(enrollment)],
                                    input=json.dumps(candidate), text=True,
                                    capture_output=True, timeout=20)
            if expected:
                assert result.returncode == 0, (label, result.stderr)
                assert json.loads(result.stdout) == {
                    "pq_quorum_verified": True, "authorization_granted": False,
                    "signing_enabled": False}
            else:
                assert result.returncode != 0 and not result.stdout, (label, result.stdout)
            passed += 1
            print(label + ": passed")

        check("two distinct valid approvals", request, True)
        check("all three valid approvals", {**request, "approvals": approvals}, True)
        check("insufficient quorum", {**request, "approvals": approvals[:1]}, False)
        check("duplicate approval", {**request, "approvals": [approvals[0]] * 2}, False)
        check("duplicate enrolled key", request, False,
              {**pins, "reservation_keys": [public[0].hex()] * 3})
        check("unknown key", {**request, "approvals": [
            approvals[0], {**approvals[1], "key_id": "ff" * 32}]}, False)
        check("short signature", {**request, "approvals": [
            approvals[0], {**approvals[1], "signature_hex": "00"}]}, False)
        check("forged signature", {**request, "approvals": [
            approvals[0], {**approvals[1], "signature_hex": "00" * 3309}]}, False)
        check("invalid extra approval", {**request, "approvals": [
            *approvals[:2], {**approvals[2], "signature_hex": "00" * 3309}]}, False)
        for field in ("sha_amounts", "unsigned_txid", "domain_c_challenge",
                      "intent_commitment_sha256"):
            changed = copy.deepcopy(request)
            changed["receipt"][field] = "ff" * 32
            check("mutated " + field, changed, False)
        check("wrong local policy epoch", request, False, {**pins, "policy_epoch": "1"})
        wrong_context = {**request, "approvals": [approvals[0], {
            **approvals[1], "signature_hex": keys[1].sign(b"other-domain" + message).hex()}]}
        check("wrong message domain", wrong_context, False)
        check("unknown request field", {**request, "sign": True}, False)
    print(f"{passed} native interoperability cases passed")


if __name__ == "__main__":
    main()
