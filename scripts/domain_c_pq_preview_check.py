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
import time

from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey

from ailee.domains.wallet_governance.domain_c_receipt import encode_presign_receipt
from ailee.domains.wallet_governance.domain_c_authorization import evidence_message
from tests.test_domain_c_receipt import VECTOR


def main():
    executable = sys.argv[1]
    now = time.time_ns() // 1_000_000
    payload = {**VECTOR, 'issued_at_ms': str(now - 1000), 'expires_at_ms': str(now + 59_000)}
    keys = [MLDSA65PrivateKey.generate() for _ in range(6)]
    public = [k.public_key().public_bytes_raw() for k in keys]
    pins = {k: payload[k] for k in (
        "wallet_id", "descriptor_sha256", "operational_tapleaf_hash",
        "domain_c_key_id", "policy_commitment_sha256", "policy_epoch")}
    pins.update(quorum=2, reservation_keys=[k.hex() for k in public[:3]],
                policy_key=public[3].hex(), chain_key=public[4].hex(), runtime_key=public[5].hex())
    message = encode_presign_receipt(payload)
    approvals = [
        {"key_id": hashlib.sha256(pk).hexdigest(), "signature_hex": key.sign(message).hex()}
        for key, pk in zip(keys[:3], public[:3])
    ]
    evidence = [
        {"role": role, "observed_at_ms": now, "approval": {
            "key_id": hashlib.sha256(pk).hexdigest(),
            "signature_hex": key.sign(evidence_message(message, role, now)).hex()}}
        for role, key, pk in zip(("policy", "chain", "runtime"), keys[3:], public[3:])
    ]
    request = {"receipt": payload, "approvals": approvals[:2], "evidence": evidence}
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
                    "pq_quorum_verified": True, "evidence_verified": True, "authorization_granted": False,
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
        check("missing evidence", {**request, "evidence": evidence[:2]}, False)
        check("duplicate role", {**request, "evidence": [evidence[0], evidence[0], evidence[2]]}, False)
        check("overlapping role pin", request, False, {**pins, "chain_key": pins["policy_key"]})
        for label, change in [
            ("wrong evidence role key", lambda e: e.update(approval=evidence[1]["approval"])),
            ("changed evidence observation", lambda e: e.update(observed_at_ms=now - 1)),
            ("future observation", lambda e: e.update(observed_at_ms=now + 60_000)),
            ("stale observation", lambda e: e.update(observed_at_ms=now - 31_000)),
            ("unknown role", lambda e: e.update(role="operator")),
            ("forged evidence", lambda e: e["approval"].update(signature_hex="00" * 3309)),
        ]:
            changed = copy.deepcopy(request)
            change(changed["evidence"][0])
            check(label, changed, False)
        # New valid reservation signatures must not make old evidence reusable.
        changed = copy.deepcopy(request)
        changed["receipt"]["reservation_nonce"] = "2"
        new_message = encode_presign_receipt(changed["receipt"])
        changed["approvals"] = [
            {"key_id": hashlib.sha256(pk).hexdigest(), "signature_hex": key.sign(new_message).hex()}
            for key, pk in zip(keys[:2], public[:2])
        ]
        check("replayed evidence with fresh valid quorum", changed, False)
    print(f"{passed} native interoperability cases passed")


if __name__ == "__main__":
    main()
