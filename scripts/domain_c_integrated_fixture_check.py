"""Integrated release tests for a fixed synthetic transaction and public key."""
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

from coincurve import PublicKeyXOnly
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey

from ailee.domains.wallet_governance.domain_c_authorization import evidence_message
from ailee.domains.wallet_governance.domain_c_receipt import encode_presign_receipt
from scripts.domain_c_schnorr_check import signed_fixture
from tests.test_domain_c_descriptor import KEYS
from tests.test_domain_c_rust_psbt import _assemble, _tagged


def parse_maps(raw):
    assert raw[:5] == b"psbt\xff"
    pos = 5

    def compact():
        nonlocal pos
        n = raw[pos]
        pos += 1
        if n < 253:
            return n
        size = {253: 2, 254: 4, 255: 8}[n]
        n = int.from_bytes(raw[pos:pos + size], "little")
        pos += size
        return n

    maps = []
    while pos < len(raw):
        fields = {}
        while (n := compact()) != 0:
            key = raw[pos:pos + n]
            pos += n
            size = compact()
            assert key not in fields
            fields[key] = raw[pos:pos + size]
            pos += size
        maps.append(fields)
    assert pos == len(raw) and len(maps) == 5
    return maps


def main():
    exe = sys.argv[1]
    base, glob, ins, outs, commitments, tx, _ = signed_fixture()
    base["receipt"]["domain_c_key_id"] = hashlib.sha256(bytes.fromhex(KEYS[0])).hexdigest()
    leaf = bytes.fromhex(base["receipt"]["operational_tapleaf_hash"])
    psbt = _assemble(glob, ins, outs)
    keys = [MLDSA65PrivateKey.generate() for _ in range(5)]
    pubs = [k.public_key().public_bytes_raw() for k in keys]
    pins = {k: base["receipt"][k] for k in (
        "wallet_id", "descriptor_sha256", "operational_tapleaf_hash",
        "domain_c_key_id", "policy_commitment_sha256", "policy_epoch")}
    pins.update(quorum=2, reservation_keys=[p.hex() for p in pubs[:2]],
                policy_key=pubs[2].hex(), chain_key=pubs[3].hex(),
                runtime_key=pubs[4].hex(), fixture_cosign=True)

    def approval(i, msg):
        return {"key_id": hashlib.sha256(pubs[i]).hexdigest(),
                "signature_hex": keys[i].sign(msg).hex()}

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        enrollment = root / "enrollment.json"
        enrollment.write_text(json.dumps(pins), encoding="utf-8")
        state = root / "state"
        state.mkdir(mode=0o700)

        def invoke(op, payload=None):
            return subprocess.run([exe, str(enrollment), str(state), op],
                                  input=json.dumps(payload) if payload is not None else "",
                                  text=True, capture_output=True, timeout=20)

        def positive(result):
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)

        def denied(result):
            assert result.returncode != 0 and not result.stdout, result.stdout

        def request(nonce):
            challenge = positive(invoke("challenge"))["challenge"]
            now = time.time_ns() // 1_000_000
            payload = {**base["receipt"], "reservation_nonce": str(nonce),
                       "domain_c_challenge": challenge, "issued_at_ms": str(now),
                       "expires_at_ms": str(now + 60_000)}
            msg = encode_presign_receipt(payload)
            auth = {"receipt": payload, "approvals": [approval(i, msg) for i in range(2)],
                    "evidence": [{"role": role, "observed_at_ms": now,
                                  "approval": approval(i, evidence_message(msg, role, now))}
                                 for i, role in enumerate(("policy", "chain", "runtime"), 2)]}
            return {"authorization": auth, "psbt_hex": psbt.hex()}

        positive(invoke("provision"))
        req = request(1)
        bad = copy.deepcopy(req)
        bad["authorization"]["approvals"][0]["signature_hex"] = "00" * 3309
        denied(invoke("fixture_cosign", bad))
        bad = copy.deepcopy(req)
        bad["authorization"]["evidence"][0]["approval"]["signature_hex"] = "00" * 3309
        denied(invoke("fixture_cosign", bad))
        bad = copy.deepcopy(req)
        changed = copy.deepcopy(ins)
        changed[0][2] = changed[0][2][:-1] + bytes([changed[0][2][-1] ^ 1])
        bad["psbt_hex"] = _assemble(glob, changed, outs).hex()
        denied(invoke("fixture_cosign", bad))
        denied(invoke("consume", req["authorization"]))
        report = positive(invoke("fixture_cosign", req))
        assert report["fixture_only"] and report["fixture_signature_released"]
        assert report["consumed"] and not report["signing_enabled"]
        assert not report["authorization_granted"]
        signed = parse_maps(bytes.fromhex(report["signed_psbt_hex"]))
        original = parse_maps(psbt)
        pub = PublicKeyXOnly(bytes.fromhex(KEYS[0]))
        sig_key = b"\x14" + bytes.fromhex(KEYS[0]) + leaf
        for i in range(2):
            sig = signed[i + 1].pop(sig_key)
            assert len(sig) == 64
            preimage = (b"\x00\x00" + tx[:4] + tx[-4:] +
                        b"".join(bytes.fromhex(commitments[k]) for k in (
                            "sha_prevouts", "sha_amounts", "sha_scriptpubkeys",
                            "sha_sequences", "sha_outputs")) +
                        b"\x02" + struct.pack("<I", i) + leaf + b"\x00" + b"\xff" * 4)
            assert pub.verify(sig, _tagged(b"TapSighash", preimage))
        assert signed == original
        print("fixed fixture release: both signatures independently verified; PSBT unchanged otherwise")
        denied(invoke("fixture_cosign", req))
        req2 = request(2)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: invoke("fixture_cosign", req2), range(8)))
        assert sum(r.returncode == 0 for r in results) == 1
        assert all(not r.stdout for r in results if r.returncode)
        denied(invoke("fixture_cosign", req2))
        req3 = request(3)
        positive(invoke("contain"))
        denied(invoke("fixture_cosign", req3))
        print("forgery, replay, concurrency, containment and disabled bypass controls passed")


if __name__ == "__main__":
    main()
