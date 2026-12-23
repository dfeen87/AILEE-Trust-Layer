"""Native Rust durable state experiments, with ephemeral real PQ signatures."""
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import os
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
    keys = [MLDSA65PrivateKey.generate() for _ in range(5)]
    pubs = [k.public_key().public_bytes_raw() for k in keys]
    pins = {k: VECTOR[k] for k in (
        "wallet_id", "descriptor_sha256", "operational_tapleaf_hash",
        "domain_c_key_id", "policy_commitment_sha256", "policy_epoch")}
    pins.update(quorum=2, reservation_keys=[k.hex() for k in pubs[:2]],
                policy_key=pubs[2].hex(), chain_key=pubs[3].hex(), runtime_key=pubs[4].hex())

    def approval(i, msg):
        return {"key_id": hashlib.sha256(pubs[i]).hexdigest(),
                "signature_hex": keys[i].sign(msg).hex()}

    def request(challenge, nonce):
        now = time.time_ns() // 1_000_000
        payload = {**VECTOR, "domain_c_challenge": challenge, "reservation_nonce": str(nonce),
                   "issued_at_ms": str(now), "expires_at_ms": str(now + 60_000)}
        msg = encode_presign_receipt(payload)
        return {"receipt": payload, "approvals": [approval(i, msg) for i in range(2)],
                "evidence": [{"role": role, "observed_at_ms": now,
                              "approval": approval(i, evidence_message(msg, role, now))}
                             for i, role in enumerate(("policy", "chain", "runtime"), 2)]}

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        enrollment = root / "enrollment.json"
        enrollment.write_text(json.dumps(pins), encoding="utf-8")
        state = root / "state"
        state.mkdir(mode=0o700)
        passed = 0

        def invoke(op, req=None):
            return subprocess.run([executable, str(enrollment), str(state), op],
                                  input=json.dumps(req) if req is not None else "",
                                  text=True, capture_output=True, timeout=20)

        def check(label, result, ok):
            nonlocal passed
            assert (result.returncode == 0) == ok, (label, result.stderr, result.stdout)
            if not ok:
                assert not result.stdout, (label, result.stdout)
            else:
                output = json.loads(result.stdout)
                assert output["signing_enabled"] is False, label
            passed += 1
            print(label + ": passed")
            return json.loads(result.stdout) if ok else None

        check("missing state never auto-provisions", invoke("challenge"), False)
        check("explicit provision", invoke("provision"), True)
        check("no reprovision", invoke("provision"), False)

        def challenge():
            return check("durable challenge", invoke("challenge"), True)["challenge"]

        c1 = challenge()
        req = request(c1, 1)
        forged = copy.deepcopy(req)
        forged["approvals"][0]["signature_hex"] = "00" * 3309
        check("forgery leaves nonce unconsumed", invoke("consume", forged), False)
        check("valid consumption after forgery", invoke("consume", req), True)
        check("replay after process restart", invoke("consume", req), False)
        check("same nonce fresh challenge", invoke("consume", request(challenge(), 1)), False)
        check("same challenge fresh nonce", invoke("consume", request(c1, 2)), False)
        check("unknown challenge", invoke("consume", request("ff" * 32, 2)), False)
        req2 = request(challenge(), 2)
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(lambda _: invoke("consume", req2), range(8)))
        assert sum(r.returncode == 0 for r in results) == 1
        assert all(not r.stdout for r in results if r.returncode != 0)
        passed += 1
        print("eight processes exactly one consumption: passed")
        check("concurrent winner durable", invoke("consume", req2), False)
        # Process death while holding the same advisory lock: kernel releases it.
        child = subprocess.run([sys.executable, "-c",
            "import fcntl,os,sys; f=open(sys.argv[1],'r+'); fcntl.flock(f,fcntl.LOCK_EX); os._exit(17)",
            str(state / "boundary.lock")], timeout=10)
        assert child.returncode == 17
        c3 = challenge()
        check("lock-holder process death leaves state intact", invoke("consume", request(c3, 3)), True)
        pending = state / "state.pending"
        pending.write_bytes(b"partial interrupted write")
        check("interrupted pending write fails closed", invoke("challenge"), False)
        # Harness removes synthetic pending artifact; runtime has no reset.
        pending.unlink()
        original = enrollment.read_bytes()
        enrollment.write_text(json.dumps({**pins, "policy_epoch": "1"}), encoding="utf-8")
        check("changed local enrollment denied", invoke("challenge"), False)
        enrollment.write_bytes(original)
        snapshot = (state / "state.json").read_bytes()
        (state / "state.json").write_bytes(b"corrupted")
        check("corrupt state denied", invoke("challenge"), False)
        (state / "state.json").write_bytes(snapshot)
        os.chmod(state / "state.json", 0o644)
        check("insecure state permissions denied", invoke("challenge"), False)
        os.chmod(state / "state.json", 0o600)
        req4 = request(challenge(), 4)
        check("persistent containment", invoke("contain"), True)
        check("contained consumption denied", invoke("consume", req4), False)
        check("contained challenge denied", invoke("challenge"), False)
        check("containment idempotent", invoke("contain"), True)
        check("no reset operation", invoke("reset"), False)
        (state / "state.json").unlink()
        check("missing enrolled state denied", invoke("challenge"), False)
        check("missing state cannot be reprovisioned", invoke("provision"), False)
        print(f"{passed} state checks passed")


if __name__ == "__main__":
    main()
