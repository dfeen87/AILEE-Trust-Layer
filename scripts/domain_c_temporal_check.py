"""Synthetic persisted clock-fault tests; never modify the system clock."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey
from tests.test_domain_c_receipt import VECTOR


def main():
    exe = sys.argv[1]
    keys = [MLDSA65PrivateKey.generate().public_key().public_bytes_raw().hex()
            for _ in range(5)]
    pins = {k: VECTOR[k] for k in (
        "wallet_id", "descriptor_sha256", "operational_tapleaf_hash",
        "domain_c_key_id", "policy_commitment_sha256", "policy_epoch")}
    pins.update(quorum=2, reservation_keys=keys[:2], policy_key=keys[2],
                chain_key=keys[3], runtime_key=keys[4])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        state = root / "state"
        state.mkdir(mode=0o700)
        enrollment = root / "enrollment.json"
        enrollment.write_text(json.dumps(pins), encoding="utf-8")

        def invoke(op):
            return subprocess.run([exe, str(enrollment), str(state), op],
                                  input="", text=True, capture_output=True, timeout=20)

        def accept(op):
            result = invoke(op)
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)

        def deny(op, reason):
            result = invoke(op)
            assert result.returncode != 0 and not result.stdout, result.stdout
            assert reason in result.stderr, result.stderr

        accept("provision")
        accept("challenge")
        path = state / "state.json"
        original = path.read_bytes()
        baseline = json.loads(original)

        def inject(change):
            env = copy.deepcopy(baseline)
            change(env["state"])
            raw = json.dumps(env["state"], separators=(",", ":")).encode()
            env["checksum"] = hashlib.sha256(
                b"ailee-domain-c-local-state/v1\x00" + raw).hexdigest()
            path.write_text(json.dumps(env, separators=(",", ":")))

        def new_boot(s):
            for name in ("clock_origin", "clock_latest"):
                s[name]["boot_id"] = "00000000-0000-0000-0000-000000000000"

        inject(new_boot)
        deny("challenge", "boot_identity_changed")
        inject(lambda s: s.update(sequence=s["sequence"] + 1))
        deny("challenge", "state_sequence_cardinality_mismatch")

        def invalid_challenge_boot(s):
            challenge = next(iter(s["challenges"].values()))
            challenge["issued_boot_ms"] = s["clock_latest"]["boot_ms"] + 1
            challenge["expires_boot_ms"] = challenge["issued_boot_ms"] + 60_000

        inject(invalid_challenge_boot)
        deny("challenge", "invalid_challenge_state")

        def shift_wall(s, delta):
            for name in ("clock_origin", "clock_latest"):
                s[name]["wall_ms"] += delta
            s["high_water"] += delta
            for challenge in s["challenges"].values():
                challenge["issued"] += delta
                challenge["expires"] += delta

        inject(lambda s: shift_wall(s, 60_000))
        deny("challenge", "clock_rollback")
        inject(lambda s: shift_wall(s, -60_000))
        deny("challenge", "clock_divergence")
        path.write_bytes(original)
        accept("challenge")
        inject(new_boot)
        assert accept("contain")["contained"] is True
        deny("challenge", "contained")
        print("boot change, rollback, forward divergence, restart and clock-independent containment passed")


if __name__ == "__main__":
    main()
