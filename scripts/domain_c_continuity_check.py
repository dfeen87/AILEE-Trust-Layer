"""Dual-store continuity qualification; deliberately no hardware claim."""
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
        state, anchor, substitute = [root / n for n in ("state", "anchor", "other")]
        for path in (state, anchor, substitute):
            path.mkdir(mode=0o700)
        enrollment = root / "enrollment.json"

        def run(*args):
            return subprocess.run([exe, *map(str, args)], input="", text=True,
                                  capture_output=True, timeout=20)

        def accept(label, r):
            assert r.returncode == 0, (label, r.stderr)
            result = json.loads(r.stdout)
            assert result["signing_enabled"] is False
            print(label + ": passed")
            return result

        def deny(label, r, reason=None):
            assert r.returncode != 0 and not r.stdout, (label, r.stdout)
            if reason is not None:
                assert reason in r.stderr, (label, r.stderr)
            print(label + ": passed")

        identity = accept("initialize anchor", run("--anchor-init", anchor))["anchor_id"]
        deny("cannot reinitialize anchor", run("--anchor-init", anchor))
        accept("initialize alternate anchor", run("--anchor-init", substitute))
        pins["continuity_anchor_id"] = identity
        enrollment.write_text(json.dumps(pins), encoding="utf-8")

        def invoke(op, directory=anchor, local=state):
            return run(enrollment, local, op, directory)

        deny("no anchor argument", run(enrollment, state, "provision"))
        deny("alternate anchor identity", invoke("provision", substitute), "anchor_identity_mismatch")
        deny("same directory", invoke("provision", state), "anchor_and_state_must_be_separate")
        accept("bind anchor at sequence zero", invoke("provision"))
        st = state / "state.json"
        cp = anchor / "checkpoint.json"
        old_s, old_c = st.read_bytes(), cp.read_bytes()
        accept("advance challenge checkpoint", invoke("challenge"))
        new_s, new_c = st.read_bytes(), cp.read_bytes()
        checkpoint = json.loads(new_c)["record"]["checkpoint"]
        old_checkpoint = json.loads(old_c)["record"]["checkpoint"]
        assert checkpoint["sequence"] == old_checkpoint["sequence"] + 1
        assert checkpoint["previous_state_digest"] == old_checkpoint["state_digest"]
        st.write_bytes(old_s)
        deny("valid state snapshot rollback", invoke("challenge"), "continuity_mismatch")
        st.write_bytes(new_s)
        cp.write_bytes(old_c)
        deny("valid anchor snapshot rollback", invoke("challenge"), "continuity_mismatch")
        cp.write_bytes(new_c)
        # Same-sequence modification with recomputed local checksum.
        altered = json.loads(new_s)
        altered["state"]["high_water"] += 1
        altered["state"]["clock_latest"]["wall_ms"] += 1
        body = json.dumps(altered["state"], separators=(",", ":")).encode()
        altered["checksum"] = hashlib.sha256(
            b"ailee-domain-c-local-state/v1\x00" + body).hexdigest()
        st.write_text(json.dumps(altered, separators=(",", ":")))
        deny("same-sequence valid-checksum fork", invoke("challenge"), "continuity_mismatch")
        st.write_bytes(new_s)
        pending = anchor / "checkpoint.pending"
        pending.write_bytes(b"partial checkpoint")
        deny("interrupted anchor write", invoke("challenge"), "interrupted_anchor_update")
        pending.unlink()
        cp.unlink()
        deny("missing checkpoint", invoke("challenge"))
        deny("missing checkpoint cannot reinitialize", run("--anchor-init", anchor))
        cp.write_bytes(new_c)
        cp.chmod(0o600)
        cp.chmod(0o644)
        deny("insecure checkpoint permissions", invoke("challenge"))
        cp.chmod(0o600)
        empty = root / "new-state"
        empty.mkdir(mode=0o700)
        deny("bound anchor refuses new state", invoke("provision", local=empty), "anchor_already_bound")
        accept("containment checkpoint", invoke("contain"))
        contained_s, contained_c = st.read_bytes(), cp.read_bytes()
        assert json.loads(contained_c)["record"]["checkpoint"]["contained"] is True
        st.write_bytes(new_s)
        deny("pre-containment state rollback", invoke("challenge"), "continuity_mismatch")
        st.write_bytes(contained_s)
        deny("contained even after restart", invoke("challenge"), "contained")
        # Explicitly demonstrate scope: restoring BOTH stores defeats local
        # continuity. This test has no signatures, only synthetic challenges.
        st.write_bytes(new_s)
        cp.write_bytes(new_c)
        accept("documented simultaneous rollback limitation", invoke("challenge"))
        print("dual-store reference checks completed; external protection is mandatory")


if __name__ == "__main__":
    main()
