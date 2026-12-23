"""Native custody qualification with ephemeral regtest keys; never fund them."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

from coincurve import PrivateKey
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey

from ailee.domains.wallet_governance.domain_c_descriptor import build_domain_c_descriptor


def main():
    exe = str(Path(sys.argv[1]).resolve())
    roles = [PrivateKey().public_key_xonly.format().hex() for _ in range(4)]
    pq = [MLDSA65PrivateKey.generate().public_key().public_bytes_raw().hex() for _ in range(5)]
    config = {"network": "regtest", "wallet_id": "custody-regtest-preview",
              "policy_epoch": "1", "policy_commitment_sha256": "ab" * 32,
              "operator_key": roles[0], "recovery_keys": roles[1:],
              "reservation_keys": pq[:2], "policy_key": pq[2], "chain_key": pq[3],
              "runtime_key": pq[4], "quorum": 2}

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "config.json"
        directory = root / "custody"
        directory.mkdir(mode=0o700)

        def write_config(value):
            path.write_text(json.dumps(value), encoding="utf-8")
            path.chmod(0o600)

        write_config(config)

        def invoke(op, dest=directory, cfg=path):
            return subprocess.run([exe, str(cfg), str(dest), op], text=True,
                                  capture_output=True, timeout=20)

        def positive(result):
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)

        def deny(result):
            assert result.returncode != 0 and not result.stdout, (result.stdout, result.stderr)

        deny(invoke("status"))
        for op in ("sign", "sign_digest", "export_key", "reset", "delete", "import_key"):
            deny(invoke(op))
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: invoke("provision"), range(8)))
        assert sum(r.returncode == 0 for r in results) == 1
        for r in results:
            if r.returncode:
                deny(r)
        public = positive(next(r for r in results if r.returncode == 0))
        key = directory / "enforcer.key"
        manifest = directory / "enrollment.json"
        assert public["signing_enabled"] is False
        assert public["network"] == "regtest"
        assert public["role_keys"][1:] == roles
        assert public["config_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert public["domain_c_key_id"] == hashlib.sha256(
            bytes.fromhex(public["role_keys"][0])).hexdigest()
        d = build_domain_c_descriptor(public["role_keys"][0], roles[0], tuple(roles[1:]))
        for field in ("canonical_descriptor", "descriptor_sha256", "operational_tapleaf_hash",
                      "script_pubkey_hex", "operational_control_block_hex"):
            assert public[field] == getattr(d, field), field
        for f in (key, manifest, directory / "custody.lock"):
            assert stat.S_IMODE(f.stat().st_mode) == 0o600
        # Controlled harness only: inspect the generated key to independently
        # verify key/manifest binding. The executable never exports it.
        secret = key.read_bytes()
        assert len(secret) == 32
        assert PrivateKey(secret).public_key_xonly.format().hex() == public["role_keys"][0]
        assert secret.hex() not in json.dumps(public)
        assert positive(invoke("status")) == public
        deny(invoke("provision"))
        print("one-time concurrent provisioning and independent descriptor/key binding passed")

        key.write_bytes(PrivateKey().secret)
        deny(invoke("status"))
        key.write_bytes(secret)
        key.chmod(0o644)
        deny(invoke("status"))
        key.chmod(0o600)
        alt = directory / "hardlink"
        os.link(key, alt)
        deny(invoke("status"))
        alt.unlink()
        key.rename(alt)
        key.symlink_to(alt)
        deny(invoke("status"))
        key.unlink()
        alt.rename(key)
        original = manifest.read_bytes()
        manifest.write_text(json.dumps({**public, "domain_c_key_id": "ff" * 32}))
        deny(invoke("status"))
        manifest.write_bytes(original)
        write_config({**config, "policy_epoch": "2"})
        deny(invoke("status"))
        write_config(config)
        path.chmod(0o644)
        deny(invoke("status"))
        path.chmod(0o600)
        directory.chmod(0o755)
        deny(invoke("status"))
        directory.chmod(0o700)
        assert positive(invoke("status")) == public
        print("substitution, permission, hardlink, symlink and config pin controls passed")

        # Invalid configurations must not initialize a fresh store.
        for label, candidate in [
            ("mainnet", {**config, "network": "mainnet"}),
            ("role collision", {**config, "recovery_keys": [roles[0], *roles[2:]]}),
            ("invalid curve", {**config, "operator_key": "ff" * 32}),
            ("duplicate pq", {**config, "chain_key": config["policy_key"]}),
            ("quorum", {**config, "quorum": 1}),
        ]:
            dest = root / label
            dest.mkdir(mode=0o700)
            write_config(candidate)
            deny(invoke("provision", dest))
            assert not list(dest.iterdir())
        write_config(config)
        key.unlink()
        deny(invoke("status"))
        deny(invoke("provision"))
        # Interrupted provisioning leaves a permanent marker, never reinitializes.
        dest = root / "interrupted"
        dest.mkdir(mode=0o700)
        (dest / "custody.lock").touch(mode=0o600)
        deny(invoke("status", dest))
        deny(invoke("provision", dest))
        print("invalid enrollment, missing secret, interrupted provision and no export/sign/reset controls passed")


if __name__ == "__main__":
    main()
