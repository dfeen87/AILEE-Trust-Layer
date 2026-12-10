"""Generate a checked dependency inventory and unsigned CI build provenance."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(sys.argv[1]).resolve()
    lock = root / "Cargo.lock"
    packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    metadata = json.loads((root / "dependency-metadata.json").read_text())
    registry = "registry+https://github.com/rust-lang/crates.io-index"
    direct = {"bitcoin": "0.32.7", "ml-dsa": "0.1.2", "serde": "1.0.228",
              "serde_json": "1.0.145", "sha2": "0.10.9"}
    by_id = {(p["name"], p["version"]): p for p in metadata["packages"]}
    assert len(by_id) == len(packages)
    inventory = []
    for p in packages:
        m = by_id[(p["name"], p["version"])]
        if p["name"] == "ailee-domain-c-pq-preview":
            assert p.get("source") is None and m["source"] is None
        else:
            assert p["source"] == m["source"] == registry
            assert re.fullmatch("[0-9a-f]{64}", p["checksum"])
        inventory.append({"name": p["name"], "version": p["version"],
                          "source": p.get("source"), "checksum": p.get("checksum"),
                          "license": m.get("license"), "repository": m.get("repository"),
                          "dependencies": p.get("dependencies", []),
                          "build_script": any("custom-build" in t["kind"] for t in m["targets"])})
    assert all((name, version) in by_id for name, version in direct.items())
    (root / "dependency-inventory.json").write_text(json.dumps({
        "schema": 1, "package_count": len(inventory), "packages": inventory,
    }, indent=2, sort_keys=True) + "\n")
    binaries = ["ailee-domain-c-pq-preview", "ailee-domain-c-schnorr-preview",
                "ailee-domain-c-custody-preview"]
    provenance = {
        "schema": 1,
        "kind": "unsigned-ci-build-record",
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "workflow_run": os.environ.get("GITHUB_RUN_ID"),
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True).strip(),
        "cargo": subprocess.check_output(["cargo", "-V"], text=True).strip(),
        "lock_sha256": sha(lock),
        "manifest_sha256": sha(root / "Cargo.toml"),
        "inventory_sha256": sha(root / "dependency-inventory.json"),
        "binaries_sha256": {name: sha(root / "target" / "debug" / name) for name in binaries},
    }
    (root / "build-provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print(f"Checked {len(inventory)} package records and recorded {len(binaries)} executable digests")


if __name__ == "__main__":
    main()
