"""Compare two clean offline release builds on the same CI runner."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile


BINARIES = ("ailee-domain-c-pq-preview", "ailee-domain-c-schnorr-preview",
            "ailee-domain-c-custody-preview")


def run(args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(sys.argv[1]).resolve()
    repo = Path(run(["git", "rev-parse", "--show-toplevel"], cwd=root))
    env = os.environ.copy()
    env.update(CARGO_NET_OFFLINE="true", CARGO_INCREMENTAL="0",
               SOURCE_DATE_EPOCH=run(["git", "show", "-s", "--format=%ct", "HEAD"], cwd=repo),
               LC_ALL="C", TZ="UTC")
    # Explicitly control flags, and use the same canonical target path in
    # each build so path differences do not masquerade as dependency drift.
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    with tempfile.TemporaryDirectory(prefix="domain-c-rebuild-") as tmp:
        target = Path(tmp) / "target"
        env["CARGO_TARGET_DIR"] = str(target)
        cargo_home = Path(env.get("CARGO_HOME", str(Path.home() / ".cargo"))).resolve()
        env["RUSTFLAGS"] = (f"--remap-path-prefix={repo}=/src "
                            f"--remap-path-prefix={cargo_home}=/cargo "
                            f"--remap-path-prefix={target}=/target")
        builds = []
        for _ in range(2):
            if target.exists():
                shutil.rmtree(target)
            subprocess.run(["cargo", "build", "--release", "--frozen", "--bins"],
                           cwd=root, env=env, check=True)
            builds.append({name: sha(target / "release" / name) for name in BINARIES})
        result = {
            "schema": 1, "scope": "two clean builds on one runner",
            "commit": run(["git", "rev-parse", "HEAD"], cwd=repo),
            "lock_sha256": sha(root / "Cargo.lock"),
            "rustc": run(["rustc", "-Vv"]), "cargo": run(["cargo", "-V"]),
            "cc": run(["cc", "--version"]), "ld": run(["ld", "--version"]),
            "python": sys.version, "platform": platform.platform(),
            "runner_image": os.environ.get("ImageOS"),
            "runner_image_version": os.environ.get("ImageVersion"),
            "source_date_epoch": env["SOURCE_DATE_EPOCH"],
            "builds": builds, "byte_identical": builds[0] == builds[1],
        }
        (root / "clean-build-comparison.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n")
        if not result["byte_identical"]:
            raise RuntimeError("clean release builds differ")
        if len(sys.argv) == 3:
            destination = Path(sys.argv[2]).resolve()
            destination.mkdir(mode=0o700, exist_ok=False)
            for name in BINARIES:
                shutil.copy2(target / "release" / name, destination / name)
                if sha(destination / name) != builds[1][name]:
                    raise RuntimeError("release binary copy mismatch")
        print("All three release binary hashes match across two clean builds")


if __name__ == "__main__":
    main()
