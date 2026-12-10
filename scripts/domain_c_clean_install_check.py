"""Qualify installed artifacts outside the repository, never real funds."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args, cwd, env, **kwargs):
    return subprocess.run([str(a) for a in args], cwd=cwd, env=env, check=True, **kwargs)


def one(directory, pattern):
    paths = list(directory.glob(pattern))
    assert len(paths) == 1, paths
    return paths[0]


def main():
    repo, root, wheels, release = map(lambda p: Path(p).resolve(), sys.argv[1:])
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PIP_INDEX_URL",
                 "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS"):
        env.pop(name, None)
    env.update(PYTHONNOUSERSITE="1", PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
               CARGO_NET_OFFLINE="true")
    report = {"schema": 1, "profile": "synthetic-regtest-only", "checks": []}
    report_path = root / "clean-installation-report.json"

    def record(label, **data):
        report["checks"].append({"check": label, "passed": True, **data})
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    with tempfile.TemporaryDirectory(prefix="ailee-install-") as tmp:
        work = Path(tmp)
        dist = work / "dist"
        dist.mkdir()
        builder = work / "builder"
        run([sys.executable, "-m", "venv", builder], work, env)
        build_python = builder / "bin/python"
        # Build-only tools are version-pinned; wheel hashes are recorded,
        # not independently pinned in this experiment.
        run([build_python, "-m", "pip", "--isolated", "install", "--no-index",
             "--find-links", wheels, "--no-deps", "setuptools==75.8.0",
             "wheel==0.45.1", "packaging==26.4"], work, env)
        run([build_python, "setup.py", "sdist", "--dist-dir", dist,
             "bdist_wheel", "--dist-dir", dist], repo, env)
        original = one(dist, "*.whl")
        sdist = one(dist, "*.tar.gz")
        with zipfile.ZipFile(original) as archive:
            names = set(archive.namelist())
            for name in ("domain_c_receipt.mjs", "domain_b_approver_daemon.mjs",
                         "domain_c_installation.py", "domain_c_evidence_producer.py",
                         "domain_c_evidence_source.py"):
                assert "ailee/domains/wallet_governance/" + name in names, name
        extracted = work / "source"
        extracted.mkdir()
        with tarfile.open(sdist) as archive:
            for member in archive.getmembers():
                path = Path(member.name)
                assert not path.is_absolute() and ".." not in path.parts
                assert member.isfile() or member.isdir()
            archive.extractall(extracted, filter="data")
        source = one(extracted, "*")
        crate = source / "rust/domain-c-pq-preview"
        for name in ("Cargo.toml", "Cargo.lock", "Cargo.lock.sha256", "src/main.rs",
                     "src/custody_shared.rs", "src/ipc.rs"):
            assert (crate / name).is_file(), name
        assert sha(crate / "Cargo.lock") == sha(root / "Cargo.lock")
        assert not (crate / "target").exists()
        run(["cargo", "check", "--frozen", "--all-targets"], crate, env)
        rebuilt = work / "rebuilt"
        rebuilt.mkdir()
        run([build_python, "setup.py", "bdist_wheel", "--dist-dir", rebuilt], source, env)
        rebuilt_wheel = one(rebuilt, "*.whl")
        record("wheel_and_sdist_contents_and_frozen_native_source_check",
               wheel_sha256=sha(original), sdist_sha256=sha(sdist),
               rebuilt_wheel_sha256=sha(rebuilt_wheel))

        # Install exact release executables from the clean comparison.
        bundle = work / "bin"
        bundle.mkdir(mode=0o700)
        comparison = json.loads((root / "clean-build-comparison.json").read_text())
        assert comparison["byte_identical"]
        binary_hashes = comparison["builds"][1]
        for name, expected in binary_hashes.items():
            shutil.copy2(release / name, bundle / name)
            assert sha(bundle / name) == expected
        manifest = bundle / "manifest.json"
        manifest.write_text(json.dumps({"schema": 1, "profile": "synthetic-regtest-only",
                                        "commit": comparison["commit"],
                                        "binaries_sha256": binary_hashes},
                                       sort_keys=True, separators=(",", ":")))
        pin = sha(manifest)
        record("release_bundle_identity", manifest_sha256=pin, binaries_sha256=binary_hashes)
        for label, wheel in (("wheel", original), ("sdist_rebuilt_wheel", rebuilt_wheel)):
            venv = work / label
            run([sys.executable, "-m", "venv", venv], work, env)
            py = venv / "bin/python"
            run([py, "-m", "pip", "--isolated", "install", "--no-index",
                 "--find-links", wheels, "--require-hashes", "-r",
                 root / "qualification-wheel-candidate.lock"], work, env)
            run([py, "-m", "pip", "--isolated", "install", "--no-index",
                 "--no-deps", wheel], work, env)
            run([py, "-m", "pip", "check"], work, env)
            run([py, "-I", "-c",
                 "import ailee, pathlib, sys; "
                 "from ailee.domains.wallet_governance import PSBTGovernanceAdapter; "
                 "assert pathlib.Path(ailee.__file__).resolve().is_relative_to(pathlib.Path(sys.prefix)); "
                 "from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey; "
                 "k=MLDSA65PrivateKey.generate(); k.public_key().verify(k.sign(b'install'), b'install')"],
                work, env)

            def preflight(expected=pin, success=True):
                r = subprocess.run([str(py), "-I", "-m",
                                    "ailee.domains.wallet_governance.domain_c_installation",
                                    str(bundle), expected], cwd=work, env=env,
                                   text=True, capture_output=True, timeout=20)
                if success:
                    assert r.returncode == 0, r.stderr
                    result = json.loads(r.stdout)
                    assert result["installation_verified"] and not result["signing_enabled"]
                else:
                    assert r.returncode != 0 and not r.stdout, r.stdout

            preflight()
            preflight("00" * 32, False)
            native = bundle / "ailee-domain-c-pq-preview"
            saved = native.with_suffix(".saved")
            native.rename(saved)
            try:
                preflight(success=False)
                native.write_bytes(b"not an executable")
                native.chmod(0o700)
                preflight(success=False)
                native.unlink()
                native.symlink_to(saved)
                preflight(success=False)
            finally:
                native.unlink(missing_ok=True)
                saved.rename(native)
            preflight()
            # Missing enrollment may not implicitly create state.
            absent = work / "missing-enrollment.json"
            r = subprocess.run([str(native), str(absent)], cwd=work, env=env,
                               input="", text=True, capture_output=True, timeout=20)
            assert r.returncode != 0 and not r.stdout and not absent.exists()
            record(label + "_isolated_install_and_negative_startup_checks")

            if label == "wheel":
                # Copy only test harnesses, never the package source. Imports
                # come from the installed wheel; child launchers use the
                # same installed interpreter.
                harness = work / "harness"
                harness.mkdir()
                shutil.copytree(repo / "scripts", harness / "scripts",
                                ignore=shutil.ignore_patterns("__pycache__"))
                shutil.copytree(repo / "tests", harness / "tests",
                                ignore=shutil.ignore_patterns("__pycache__"))
                test_env = dict(env, PYTHONPATH=str(harness))
                run([py, harness / "scripts/domain_c_integrated_fixture_check.py",
                     native, bundle / "ailee-domain-c-schnorr-preview",
                     root / "installed-falsification.jsonl"], harness, test_env)
                records = [json.loads(line) for line in
                           (root / "installed-falsification.jsonl").read_text().splitlines()]
                assert len(records) == 67 and all(r["passed"] for r in records)
                record("installed_release_integrated_falsification", trials=len(records))

        # Minimal clean environment with no optional crypto dependencies.
        empty = work / "no-crypto"
        run([sys.executable, "-m", "venv", empty], work, env)
        py = empty / "bin/python"
        run([py, "-m", "pip", "--isolated", "install", "--no-index", "--no-deps", original],
            work, env)
        r = subprocess.run([str(py), "-I", "-m",
                            "ailee.domains.wallet_governance.domain_c_installation",
                            str(bundle), pin], cwd=work, env=env,
                           capture_output=True, text=True, timeout=20)
        assert r.returncode != 0 and not r.stdout
        record("missing_crypto_dependencies_fail_closed")
    report["qualified"] = True
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
