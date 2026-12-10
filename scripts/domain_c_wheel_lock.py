"""Create candidate wheel hash lock; verify exact pinned distribution set."""
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile
from email.parser import BytesParser


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def main():
    root = Path(sys.argv[1]).resolve()
    wheels = Path(sys.argv[2]).resolve()
    pins = {}
    for line in (root / "qualification-requirements.txt").read_text().splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        name, version = line.split("==")
        name = normalize(name)
        if name in pins:
            raise ValueError("duplicate pin")
        pins[name] = version
    records = {}
    for wheel in sorted(wheels.iterdir()):
        if not wheel.is_file() or wheel.suffix != ".whl":
            raise ValueError("unexpected wheelhouse entry")
        with zipfile.ZipFile(wheel) as archive:
            metadata = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
            if len(metadata) != 1:
                raise ValueError("unexpected wheel metadata")
            msg = BytesParser().parsebytes(archive.read(metadata[0]))
        name = normalize(msg["Name"])
        version = msg["Version"]
        if name in records or pins.get(name) != version:
            raise ValueError("unapproved wheel identity")
        records[name] = {"name": name, "version": version, "filename": wheel.name,
                         "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest()}
    if set(records) != set(pins):
        raise ValueError("missing or excess wheels")
    lock = "".join(f"{n}=={r['version']} --hash=sha256:{r['sha256']}\n"
                   for n, r in sorted(records.items()))
    candidate = root / "qualification-wheel-candidate.lock"
    candidate.write_text(lock, encoding="utf-8")
    (root / "qualification-wheel-inventory.json").write_text(
        json.dumps({"schema": 1, "scope": "cp311-linux-x86_64",
                    "wheels": list(records.values())}, indent=2, sort_keys=True) + "\n")
    committed = root / "qualification-wheels.lock"
    if not committed.is_file() or committed.read_bytes() != candidate.read_bytes():
        raise ValueError("wheel lock mismatch")
    print(f"Verified {len(records)} exact-version wheel identities")


if __name__ == "__main__":
    main()
