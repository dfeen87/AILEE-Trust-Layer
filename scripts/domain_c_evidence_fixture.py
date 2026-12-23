"""Trusted local fixture authority launcher. Request cannot choose role or files."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import stat
import sys

from cryptography.hazmat.primitives.serialization import load_pem_private_key

from ailee.domains.wallet_governance.domain_c_evidence_producer import produce
from ailee.domains.wallet_governance.domain_c_evidence_source import sign_snapshot


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


def load_json(raw):
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))


def private_read(path, limit):
    # Trusted parent directories and same-user isolation are deployment assumptions.
    path = Path(path)
    if not path.is_absolute():
        raise ValueError("absolute_path_required")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_mode & 0o077 or info.st_nlink != 1):
            raise ValueError("insecure_local_file")
        raw = file.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("local_file_too_large")
        return raw


def main():
    if sys.platform != "linux":
        raise ValueError("unsupported_invocation")
    if len(sys.argv) == 5 and sys.argv[1] == "--source":
        # Trusted administrative invocation; never read a source claim from stdin.
        role, snapshot_path, key_path = sys.argv[2:]
        snapshot = load_json(private_read(snapshot_path, 100_000))
        key = load_pem_private_key(private_read(key_path, 16_384), password=None)
        print(json.dumps(sign_snapshot(role, snapshot, key), separators=(",", ":")))
        return
    if len(sys.argv) != 6:
        raise ValueError("unsupported_invocation")
    role, config_path, key_path, snapshot_path, config_digest = sys.argv[1:]
    config_bytes = private_read(config_path, 100_000)
    if not hmac.compare_digest(hashlib.sha256(config_bytes).hexdigest(), config_digest):
        raise ValueError("config_pin_mismatch")
    config = load_json(config_bytes)
    snapshot = load_json(private_read(snapshot_path, 120_000))
    key = load_pem_private_key(private_read(key_path, 16_384), password=None)
    raw = sys.stdin.buffer.read(400_001)
    if len(raw) > 400_000:
        raise ValueError("request_too_large")
    result = produce(role, config, snapshot, key, load_json(raw))
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Never print private keys, local configuration or untrusted exceptions.
        print("fixture_evidence_denied", file=sys.stderr)
        sys.exit(1)
