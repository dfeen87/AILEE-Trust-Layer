"""Installed Domain C research bundle integrity preflight.

A trusted supervisor supplies the expected manifest digest independently.
This checks artifact identity, not authenticity of the publisher or OS isolation.
"""
import hashlib
import hmac
import json
import os
from pathlib import Path
import stat
import sys

BINARIES = ("ailee-domain-c-pq-preview", "ailee-domain-c-schnorr-preview",
            "ailee-domain-c-custody-preview")


def _read(path, limit, executable=False):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        meta = os.fstat(stream.fileno())
        if (not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.geteuid()
                or meta.st_nlink != 1 or meta.st_mode & 0o022
                or (executable and not meta.st_mode & 0o100)
                or meta.st_size > limit):
            raise ValueError("unsafe_installation_file")
        raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("installation_file_too_large")
        return raw


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_manifest_key")
        result[key] = value
    return result


def verify_bundle(directory, expected_manifest_sha256):
    if sys.platform != "linux":
        raise ValueError("unsupported_installation_platform")
    directory = Path(directory)
    if not directory.is_absolute():
        raise ValueError("absolute_installation_path_required")
    meta = directory.lstat()
    if (not stat.S_ISDIR(meta.st_mode) or meta.st_uid != os.geteuid()
            or meta.st_mode & 0o022):
        raise ValueError("unsafe_installation_directory")
    raw = _read(directory / "manifest.json", 32_768)
    if not hmac.compare_digest(_digest(raw), expected_manifest_sha256):
        raise ValueError("installation_manifest_mismatch")
    manifest = json.loads(raw, object_pairs_hook=_unique)
    if (type(manifest) is not dict or set(manifest) != {
            "schema", "profile", "commit", "binaries_sha256"}
            or manifest["schema"] != 1
            or manifest["profile"] != "synthetic-regtest-only"
            or type(manifest["binaries_sha256"]) is not dict
            or set(manifest["binaries_sha256"]) != set(BINARIES)):
        raise ValueError("unsupported_installation_manifest")
    for name in BINARIES:
        actual = _digest(_read(directory / name, 100_000_000, executable=True))
        if not hmac.compare_digest(actual, manifest["binaries_sha256"][name]):
            raise ValueError("installation_binary_mismatch")
    # Dependency availability is checked before approval; no fallback backend.
    from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey
    from ecdsa import SECP256k1
    if MLDSA65PrivateKey is None or SECP256k1 is None:
        raise ValueError("required_crypto_backend_missing")
    return manifest


def main():
    try:
        if len(sys.argv) != 3:
            raise ValueError("unsupported_invocation")
        verify_bundle(sys.argv[1], sys.argv[2])
        print(json.dumps({"installation_verified": True, "fixture_only": True,
                          "authorization_granted": False, "signing_enabled": False}))
    except Exception:
        print("installation_preflight_denied", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
