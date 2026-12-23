"""Authenticated fixture source snapshots, distinct from final evidence keys.

The source writer reads trusted local observations; its signature authenticates
provenance, not live Bitcoin facts or protection from a compromised source.
"""
import hashlib
import json
import time

from .domain_c_authorization import _hex, _positive_u64, _require

ROLES = ("policy", "chain", "runtime")
SOURCE_DOMAIN = b"ailee-domain-c-fixture-source/v1\x00"
MAX_AGE_MS = 30_000


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def snapshot_message(snapshot):
    _require(type(snapshot) is dict and set(snapshot) == {
        "role", "config_sha256", "receipt_sha256", "observed_at_ms", "local"},
        "invalid_source_snapshot")
    _require(snapshot["role"] in ROLES and type(snapshot["local"]) is dict,
             "invalid_source_role_or_claim")
    _hex(snapshot["config_sha256"], 32)
    _hex(snapshot["receipt_sha256"], 32)
    _positive_u64(snapshot["observed_at_ms"])
    raw = canonical(snapshot)
    _require(len(raw) <= 100_000, "source_snapshot_too_large")
    return SOURCE_DOMAIN + raw


def _current(snapshot, now):
    observed = _positive_u64(snapshot["observed_at_ms"])
    _require(0 <= now - observed <= MAX_AGE_MS, "source_snapshot_not_current")


def sign_snapshot(role, snapshot, key):
    """Only trusted local source launcher calls this; not an operator RPC."""
    from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey
    _require(isinstance(key, MLDSA65PrivateKey), "invalid_source_key")
    message = snapshot_message(snapshot)
    _require(snapshot["role"] == role, "wrong_source_role")
    start = time.time_ns() // 1_000_000
    _current(snapshot, start)
    sig = key.sign(message)
    key.public_key().verify(sig, message)
    end = time.time_ns() // 1_000_000
    _require(end >= start, "clock_rollback")
    _current(snapshot, end)
    return {"snapshot": snapshot, "signature_hex": sig.hex()}


def verify_snapshot(role, config, envelope, receipt_message, now):
    """Accept only a pinned role source and exact receipt/configuration context."""
    from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PublicKey
    _require(type(envelope) is dict and set(envelope) == {"snapshot", "signature_hex"},
             "invalid_source_envelope")
    snapshot = envelope["snapshot"]
    message = snapshot_message(snapshot)
    _require(snapshot["role"] == role == config["role"], "wrong_source_role")
    _require(snapshot["config_sha256"] == hashlib.sha256(canonical(config)).hexdigest()
             and snapshot["receipt_sha256"] == hashlib.sha256(receipt_message).hexdigest(),
             "source_context_mismatch")
    _current(snapshot, now)
    pub = MLDSA65PublicKey.from_public_bytes(_hex(config["source_keys"][role], 1952))
    pub.verify(_hex(envelope["signature_hex"], 3309), message)
    return snapshot["local"], snapshot["observed_at_ms"]
