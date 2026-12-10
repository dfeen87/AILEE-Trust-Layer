"""Public-only Domain C authorization reference; never releases Bitcoin signatures.

The enrollment and expected receipt must be supplied by the trusted local
execution boundary, not by the operator IPC request. Evidence attestations
authenticate claims, not their underlying truth. No persistent state or
trusted chain/policy evidence producer is implemented here.
"""
from dataclasses import dataclass
import hashlib
import hmac
import struct
import time
from typing import Tuple

from .domain_c_receipt import encode_presign_receipt, DomainCReceiptError

EVIDENCE_DOMAIN = b"ailee-btc-presign-evidence/v1\x00"
EVIDENCE_ROLES = ("policy", "chain", "runtime")
MAX_RECEIPT_TTL_MS = 60_000
MAX_EVIDENCE_AGE_MS = 30_000
PUBLIC_KEY_BYTES = 1952
SIGNATURE_BYTES = 3309
MAX_APPROVERS = 16


class DomainCAuthorizationError(ValueError):
    """A required public verification predicate failed."""


def _require(condition, code):
    if not condition:
        raise DomainCAuthorizationError(code)


def _hex(value, size):
    _require(type(value) is str and len(value) == 2 * size
             and all(c in "0123456789abcdef" for c in value), "invalid_hex")
    return bytes.fromhex(value)


def _positive_u64(value):
    _require(type(value) is int and 0 < value <= 2**64 - 1, "invalid_integer")
    return value


def pq_key_id(public_key_hex: str) -> str:
    """Fingerprint of exact raw ML-DSA-65 public-key bytes."""
    return hashlib.sha256(_hex(public_key_hex, PUBLIC_KEY_BYTES)).hexdigest()


@dataclass(frozen=True)
class PQApproval:
    key_id: str
    signature_hex: str


@dataclass(frozen=True)
class GovernanceEvidence:
    role: str
    observed_at_ms: int
    approval: PQApproval


@dataclass(frozen=True)
class AuthorizationEnrollment:
    """Trusted local pins; distinct keys across quorum and evidence roles."""

    reservation_keys: Tuple[str, ...]
    policy_key: str
    chain_key: str
    runtime_key: str
    quorum: int = 2

    def __post_init__(self):
        _require(type(self.reservation_keys) is tuple and
                 2 <= len(self.reservation_keys) <= MAX_APPROVERS, "invalid_registry")
        _require(type(self.quorum) is int and
                 2 <= self.quorum <= len(self.reservation_keys), "invalid_quorum")
        keys = (*self.reservation_keys, self.policy_key, self.chain_key, self.runtime_key)
        ids = tuple(pq_key_id(key) for key in keys)
        _require(len(set(ids)) == len(ids), "duplicate_or_overlapping_key")


@dataclass(frozen=True)
class AuthorizationVerification:
    """Evidence verification result only, deliberately not a signing permit."""

    receipt_sha256: str
    evaluated_at_ms: int
    verified_reservation_keys: Tuple[str, ...]
    verified_evidence_roles: Tuple[str, ...]


def evidence_message(receipt_message: bytes, role: str, observed_at_ms: int) -> bytes:
    """Role-specific affirmative attestation over the exact receipt and observation time."""
    _require(type(receipt_message) is bytes and 486 <= len(receipt_message) <= 549,
             "invalid_receipt_message")
    _require(type(role) is str and role in EVIDENCE_ROLES, "invalid_evidence_role")
    observed = _positive_u64(observed_at_ms)
    return (EVIDENCE_DOMAIN + bytes((EVIDENCE_ROLES.index(role) + 1,))
            + hashlib.sha256(receipt_message).digest() + struct.pack(">Q", observed))


def _host_time_ms() -> int:
    try:
        now = time.time_ns() // 1_000_000
        return _positive_u64(now)
    except Exception:
        raise DomainCAuthorizationError("clock_unavailable") from None


def _check_freshness(payload, evidence, now, high_water):
    _require(type(high_water) is int and 0 <= high_water <= 2**64 - 1,
             "invalid_clock_high_water")
    _require(now >= high_water, "clock_rollback")
    issued = int(payload["issued_at_ms"])
    expires = int(payload["expires_at_ms"])
    _require(issued <= now < expires, "receipt_not_current")
    _require(expires - issued <= MAX_RECEIPT_TTL_MS, "receipt_ttl_exceeded")
    for claim in evidence:
        observed = _positive_u64(claim.observed_at_ms)
        _require(issued <= observed <= now and now - observed <= MAX_EVIDENCE_AGE_MS,
                 "evidence_not_current")


def _load_public_keys(enrollment):
    # No external executable discovery, injected verifier, algorithm negotiation,
    # or classical fallback. This optional native backend must actually work.
    try:
        from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PublicKey
        keys = (*enrollment.reservation_keys, enrollment.policy_key,
                enrollment.chain_key, enrollment.runtime_key)
        return {pq_key_id(key): MLDSA65PublicKey.from_public_bytes(
            _hex(key, PUBLIC_KEY_BYTES)) for key in keys}
    except Exception:
        raise DomainCAuthorizationError("mldsa65_backend_or_key_unavailable") from None


def _verify(approval, message, allowed, keys):
    _require(type(approval) is PQApproval, "invalid_approval")
    _hex(approval.key_id, 32)
    _require(approval.key_id in allowed, "unpinned_or_wrong_role_key")
    signature = _hex(approval.signature_hex, SIGNATURE_BYTES)
    try:
        keys[approval.key_id].verify(signature, message)
    except Exception:
        raise DomainCAuthorizationError("invalid_mldsa65_signature") from None
    return approval.key_id


def verify_presign_authorization(
    enrollment: AuthorizationEnrollment,
    *,
    expected_payload: dict,
    received_payload: dict,
    reservation_approvals: Tuple[PQApproval, ...],
    evidence: Tuple[GovernanceEvidence, ...],
    trusted_clock_high_water_ms: int,
) -> AuthorizationVerification:
    """Verify pinned PQ quorum, distinct evidence roles, exact context, freshness.

    expected_payload and clock watermark MUST originate inside the trusted
    local boundary. They are not operator parameters in the future signer.
    This reference cannot establish actual chain/policy facts, consume a nonce,
    check containment atomically, or authorize a Bitcoin signature.
    """
    _require(type(enrollment) is AuthorizationEnrollment, "invalid_enrollment")
    try:
        expected = encode_presign_receipt(expected_payload)
        received = encode_presign_receipt(received_payload)
    except (DomainCReceiptError, ValueError, TypeError):
        raise DomainCAuthorizationError("invalid_receipt") from None
    _require(hmac.compare_digest(expected, received), "receipt_context_mismatch")
    # Decode temporal fields from a local snapshot, not from a mutable caller dict
    # after signature verification. The encoded message is the authoritative bytes.
    issued, expires = struct.unpack(">QQ", received[-49:-33])
    times = {"issued_at_ms": str(issued), "expires_at_ms": str(expires)}
    _require(type(reservation_approvals) is tuple and
             enrollment.quorum <= len(reservation_approvals) <= len(enrollment.reservation_keys),
             "insufficient_or_excess_approvals")
    _require(type(evidence) is tuple and len(evidence) == len(EVIDENCE_ROLES)
             and all(type(c) is GovernanceEvidence and type(c.role) is str for c in evidence),
             "invalid_evidence_set")
    _require({c.role for c in evidence} == set(EVIDENCE_ROLES), "missing_or_duplicate_evidence_role")
    start = _host_time_ms()
    _check_freshness(times, evidence, start, trusted_clock_high_water_ms)
    keys = _load_public_keys(enrollment)
    allowed = {pq_key_id(k) for k in enrollment.reservation_keys}
    verified = []
    for approval in reservation_approvals:
        key_id = _verify(approval, received, allowed, keys)
        _require(key_id not in verified, "duplicate_approval")
        verified.append(key_id)
    role_keys = dict(zip(EVIDENCE_ROLES, (
        enrollment.policy_key, enrollment.chain_key, enrollment.runtime_key)))
    for claim in evidence:
        message = evidence_message(received, claim.role, claim.observed_at_ms)
        _verify(claim.approval, message, {pq_key_id(role_keys[claim.role])}, keys)
    end = _host_time_ms()
    _check_freshness(times, evidence, end, max(start, trusted_clock_high_water_ms))
    return AuthorizationVerification(hashlib.sha256(received).hexdigest(), end,
                                     tuple(sorted(verified)), EVIDENCE_ROLES)
