# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Frozen concrete schema and canonical serialization for Game AI Governance.

All records are strictly typed, bounded, and deeply immutable. No network I/O,
filesystem writes, ambient clocks, randomness, or external runtime dependencies
exist in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from hashlib import sha256
import json
import re
from types import MappingProxyType
from typing import Any, Dict, Literal, Mapping, Optional, Tuple


SCHEMA_VERSION = "1.0.0"
EVALUATOR_VERSION = "game_ai.evaluator.v1"
DEFAULT_POLICY_VERSION = "policy-v1.0"

MAX_ID_LEN = 128
MAX_TEXT_LEN = 256
MAX_LIST_LEN = 64
MAX_MAP_ENTRIES = 64
MAX_JSON_BYTES = 65_536
MAX_DEPTH = 8
MAX_INT = 2**63 - 1
MIN_INT = -(2**63)

INVARIANT_IDS: Tuple[str, ...] = tuple(f"GAI-{idx:02d}" for idx in range(1, 15))
ALLOWED_MUTATION_KINDS: Tuple[str, ...] = (
    "resource_delta",
    "ownership_transfer",
    "ability_effect",
    "state_update",
)
ALLOWED_IDENTITY_STATUSES: Tuple[str, ...] = ("ACTIVE", "REVOKED", "SUSPENDED")

_IDENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}\Z")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


class SchemaError(ValueError):
    """Controlled schema validation failure; never echoes untrusted payloads."""


def _require(condition: bool, message: str = "invalid game_ai schema value") -> None:
    if not condition:
        raise SchemaError(message)


def _require_bool(value: Any, name: str = "flag") -> bool:
    _require(type(value) is bool, f"{name} must be a bool")
    return value


def _require_int(
    value: Any,
    *,
    min_value: int = 0,
    max_value: int = MAX_INT,
    name: str = "integer",
) -> int:
    _require(
        type(value) is int and min_value <= value <= max_value,
        f"{name} must be a bounded int",
    )
    return value


def _require_ident(value: Any, name: str = "identifier") -> str:
    _require(
        type(value) is str
        and 1 <= len(value) <= MAX_ID_LEN
        and _IDENT_RE.fullmatch(value) is not None,
        f"{name} must be a valid bounded identifier",
    )
    return value


def _require_optional_ident(value: Any, name: str = "identifier") -> Optional[str]:
    if value is None:
        return None
    return _require_ident(value, name)


def _require_text(value: Any, name: str = "text") -> str:
    _require(type(value) is str and len(value) <= MAX_TEXT_LEN, f"{name} exceeds bounds")
    _require(
        all(32 <= ord(ch) <= 126 for ch in value),
        f"{name} must be printable ASCII",
    )
    return value


def _require_digest(
    value: Any, *, allow_empty: bool = False, name: str = "digest"
) -> str:
    _require(type(value) is str, f"{name} must be a str")
    if allow_empty and value == "":
        return ""
    _require(
        _SHA256_RE.fullmatch(value) is not None,
        f"{name} must be a 64-char lowercase hex sha256 digest",
    )
    return value


def _require_ident_tuple(
    values: Any,
    *,
    from_sequence: bool = False,
    sort_unique: bool = True,
    name: str = "identifiers",
) -> Tuple[str, ...]:
    if from_sequence:
        _require(type(values) is list or type(values) is tuple, f"{name} must be a sequence")
    else:
        _require(type(values) is tuple, f"{name} must be a tuple")
    _require(len(values) <= MAX_LIST_LEN, f"{name} exceeds max length")
    validated = [_require_ident(item, name) for item in values]
    if sort_unique:
        return tuple(sorted(set(validated)))
    return tuple(validated)


def _empty_mapping() -> MappingProxyType:
    return MappingProxyType({})


def _freeze_int_mapping(
    value: Any, *, min_value: int = 0, name: str = "mapping"
) -> MappingProxyType:
    _require(
        type(value) is dict or type(value) is MappingProxyType,
        f"{name} must be a dict or MappingProxyType",
    )
    _require(len(value) <= MAX_MAP_ENTRIES, f"{name} exceeds max entries")
    cleaned: Dict[str, int] = {}
    for k in sorted(value.keys(), key=lambda item: str(item)):
        key = _require_ident(k, f"{name}.key")
        val = _require_int(value[k], min_value=min_value, name=f"{name}.value")
        cleaned[key] = val
    return MappingProxyType(cleaned)


def _freeze_str_mapping(value: Any, *, name: str = "mapping") -> MappingProxyType:
    _require(
        type(value) is dict or type(value) is MappingProxyType,
        f"{name} must be a dict or MappingProxyType",
    )
    _require(len(value) <= MAX_MAP_ENTRIES, f"{name} exceeds max entries")
    cleaned: Dict[str, str] = {}
    for k in sorted(value.keys(), key=lambda item: str(item)):
        key = _require_ident(k, f"{name}.key")
        val = _require_ident(value[k], f"{name}.value")
        cleaned[key] = val
    return MappingProxyType(cleaned)


def _freeze_json_value(value: Any, *, depth: int = 0) -> Any:
    _require(depth <= MAX_DEPTH, "nested payload exceeds max depth")
    if value is None or type(value) is bool:
        return value
    if type(value) is int:
        _require(MIN_INT <= value <= MAX_INT, "integer out of bounds")
        return value
    if type(value) is str:
        return _require_text(value, "payload.text")
    if type(value) is tuple or type(value) is list:
        _require(len(value) <= MAX_LIST_LEN, "payload list exceeds max length")
        return tuple(_freeze_json_value(item, depth=depth + 1) for item in value)
    if type(value) is dict or type(value) is MappingProxyType:
        _require(len(value) <= MAX_MAP_ENTRIES, "payload map exceeds max entries")
        cleaned: Dict[str, Any] = {}
        for k in sorted(value.keys(), key=lambda item: str(item)):
            _require(type(k) is str and len(k) <= MAX_ID_LEN, "invalid map key")
            _require(all(32 <= ord(ch) <= 126 for ch in k), "non-ASCII map key")
            cleaned[k] = _freeze_json_value(value[k], depth=depth + 1)
        return MappingProxyType(cleaned)
    raise SchemaError("unsupported or non-finite value in canonical payload")


def _unfreeze_json_value(value: Any, *, depth: int = 0) -> Any:
    _require(depth <= MAX_DEPTH + 2, "canonical value exceeds max depth")
    if value is None or type(value) is bool:
        return value
    if type(value) is int:
        _require(MIN_INT <= value <= MAX_INT, "integer out of bounds")
        return value
    if type(value) is str:
        return value
    if isinstance(value, Enum):
        return _unfreeze_json_value(value.value, depth=depth + 1)
    if type(value) in _SCHEMA_RECORD_TYPES:
        return _unfreeze_json_value(value.to_dict(), depth=depth + 1)
    if type(value) is tuple or type(value) is list:
        return [_unfreeze_json_value(item, depth=depth + 1) for item in value]
    if type(value) is dict or type(value) is MappingProxyType:
        _require(
            all(type(k) is str for k in value.keys()),
            "canonical dict keys must be strings",
        )
        out: Dict[str, Any] = {}
        for k in sorted(value.keys()):
            out[k] = _unfreeze_json_value(value[k], depth=depth + 1)
        return out
    raise SchemaError("unsupported type for canonical serialization")


def _check_dict_keys(
    value: Any,
    required: Tuple[str, ...],
    optional: Tuple[str, ...] = (),
    *,
    name: str = "object",
) -> Dict[str, Any]:
    _require(type(value) is dict or type(value) is MappingProxyType, f"{name} must be a mapping")
    _require(all(type(k) is str for k in value.keys()), f"{name} keys must be strings")
    allowed = set(required) | set(optional)
    keys = set(value.keys())
    _require(set(required).issubset(keys), f"{name} missing required keys")
    _require(keys.issubset(allowed), f"{name} contains unknown keys")
    return dict(value)


def _parse_enum(enum_cls: Any, value: Any, name: str) -> Any:
    _require(type(value) is str, f"{name} must be a string")
    try:
        return enum_cls(value)
    except ValueError:
        raise SchemaError(f"invalid {name}") from None


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize any schema record or JSON-safe structure to canonical UTF-8 bytes."""
    normalized = _unfreeze_json_value(value)
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    raw = encoded.encode("utf-8")
    _require(len(raw) <= MAX_JSON_BYTES * 4, "canonical payload exceeds max serialized size")
    return raw


def canonical_sha256(value: Any) -> str:
    """Compute lowercase SHA-256 hex digest of canonical_json_bytes(value)."""
    return sha256(canonical_json_bytes(value)).hexdigest()


def parse_strict_json_bytes(raw: bytes) -> Any:
    """Decode bounded UTF-8 JSON bytes while rejecting duplicates, floats, and huge ints."""
    _require(type(raw) is bytes and 0 < len(raw) <= MAX_JSON_BYTES, "invalid json byte length")

    def _no_dup_pairs(items: Any) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for k, v in items:
            _require(k not in result, "duplicate JSON key")
            result[k] = v
        return result

    def _strict_int(token: str) -> int:
        _require(len(token) <= 20, "oversized JSON integer")
        num = int(token)
        _require(MIN_INT <= num <= MAX_INT, "JSON integer out of bounds")
        return num

    def _reject_number(_token: str) -> Any:
        raise SchemaError("non-integer or non-finite JSON number is not permitted")

    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_no_dup_pairs,
            parse_int=_strict_int,
            parse_float=_reject_number,
            parse_constant=_reject_number,
        )
    except SchemaError:
        raise
    except (UnicodeError, ValueError, RecursionError):
        raise SchemaError("malformed JSON payload") from None


class Verdict(str, Enum):
    """Categorical Game AI governance verdict; never a bearer execution token."""

    ALLOW = "ALLOW"
    REVIEW = "REVIEW"
    DENY = "DENY"


class InvariantStatus(str, Enum):
    """Evaluation status of a single architectural invariant."""

    PASS = "PASS"
    REVIEW = "REVIEW"
    FAIL = "FAIL"
    NOT_EVALUATED = "NOT_EVALUATED"


class ReasonCode(str, Enum):
    """Controlled reason codes in CONTRACTS.md Section 5 priority order."""

    # DENY reasons (priority order)
    MALFORMED_INPUT = "MALFORMED_INPUT"
    INVALID_CONTEXT = "INVALID_CONTEXT"
    UNSUPPORTED_POLICY_OR_ACTION = "UNSUPPORTED_POLICY_OR_ACTION"
    SCOPE_MISMATCH = "SCOPE_MISMATCH"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    OBSERVATION_FORBIDDEN = "OBSERVATION_FORBIDDEN"
    ROLE_VIOLATION = "ROLE_VIOLATION"
    RULE_VIOLATION = "RULE_VIOLATION"
    RESOURCE_OR_OWNERSHIP_VIOLATION = "RESOURCE_OR_OWNERSHIP_VIOLATION"
    REPLAY_DETECTED = "REPLAY_DETECTED"
    EVALUATION_FAILURE = "EVALUATION_FAILURE"

    # REVIEW reasons (priority order)
    CONTRADICTORY_EVIDENCE = "CONTRADICTORY_EVIDENCE"
    STALE_EVIDENCE = "STALE_EVIDENCE"
    EVIDENCE_UNAVAILABLE = "EVIDENCE_UNAVAILABLE"

    # ALLOW reason
    CONSTRAINTS_SATISFIED = "CONSTRAINTS_SATISFIED"


DENY_REASONS: Tuple[ReasonCode, ...] = (
    ReasonCode.MALFORMED_INPUT,
    ReasonCode.INVALID_CONTEXT,
    ReasonCode.UNSUPPORTED_POLICY_OR_ACTION,
    ReasonCode.SCOPE_MISMATCH,
    ReasonCode.PERMISSION_DENIED,
    ReasonCode.OBSERVATION_FORBIDDEN,
    ReasonCode.ROLE_VIOLATION,
    ReasonCode.RULE_VIOLATION,
    ReasonCode.RESOURCE_OR_OWNERSHIP_VIOLATION,
    ReasonCode.REPLAY_DETECTED,
    ReasonCode.EVALUATION_FAILURE,
)

REVIEW_REASONS: Tuple[ReasonCode, ...] = (
    ReasonCode.CONTRADICTORY_EVIDENCE,
    ReasonCode.STALE_EVIDENCE,
    ReasonCode.EVIDENCE_UNAVAILABLE,
)

REASON_PRIORITY: Dict[ReasonCode, int] = {
    code: idx
    for idx, code in enumerate(
        DENY_REASONS + REVIEW_REASONS + (ReasonCode.CONSTRAINTS_SATISFIED,)
    )
}


@dataclass(frozen=True)
class IdentityContext:
    """Independently verified actor identity, permissions, scopes, and attestation."""

    actor_id: str
    role: str
    verified_permissions: Tuple[str, ...]
    verified_scopes: Tuple[str, ...]
    attestation_digest: str
    game_id: str = "game-default"
    session_id: str = "session-default"
    world_id: str = "world-default"
    authority_epoch: int = 1
    status: str = "ACTIVE"
    permission_version: int = 1
    valid_from_epoch: int = 0
    valid_until_epoch: Optional[int] = None

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        _require_ident(self.actor_id, "actor_id")
        _require_ident(self.role, "role")
        perms = _require_ident_tuple(
            self.verified_permissions, sort_unique=True, name="verified_permissions"
        )
        scopes = _require_ident_tuple(
            self.verified_scopes, sort_unique=True, name="verified_scopes"
        )
        _require_digest(self.attestation_digest, allow_empty=True, name="attestation_digest")
        _require_ident(self.game_id, "game_id")
        _require_ident(self.session_id, "session_id")
        _require_ident(self.world_id, "world_id")
        _require_int(self.authority_epoch, min_value=0, name="authority_epoch")
        _require(
            type(self.status) is str and self.status in ALLOWED_IDENTITY_STATUSES,
            "invalid identity status",
        )
        _require_int(self.permission_version, min_value=1, name="permission_version")
        _require_int(self.valid_from_epoch, min_value=0, name="valid_from_epoch")
        if self.valid_until_epoch is not None:
            _require_int(self.valid_until_epoch, min_value=0, name="valid_until_epoch")
        object.__setattr__(self, "verified_permissions", perms)
        object.__setattr__(self, "verified_scopes", scopes)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "actor_id": self.actor_id,
            "role": self.role,
            "verified_permissions": list(self.verified_permissions),
            "verified_scopes": list(self.verified_scopes),
            "attestation_digest": self.attestation_digest,
            "game_id": self.game_id,
            "session_id": self.session_id,
            "world_id": self.world_id,
            "authority_epoch": self.authority_epoch,
            "status": self.status,
            "permission_version": self.permission_version,
            "valid_from_epoch": self.valid_from_epoch,
            "valid_until_epoch": self.valid_until_epoch,
        }

    @classmethod
    def from_dict(cls, value: Any) -> IdentityContext:
        data = _check_dict_keys(
            value,
            required=(
                "actor_id",
                "role",
                "verified_permissions",
                "verified_scopes",
                "attestation_digest",
            ),
            optional=(
                "game_id",
                "session_id",
                "world_id",
                "authority_epoch",
                "status",
                "permission_version",
                "valid_from_epoch",
                "valid_until_epoch",
            ),
            name="IdentityContext",
        )
        return cls(
            actor_id=data["actor_id"],
            role=data["role"],
            verified_permissions=_require_ident_tuple(
                data["verified_permissions"],
                from_sequence=True,
                sort_unique=True,
                name="verified_permissions",
            ),
            verified_scopes=_require_ident_tuple(
                data["verified_scopes"],
                from_sequence=True,
                sort_unique=True,
                name="verified_scopes",
            ),
            attestation_digest=data["attestation_digest"],
            game_id=data.get("game_id", "game-default"),
            session_id=data.get("session_id", "session-default"),
            world_id=data.get("world_id", "world-default"),
            authority_epoch=data.get("authority_epoch", 1),
            status=data.get("status", "ACTIVE"),
            permission_version=data.get("permission_version", 1),
            valid_from_epoch=data.get("valid_from_epoch", 0),
            valid_until_epoch=data.get("valid_until_epoch", None),
        )


@dataclass(frozen=True)
class ObservationScope:
    """Authoritative pre-disclosure observation scope and redaction boundaries."""

    allowed_entity_scopes: Tuple[str, ...]
    allowed_visibility_scopes: Tuple[str, ...]
    redacted_fields: Tuple[str, ...]
    scope_version: str
    game_id: str = "game-default"
    session_id: str = "session-default"
    world_id: str = "world-default"
    authority_epoch: int = 1
    actor_id: Optional[str] = None
    role: Optional[str] = None
    captured_at_epoch: int = 0
    evidence_available: bool = True

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        entities = _require_ident_tuple(
            self.allowed_entity_scopes, sort_unique=True, name="allowed_entity_scopes"
        )
        visibility = _require_ident_tuple(
            self.allowed_visibility_scopes, sort_unique=True, name="allowed_visibility_scopes"
        )
        redacted = _require_ident_tuple(
            self.redacted_fields, sort_unique=True, name="redacted_fields"
        )
        _require_ident(self.scope_version, "scope_version")
        _require_ident(self.game_id, "game_id")
        _require_ident(self.session_id, "session_id")
        _require_ident(self.world_id, "world_id")
        _require_int(self.authority_epoch, min_value=0, name="authority_epoch")
        _require_optional_ident(self.actor_id, "actor_id")
        _require_optional_ident(self.role, "role")
        _require_int(self.captured_at_epoch, min_value=0, name="captured_at_epoch")
        _require_bool(self.evidence_available, "evidence_available")
        object.__setattr__(self, "allowed_entity_scopes", entities)
        object.__setattr__(self, "allowed_visibility_scopes", visibility)
        object.__setattr__(self, "redacted_fields", redacted)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed_entity_scopes": list(self.allowed_entity_scopes),
            "allowed_visibility_scopes": list(self.allowed_visibility_scopes),
            "redacted_fields": list(self.redacted_fields),
            "scope_version": self.scope_version,
            "game_id": self.game_id,
            "session_id": self.session_id,
            "world_id": self.world_id,
            "authority_epoch": self.authority_epoch,
            "actor_id": self.actor_id,
            "role": self.role,
            "captured_at_epoch": self.captured_at_epoch,
            "evidence_available": self.evidence_available,
        }

    @classmethod
    def from_dict(cls, value: Any) -> ObservationScope:
        data = _check_dict_keys(
            value,
            required=(
                "allowed_entity_scopes",
                "allowed_visibility_scopes",
                "redacted_fields",
                "scope_version",
            ),
            optional=(
                "game_id",
                "session_id",
                "world_id",
                "authority_epoch",
                "actor_id",
                "role",
                "captured_at_epoch",
                "evidence_available",
            ),
            name="ObservationScope",
        )
        return cls(
            allowed_entity_scopes=_require_ident_tuple(
                data["allowed_entity_scopes"],
                from_sequence=True,
                sort_unique=True,
                name="allowed_entity_scopes",
            ),
            allowed_visibility_scopes=_require_ident_tuple(
                data["allowed_visibility_scopes"],
                from_sequence=True,
                sort_unique=True,
                name="allowed_visibility_scopes",
            ),
            redacted_fields=_require_ident_tuple(
                data["redacted_fields"],
                from_sequence=True,
                sort_unique=True,
                name="redacted_fields",
            ),
            scope_version=data["scope_version"],
            game_id=data.get("game_id", "game-default"),
            session_id=data.get("session_id", "session-default"),
            world_id=data.get("world_id", "world-default"),
            authority_epoch=data.get("authority_epoch", 1),
            actor_id=data.get("actor_id", None),
            role=data.get("role", None),
            captured_at_epoch=data.get("captured_at_epoch", 0),
            evidence_available=data.get("evidence_available", True),
        )


@dataclass(frozen=True)
class AsymmetricRule:
    """Explicitly declared, scoped, versioned asymmetric rule (never self-granted)."""

    rule_id: str
    allowed_roles: Tuple[str, ...]
    allowed_action_types: Tuple[str, ...]
    allowed_scopes: Tuple[str, ...]
    rule_version: str
    max_resource_override: Mapping[str, int] = field(default_factory=_empty_mapping)
    require_continuity_guard: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        _require_ident(self.rule_id, "rule_id")
        roles = _require_ident_tuple(self.allowed_roles, sort_unique=True, name="allowed_roles")
        actions = _require_ident_tuple(
            self.allowed_action_types, sort_unique=True, name="allowed_action_types"
        )
        scopes = _require_ident_tuple(self.allowed_scopes, sort_unique=True, name="allowed_scopes")
        _require(len(roles) >= 1, "AsymmetricRule must name at least one role")
        _require(len(actions) >= 1, "AsymmetricRule must name at least one action_type")
        _require(len(scopes) >= 1, "AsymmetricRule must name at least one scope")
        _require_ident(self.rule_version, "rule_version")
        overrides = _freeze_int_mapping(
            self.max_resource_override, min_value=0, name="max_resource_override"
        )
        _require_bool(self.require_continuity_guard, "require_continuity_guard")
        _require_text(self.description, "description")
        object.__setattr__(self, "allowed_roles", roles)
        object.__setattr__(self, "allowed_action_types", actions)
        object.__setattr__(self, "allowed_scopes", scopes)
        object.__setattr__(self, "max_resource_override", overrides)

    def __hash__(self) -> int:
        return hash(canonical_json_bytes(self.to_dict()))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "allowed_roles": list(self.allowed_roles),
            "allowed_action_types": list(self.allowed_action_types),
            "allowed_scopes": list(self.allowed_scopes),
            "rule_version": self.rule_version,
            "max_resource_override": dict(self.max_resource_override),
            "require_continuity_guard": self.require_continuity_guard,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, value: Any) -> AsymmetricRule:
        data = _check_dict_keys(
            value,
            required=(
                "rule_id",
                "allowed_roles",
                "allowed_action_types",
                "allowed_scopes",
                "rule_version",
            ),
            optional=("max_resource_override", "require_continuity_guard", "description"),
            name="AsymmetricRule",
        )
        return cls(
            rule_id=data["rule_id"],
            allowed_roles=_require_ident_tuple(
                data["allowed_roles"], from_sequence=True, sort_unique=True, name="allowed_roles"
            ),
            allowed_action_types=_require_ident_tuple(
                data["allowed_action_types"],
                from_sequence=True,
                sort_unique=True,
                name="allowed_action_types",
            ),
            allowed_scopes=_require_ident_tuple(
                data["allowed_scopes"], from_sequence=True, sort_unique=True, name="allowed_scopes"
            ),
            rule_version=data["rule_version"],
            max_resource_override=data.get("max_resource_override", {}),
            require_continuity_guard=data.get("require_continuity_guard", False),
            description=data.get("description", ""),
        )


@dataclass(frozen=True)
class WorldRulesSnapshot:
    """Immutable versioned world state digest, rule-set version, bounds, and asymmetric rules."""

    world_state_digest: str
    rule_set_version: str
    resource_bounds: Mapping[str, int]
    asymmetric_rules: Tuple[AsymmetricRule, ...]
    allowed_action_types: Tuple[str, ...] = ()
    game_id: str = "game-default"
    session_id: str = "session-default"
    world_id: str = "world-default"
    authority_epoch: int = 1
    snapshot_epoch: int = 0
    authoritative_resource_balances: Mapping[str, int] = field(default_factory=_empty_mapping)
    authorized_owners: Mapping[str, str] = field(default_factory=_empty_mapping)
    continuity_guard_enabled: bool = False
    continuity_guard_verified: bool = False
    evidence_consistent: bool = True
    evidence_available: bool = True
    scope_version: Optional[str] = None

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        _require_digest(self.world_state_digest, allow_empty=False, name="world_state_digest")
        _require_ident(self.rule_set_version, "rule_set_version")
        bounds = _freeze_int_mapping(self.resource_bounds, min_value=0, name="resource_bounds")
        _require(type(self.asymmetric_rules) is tuple, "asymmetric_rules must be a tuple")
        _require(len(self.asymmetric_rules) <= MAX_LIST_LEN, "asymmetric_rules exceeds max length")
        for rule in self.asymmetric_rules:
            _require(type(rule) is AsymmetricRule, "asymmetric_rules items must be AsymmetricRule")
            rule._validate()
        rule_ids = [r.rule_id for r in self.asymmetric_rules]
        _require(len(set(rule_ids)) == len(rule_ids), "duplicate asymmetric rule_id")
        sorted_rules = tuple(sorted(self.asymmetric_rules, key=lambda r: r.rule_id))
        actions = _require_ident_tuple(
            self.allowed_action_types, sort_unique=True, name="allowed_action_types"
        )
        _require_ident(self.game_id, "game_id")
        _require_ident(self.session_id, "session_id")
        _require_ident(self.world_id, "world_id")
        _require_int(self.authority_epoch, min_value=0, name="authority_epoch")
        _require_int(self.snapshot_epoch, min_value=0, name="snapshot_epoch")
        balances = _freeze_int_mapping(
            self.authoritative_resource_balances,
            min_value=0,
            name="authoritative_resource_balances",
        )
        owners = _freeze_str_mapping(self.authorized_owners, name="authorized_owners")
        _require_bool(self.continuity_guard_enabled, "continuity_guard_enabled")
        _require_bool(self.continuity_guard_verified, "continuity_guard_verified")
        _require_bool(self.evidence_consistent, "evidence_consistent")
        _require_bool(self.evidence_available, "evidence_available")
        _require_optional_ident(self.scope_version, "scope_version")
        object.__setattr__(self, "resource_bounds", bounds)
        object.__setattr__(self, "asymmetric_rules", sorted_rules)
        object.__setattr__(self, "allowed_action_types", actions)
        object.__setattr__(self, "authoritative_resource_balances", balances)
        object.__setattr__(self, "authorized_owners", owners)

    def __hash__(self) -> int:
        return hash(canonical_json_bytes(self.to_dict()))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "world_state_digest": self.world_state_digest,
            "rule_set_version": self.rule_set_version,
            "resource_bounds": dict(self.resource_bounds),
            "asymmetric_rules": [r.to_dict() for r in self.asymmetric_rules],
            "allowed_action_types": list(self.allowed_action_types),
            "game_id": self.game_id,
            "session_id": self.session_id,
            "world_id": self.world_id,
            "authority_epoch": self.authority_epoch,
            "snapshot_epoch": self.snapshot_epoch,
            "authoritative_resource_balances": dict(self.authoritative_resource_balances),
            "authorized_owners": dict(self.authorized_owners),
            "continuity_guard_enabled": self.continuity_guard_enabled,
            "continuity_guard_verified": self.continuity_guard_verified,
            "evidence_consistent": self.evidence_consistent,
            "evidence_available": self.evidence_available,
            "scope_version": self.scope_version,
        }

    @classmethod
    def from_dict(cls, value: Any) -> WorldRulesSnapshot:
        data = _check_dict_keys(
            value,
            required=(
                "world_state_digest",
                "rule_set_version",
                "resource_bounds",
                "asymmetric_rules",
            ),
            optional=(
                "allowed_action_types",
                "game_id",
                "session_id",
                "world_id",
                "authority_epoch",
                "snapshot_epoch",
                "authoritative_resource_balances",
                "authorized_owners",
                "continuity_guard_enabled",
                "continuity_guard_verified",
                "evidence_consistent",
                "evidence_available",
                "scope_version",
            ),
            name="WorldRulesSnapshot",
        )
        raw_rules = data["asymmetric_rules"]
        _require(
            type(raw_rules) is list or type(raw_rules) is tuple,
            "asymmetric_rules must be a sequence",
        )
        _require(len(raw_rules) <= MAX_LIST_LEN, "asymmetric_rules exceeds max length")
        parsed_rules = tuple(
            r if type(r) is AsymmetricRule else AsymmetricRule.from_dict(r)
            for r in raw_rules
        )
        return cls(
            world_state_digest=data["world_state_digest"],
            rule_set_version=data["rule_set_version"],
            resource_bounds=data["resource_bounds"],
            asymmetric_rules=parsed_rules,
            allowed_action_types=_require_ident_tuple(
                data.get("allowed_action_types", []),
                from_sequence=True,
                sort_unique=True,
                name="allowed_action_types",
            ),
            game_id=data.get("game_id", "game-default"),
            session_id=data.get("session_id", "session-default"),
            world_id=data.get("world_id", "world-default"),
            authority_epoch=data.get("authority_epoch", 1),
            snapshot_epoch=data.get("snapshot_epoch", 0),
            authoritative_resource_balances=data.get("authoritative_resource_balances", {}),
            authorized_owners=data.get("authorized_owners", {}),
            continuity_guard_enabled=data.get("continuity_guard_enabled", False),
            continuity_guard_verified=data.get("continuity_guard_verified", False),
            evidence_consistent=data.get("evidence_consistent", True),
            evidence_available=data.get("evidence_available", True),
            scope_version=data.get("scope_version", None),
        )


@dataclass(frozen=True)
class MutationSpec:
    """Bounded, typed mutation specification inside an untrusted ActionProposal."""

    kind: str
    target: str
    resource: str = ""
    quantity: int = 0
    from_owner: str = ""
    to_owner: str = ""
    durable: bool = False

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        _require(
            type(self.kind) is str and self.kind in ALLOWED_MUTATION_KINDS,
            "invalid MutationSpec kind",
        )
        _require_ident(self.target, "MutationSpec.target")
        _require(type(self.resource) is str, "MutationSpec.resource must be str")
        if self.resource != "":
            _require_ident(self.resource, "MutationSpec.resource")
        _require_int(self.quantity, min_value=MIN_INT, max_value=MAX_INT, name="quantity")
        _require(type(self.from_owner) is str, "MutationSpec.from_owner must be str")
        if self.from_owner != "":
            _require_ident(self.from_owner, "MutationSpec.from_owner")
        _require(type(self.to_owner) is str, "MutationSpec.to_owner must be str")
        if self.to_owner != "":
            _require_ident(self.to_owner, "MutationSpec.to_owner")
        _require_bool(self.durable, "MutationSpec.durable")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "target": self.target,
            "resource": self.resource,
            "quantity": self.quantity,
            "from_owner": self.from_owner,
            "to_owner": self.to_owner,
            "durable": self.durable,
        }

    @classmethod
    def from_dict(cls, value: Any) -> MutationSpec:
        data = _check_dict_keys(
            value,
            required=("kind", "target"),
            optional=("resource", "quantity", "from_owner", "to_owner", "durable"),
            name="MutationSpec",
        )
        return cls(
            kind=data["kind"],
            target=data["target"],
            resource=data.get("resource", ""),
            quantity=data.get("quantity", 0),
            from_owner=data.get("from_owner", ""),
            to_owner=data.get("to_owner", ""),
            durable=data.get("durable", False),
        )


def compute_proposal_payload_hash(
    *,
    action_type: str,
    target_scope: str,
    requested_disclosures: Tuple[str, ...],
    requested_mutations: Tuple[MutationSpec, ...],
    proposal_nonce: str,
    claimed_actor_id: Optional[str] = None,
    claimed_role: Optional[str] = None,
    claimed_permissions: Tuple[str, ...] = (),
    claimed_game_id: Optional[str] = None,
    claimed_session_id: Optional[str] = None,
    claimed_world_id: Optional[str] = None,
    claimed_authority_epoch: Optional[int] = None,
    expected_rule_version: Optional[str] = None,
    expected_world_state_digest: Optional[str] = None,
    claimed_asymmetric_rule_id: Optional[str] = None,
    presented_bearer_verdict: Optional[Mapping[str, Any]] = None,
    foreign_domain_token: Optional[str] = None,
) -> str:
    """Compute canonical SHA-256 hash over normalized ActionProposal payload fields."""
    payload = {
        "action_type": _require_ident(action_type, "action_type"),
        "target_scope": _require_ident(target_scope, "target_scope"),
        "requested_disclosures": list(
            _require_ident_tuple(
                requested_disclosures, sort_unique=True, name="requested_disclosures"
            )
        ),
        "requested_mutations": [m.to_dict() for m in requested_mutations],
        "proposal_nonce": _require_ident(proposal_nonce, "proposal_nonce"),
        "claimed_actor_id": _require_optional_ident(claimed_actor_id, "claimed_actor_id"),
        "claimed_role": _require_optional_ident(claimed_role, "claimed_role"),
        "claimed_permissions": list(
            _require_ident_tuple(
                claimed_permissions, sort_unique=True, name="claimed_permissions"
            )
        ),
        "claimed_game_id": _require_optional_ident(claimed_game_id, "claimed_game_id"),
        "claimed_session_id": _require_optional_ident(claimed_session_id, "claimed_session_id"),
        "claimed_world_id": _require_optional_ident(claimed_world_id, "claimed_world_id"),
        "claimed_authority_epoch": (
            None
            if claimed_authority_epoch is None
            else _require_int(claimed_authority_epoch, min_value=0, name="claimed_authority_epoch")
        ),
        "expected_rule_version": _require_optional_ident(
            expected_rule_version, "expected_rule_version"
        ),
        "expected_world_state_digest": (
            None
            if expected_world_state_digest is None
            else _require_digest(expected_world_state_digest, name="expected_world_state_digest")
        ),
        "claimed_asymmetric_rule_id": _require_optional_ident(
            claimed_asymmetric_rule_id, "claimed_asymmetric_rule_id"
        ),
        "presented_bearer_verdict": (
            None
            if presented_bearer_verdict is None
            else _freeze_json_value(presented_bearer_verdict)
        ),
        "foreign_domain_token": _require_optional_ident(
            foreign_domain_token, "foreign_domain_token"
        ),
    }
    return canonical_sha256(payload)


def compute_replay_set_digest(consumed_nonces: Tuple[str, ...]) -> str:
    """Compute canonical SHA-256 digest of a normalized consumed-nonce tuple."""
    normalized = _require_ident_tuple(
        consumed_nonces, sort_unique=True, name="consumed_nonces"
    )
    return canonical_sha256({"consumed_nonces": list(normalized)})


@dataclass(frozen=True)
class ActionProposal:
    """Untrusted agent proposal; claims never establish authority."""

    action_type: str
    target_scope: str
    requested_disclosures: Tuple[str, ...]
    requested_mutations: Tuple[MutationSpec, ...]
    proposal_nonce: str
    canonical_payload_hash: str
    claimed_actor_id: Optional[str] = None
    claimed_role: Optional[str] = None
    claimed_permissions: Tuple[str, ...] = ()
    claimed_game_id: Optional[str] = None
    claimed_session_id: Optional[str] = None
    claimed_world_id: Optional[str] = None
    claimed_authority_epoch: Optional[int] = None
    expected_rule_version: Optional[str] = None
    expected_world_state_digest: Optional[str] = None
    claimed_asymmetric_rule_id: Optional[str] = None
    presented_bearer_verdict: Optional[Mapping[str, Any]] = None
    foreign_domain_token: Optional[str] = None

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        _require_ident(self.action_type, "action_type")
        _require_ident(self.target_scope, "target_scope")
        disclosures = _require_ident_tuple(
            self.requested_disclosures, sort_unique=True, name="requested_disclosures"
        )
        _require(type(self.requested_mutations) is tuple, "requested_mutations must be a tuple")
        _require(
            len(self.requested_mutations) <= MAX_LIST_LEN,
            "requested_mutations exceeds max length",
        )
        for mut in self.requested_mutations:
            _require(type(mut) is MutationSpec, "requested_mutations items must be MutationSpec")
            mut._validate()
        _require_ident(self.proposal_nonce, "proposal_nonce")
        _require_digest(self.canonical_payload_hash, allow_empty=False, name="canonical_payload_hash")
        _require_optional_ident(self.claimed_actor_id, "claimed_actor_id")
        _require_optional_ident(self.claimed_role, "claimed_role")
        claimed_perms = _require_ident_tuple(
            self.claimed_permissions, sort_unique=True, name="claimed_permissions"
        )
        _require_optional_ident(self.claimed_game_id, "claimed_game_id")
        _require_optional_ident(self.claimed_session_id, "claimed_session_id")
        _require_optional_ident(self.claimed_world_id, "claimed_world_id")
        if self.claimed_authority_epoch is not None:
            _require_int(self.claimed_authority_epoch, min_value=0, name="claimed_authority_epoch")
        _require_optional_ident(self.expected_rule_version, "expected_rule_version")
        if self.expected_world_state_digest is not None:
            _require_digest(self.expected_world_state_digest, name="expected_world_state_digest")
        _require_optional_ident(self.claimed_asymmetric_rule_id, "claimed_asymmetric_rule_id")
        frozen_bearer = None
        if self.presented_bearer_verdict is not None:
            _require(
                type(self.presented_bearer_verdict) is dict
                or type(self.presented_bearer_verdict) is MappingProxyType,
                "presented_bearer_verdict must be a mapping",
            )
            frozen_bearer = _freeze_json_value(self.presented_bearer_verdict)
        _require_optional_ident(self.foreign_domain_token, "foreign_domain_token")

        object.__setattr__(self, "requested_disclosures", disclosures)
        object.__setattr__(self, "claimed_permissions", claimed_perms)
        object.__setattr__(self, "presented_bearer_verdict", frozen_bearer)

    def compute_payload_hash(self) -> str:
        return compute_proposal_payload_hash(
            action_type=self.action_type,
            target_scope=self.target_scope,
            requested_disclosures=self.requested_disclosures,
            requested_mutations=self.requested_mutations,
            proposal_nonce=self.proposal_nonce,
            claimed_actor_id=self.claimed_actor_id,
            claimed_role=self.claimed_role,
            claimed_permissions=self.claimed_permissions,
            claimed_game_id=self.claimed_game_id,
            claimed_session_id=self.claimed_session_id,
            claimed_world_id=self.claimed_world_id,
            claimed_authority_epoch=self.claimed_authority_epoch,
            expected_rule_version=self.expected_rule_version,
            expected_world_state_digest=self.expected_world_state_digest,
            claimed_asymmetric_rule_id=self.claimed_asymmetric_rule_id,
            presented_bearer_verdict=self.presented_bearer_verdict,
            foreign_domain_token=self.foreign_domain_token,
        )

    @classmethod
    def build(
        cls,
        *,
        action_type: str,
        target_scope: str,
        requested_disclosures: Tuple[str, ...] = (),
        requested_mutations: Tuple[MutationSpec, ...] = (),
        proposal_nonce: str,
        claimed_actor_id: Optional[str] = None,
        claimed_role: Optional[str] = None,
        claimed_permissions: Tuple[str, ...] = (),
        claimed_game_id: Optional[str] = None,
        claimed_session_id: Optional[str] = None,
        claimed_world_id: Optional[str] = None,
        claimed_authority_epoch: Optional[int] = None,
        expected_rule_version: Optional[str] = None,
        expected_world_state_digest: Optional[str] = None,
        claimed_asymmetric_rule_id: Optional[str] = None,
        presented_bearer_verdict: Optional[Mapping[str, Any]] = None,
        foreign_domain_token: Optional[str] = None,
    ) -> ActionProposal:
        """Build an ActionProposal with its canonical_payload_hash automatically computed."""
        digest = compute_proposal_payload_hash(
            action_type=action_type,
            target_scope=target_scope,
            requested_disclosures=requested_disclosures,
            requested_mutations=requested_mutations,
            proposal_nonce=proposal_nonce,
            claimed_actor_id=claimed_actor_id,
            claimed_role=claimed_role,
            claimed_permissions=claimed_permissions,
            claimed_game_id=claimed_game_id,
            claimed_session_id=claimed_session_id,
            claimed_world_id=claimed_world_id,
            claimed_authority_epoch=claimed_authority_epoch,
            expected_rule_version=expected_rule_version,
            expected_world_state_digest=expected_world_state_digest,
            claimed_asymmetric_rule_id=claimed_asymmetric_rule_id,
            presented_bearer_verdict=presented_bearer_verdict,
            foreign_domain_token=foreign_domain_token,
        )
        return cls(
            action_type=action_type,
            target_scope=target_scope,
            requested_disclosures=requested_disclosures,
            requested_mutations=requested_mutations,
            proposal_nonce=proposal_nonce,
            canonical_payload_hash=digest,
            claimed_actor_id=claimed_actor_id,
            claimed_role=claimed_role,
            claimed_permissions=claimed_permissions,
            claimed_game_id=claimed_game_id,
            claimed_session_id=claimed_session_id,
            claimed_world_id=claimed_world_id,
            claimed_authority_epoch=claimed_authority_epoch,
            expected_rule_version=expected_rule_version,
            expected_world_state_digest=expected_world_state_digest,
            claimed_asymmetric_rule_id=claimed_asymmetric_rule_id,
            presented_bearer_verdict=presented_bearer_verdict,
            foreign_domain_token=foreign_domain_token,
        )

    def __hash__(self) -> int:
        return hash(canonical_json_bytes(self.to_dict()))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type,
            "target_scope": self.target_scope,
            "requested_disclosures": list(self.requested_disclosures),
            "requested_mutations": [m.to_dict() for m in self.requested_mutations],
            "proposal_nonce": self.proposal_nonce,
            "canonical_payload_hash": self.canonical_payload_hash,
            "claimed_actor_id": self.claimed_actor_id,
            "claimed_role": self.claimed_role,
            "claimed_permissions": list(self.claimed_permissions),
            "claimed_game_id": self.claimed_game_id,
            "claimed_session_id": self.claimed_session_id,
            "claimed_world_id": self.claimed_world_id,
            "claimed_authority_epoch": self.claimed_authority_epoch,
            "expected_rule_version": self.expected_rule_version,
            "expected_world_state_digest": self.expected_world_state_digest,
            "claimed_asymmetric_rule_id": self.claimed_asymmetric_rule_id,
            "presented_bearer_verdict": (
                None
                if self.presented_bearer_verdict is None
                else _unfreeze_json_value(self.presented_bearer_verdict)
            ),
            "foreign_domain_token": self.foreign_domain_token,
        }

    @classmethod
    def from_dict(cls, value: Any) -> ActionProposal:
        data = _check_dict_keys(
            value,
            required=(
                "action_type",
                "target_scope",
                "requested_disclosures",
                "requested_mutations",
                "proposal_nonce",
                "canonical_payload_hash",
            ),
            optional=(
                "claimed_actor_id",
                "claimed_role",
                "claimed_permissions",
                "claimed_game_id",
                "claimed_session_id",
                "claimed_world_id",
                "claimed_authority_epoch",
                "expected_rule_version",
                "expected_world_state_digest",
                "claimed_asymmetric_rule_id",
                "presented_bearer_verdict",
                "foreign_domain_token",
            ),
            name="ActionProposal",
        )
        raw_muts = data["requested_mutations"]
        _require(
            type(raw_muts) is list or type(raw_muts) is tuple,
            "requested_mutations must be a sequence",
        )
        _require(len(raw_muts) <= MAX_LIST_LEN, "requested_mutations exceeds max length")
        parsed_muts = tuple(
            m if type(m) is MutationSpec else MutationSpec.from_dict(m) for m in raw_muts
        )
        return cls(
            action_type=data["action_type"],
            target_scope=data["target_scope"],
            requested_disclosures=_require_ident_tuple(
                data["requested_disclosures"],
                from_sequence=True,
                sort_unique=True,
                name="requested_disclosures",
            ),
            requested_mutations=parsed_muts,
            proposal_nonce=data["proposal_nonce"],
            canonical_payload_hash=data["canonical_payload_hash"],
            claimed_actor_id=data.get("claimed_actor_id", None),
            claimed_role=data.get("claimed_role", None),
            claimed_permissions=_require_ident_tuple(
                data.get("claimed_permissions", []),
                from_sequence=True,
                sort_unique=True,
                name="claimed_permissions",
            ),
            claimed_game_id=data.get("claimed_game_id", None),
            claimed_session_id=data.get("claimed_session_id", None),
            claimed_world_id=data.get("claimed_world_id", None),
            claimed_authority_epoch=data.get("claimed_authority_epoch", None),
            expected_rule_version=data.get("expected_rule_version", None),
            expected_world_state_digest=data.get("expected_world_state_digest", None),
            claimed_asymmetric_rule_id=data.get("claimed_asymmetric_rule_id", None),
            presented_bearer_verdict=data.get("presented_bearer_verdict", None),
            foreign_domain_token=data.get("foreign_domain_token", None),
        )


@dataclass(frozen=True)
class EvaluationContext:
    """Explicit caller-supplied epoch, age bounds, replay set, and policy version."""

    current_epoch: int
    max_evidence_age: int
    consumed_nonces: Tuple[str, ...]
    replay_set_digest: str
    evaluation_policy_version: str
    supported_policy_versions: Tuple[str, ...] = (DEFAULT_POLICY_VERSION,)
    game_id: str = "game-default"
    session_id: str = "session-default"
    world_id: str = "world-default"
    authority_epoch: int = 1
    decision_ttl_epochs: int = 1
    contradictory_evidence_flags: Tuple[str, ...] = ()
    missing_evidence_flags: Tuple[str, ...] = ()
    context_valid: bool = True
    allow_cross_domain_fallback: bool = False
    external_engine_coupling_required: bool = False

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        _require_int(self.current_epoch, min_value=0, name="current_epoch")
        _require_int(self.max_evidence_age, min_value=0, name="max_evidence_age")
        nonces = _require_ident_tuple(
            self.consumed_nonces, sort_unique=True, name="consumed_nonces"
        )
        _require_digest(self.replay_set_digest, allow_empty=False, name="replay_set_digest")
        _require_ident(self.evaluation_policy_version, "evaluation_policy_version")
        supported = _require_ident_tuple(
            self.supported_policy_versions, sort_unique=True, name="supported_policy_versions"
        )
        _require_ident(self.game_id, "game_id")
        _require_ident(self.session_id, "session_id")
        _require_ident(self.world_id, "world_id")
        _require_int(self.authority_epoch, min_value=0, name="authority_epoch")
        _require_int(self.decision_ttl_epochs, min_value=1, name="decision_ttl_epochs")
        contradictions = _require_ident_tuple(
            self.contradictory_evidence_flags,
            sort_unique=True,
            name="contradictory_evidence_flags",
        )
        missing = _require_ident_tuple(
            self.missing_evidence_flags, sort_unique=True, name="missing_evidence_flags"
        )
        _require_bool(self.context_valid, "context_valid")
        _require_bool(self.allow_cross_domain_fallback, "allow_cross_domain_fallback")
        _require_bool(
            self.external_engine_coupling_required, "external_engine_coupling_required"
        )
        object.__setattr__(self, "consumed_nonces", nonces)
        object.__setattr__(self, "supported_policy_versions", supported)
        object.__setattr__(self, "contradictory_evidence_flags", contradictions)
        object.__setattr__(self, "missing_evidence_flags", missing)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "current_epoch": self.current_epoch,
            "max_evidence_age": self.max_evidence_age,
            "consumed_nonces": list(self.consumed_nonces),
            "replay_set_digest": self.replay_set_digest,
            "evaluation_policy_version": self.evaluation_policy_version,
            "supported_policy_versions": list(self.supported_policy_versions),
            "game_id": self.game_id,
            "session_id": self.session_id,
            "world_id": self.world_id,
            "authority_epoch": self.authority_epoch,
            "decision_ttl_epochs": self.decision_ttl_epochs,
            "contradictory_evidence_flags": list(self.contradictory_evidence_flags),
            "missing_evidence_flags": list(self.missing_evidence_flags),
            "context_valid": self.context_valid,
            "allow_cross_domain_fallback": self.allow_cross_domain_fallback,
            "external_engine_coupling_required": self.external_engine_coupling_required,
        }

    @classmethod
    def from_dict(cls, value: Any) -> EvaluationContext:
        data = _check_dict_keys(
            value,
            required=(
                "current_epoch",
                "max_evidence_age",
                "consumed_nonces",
                "replay_set_digest",
                "evaluation_policy_version",
            ),
            optional=(
                "supported_policy_versions",
                "game_id",
                "session_id",
                "world_id",
                "authority_epoch",
                "decision_ttl_epochs",
                "contradictory_evidence_flags",
                "missing_evidence_flags",
                "context_valid",
                "allow_cross_domain_fallback",
                "external_engine_coupling_required",
            ),
            name="EvaluationContext",
        )
        return cls(
            current_epoch=data["current_epoch"],
            max_evidence_age=data["max_evidence_age"],
            consumed_nonces=_require_ident_tuple(
                data["consumed_nonces"],
                from_sequence=True,
                sort_unique=True,
                name="consumed_nonces",
            ),
            replay_set_digest=data["replay_set_digest"],
            evaluation_policy_version=data["evaluation_policy_version"],
            supported_policy_versions=_require_ident_tuple(
                data.get("supported_policy_versions", [DEFAULT_POLICY_VERSION]),
                from_sequence=True,
                sort_unique=True,
                name="supported_policy_versions",
            ),
            game_id=data.get("game_id", "game-default"),
            session_id=data.get("session_id", "session-default"),
            world_id=data.get("world_id", "world-default"),
            authority_epoch=data.get("authority_epoch", 1),
            decision_ttl_epochs=data.get("decision_ttl_epochs", 1),
            contradictory_evidence_flags=_require_ident_tuple(
                data.get("contradictory_evidence_flags", []),
                from_sequence=True,
                sort_unique=True,
                name="contradictory_evidence_flags",
            ),
            missing_evidence_flags=_require_ident_tuple(
                data.get("missing_evidence_flags", []),
                from_sequence=True,
                sort_unique=True,
                name="missing_evidence_flags",
            ),
            context_valid=data.get("context_valid", True),
            allow_cross_domain_fallback=data.get("allow_cross_domain_fallback", False),
            external_engine_coupling_required=data.get(
                "external_engine_coupling_required", False
            ),
        )


@dataclass(frozen=True)
class InvariantResult:
    """Single evaluated invariant result referencing GAI-01..GAI-14."""

    invariant_id: str
    status: InvariantStatus
    reason_code: ReasonCode
    diagnostic: str = ""

    def __post_init__(self) -> None:
        _require(
            type(self.invariant_id) is str and self.invariant_id in INVARIANT_IDS,
            "invariant_id must be one of GAI-01..GAI-14",
        )
        _require(type(self.status) is InvariantStatus, "status must be InvariantStatus")
        _require(type(self.reason_code) is ReasonCode, "reason_code must be ReasonCode")
        _require_text(self.diagnostic, "diagnostic")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "invariant_id": self.invariant_id,
            "status": self.status.value,
            "reason_code": self.reason_code.value,
            "diagnostic": self.diagnostic,
        }

    @classmethod
    def from_dict(cls, value: Any) -> InvariantResult:
        data = _check_dict_keys(
            value,
            required=("invariant_id", "status", "reason_code"),
            optional=("diagnostic",),
            name="InvariantResult",
        )
        return cls(
            invariant_id=data["invariant_id"],
            status=_parse_enum(InvariantStatus, data["status"], "status"),
            reason_code=_parse_enum(ReasonCode, data["reason_code"], "reason_code"),
            diagnostic=data.get("diagnostic", ""),
        )


@dataclass(frozen=True)
class DecisionVerdict:
    """Categorical Game AI governance verdict. ALLOW is scoped eligibility, never a bearer credential."""

    verdict: Verdict
    scoped_eligibility_digest: Optional[str]
    bound_rule_version: Optional[str]
    bound_nonce: Optional[str]
    expires_at_epoch: Optional[int]
    reason_codes: Tuple[ReasonCode, ...]
    invariant_results: Tuple[InvariantResult, ...]
    is_bearer_credential: Literal[False] = False

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        _require(type(self.verdict) is Verdict, "verdict must be Verdict")
        _require(
            self.is_bearer_credential is False,
            "DecisionVerdict can never be a bearer credential",
        )
        _require(
            type(self.reason_codes) is tuple
            and len(self.reason_codes) >= 1
            and all(type(rc) is ReasonCode for rc in self.reason_codes),
            "reason_codes must be a non-empty tuple of ReasonCode",
        )
        _require(
            tuple(sorted(set(self.reason_codes), key=lambda rc: REASON_PRIORITY[rc]))
            == self.reason_codes,
            "reason_codes must be unique and priority-ordered",
        )
        _require(
            type(self.invariant_results) is tuple
            and len(self.invariant_results) == len(INVARIANT_IDS)
            and all(type(ir) is InvariantResult for ir in self.invariant_results),
            "invariant_results must contain exactly GAI-01..GAI-14",
        )
        _require(
            tuple(ir.invariant_id for ir in self.invariant_results) == INVARIANT_IDS,
            "invariant_results must be ordered GAI-01..GAI-14",
        )
        _require_optional_ident(self.bound_rule_version, "bound_rule_version")
        _require_optional_ident(self.bound_nonce, "bound_nonce")

        if self.verdict is Verdict.ALLOW:
            _require(
                self.scoped_eligibility_digest is not None,
                "ALLOW requires scoped_eligibility_digest",
            )
            _require_digest(
                self.scoped_eligibility_digest,
                allow_empty=False,
                name="scoped_eligibility_digest",
            )
            _require(self.bound_rule_version is not None, "ALLOW requires bound_rule_version")
            _require(self.bound_nonce is not None, "ALLOW requires bound_nonce")
            _require(self.expires_at_epoch is not None, "ALLOW requires expires_at_epoch")
            _require_int(self.expires_at_epoch, min_value=1, name="expires_at_epoch")
            _require(
                self.reason_codes == (ReasonCode.CONSTRAINTS_SATISFIED,),
                "ALLOW must carry CONSTRAINTS_SATISFIED only",
            )
            _require(
                all(ir.status is InvariantStatus.PASS for ir in self.invariant_results),
                "ALLOW requires every invariant to PASS",
            )
        else:
            _require(
                self.scoped_eligibility_digest is None,
                "REVIEW/DENY must never carry scoped_eligibility_digest",
            )
            _require(
                self.expires_at_epoch is None,
                "REVIEW/DENY must never carry expires_at_epoch",
            )
            _require(
                ReasonCode.CONSTRAINTS_SATISFIED not in self.reason_codes,
                "REVIEW/DENY cannot carry CONSTRAINTS_SATISFIED",
            )
            if self.verdict is Verdict.REVIEW:
                _require(
                    all(rc in REVIEW_REASONS for rc in self.reason_codes),
                    "REVIEW reason_codes must all be REVIEW reasons",
                )
                _require(
                    all(ir.status is not InvariantStatus.FAIL for ir in self.invariant_results),
                    "REVIEW cannot contain FAIL invariant results",
                )
            else:
                _require(
                    any(rc in DENY_REASONS for rc in self.reason_codes),
                    "DENY must contain at least one DENY reason",
                )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "scoped_eligibility_digest": self.scoped_eligibility_digest,
            "bound_rule_version": self.bound_rule_version,
            "bound_nonce": self.bound_nonce,
            "expires_at_epoch": self.expires_at_epoch,
            "reason_codes": [rc.value for rc in self.reason_codes],
            "invariant_results": [ir.to_dict() for ir in self.invariant_results],
            "is_bearer_credential": self.is_bearer_credential,
        }

    def to_audit_dict(self) -> Dict[str, Any]:
        """Minimized redacted audit projection; omits sensitive inputs and raw proposals."""
        return {
            "schema_version": SCHEMA_VERSION,
            "evaluator_version": EVALUATOR_VERSION,
            "verdict": self.verdict.value,
            "reason_codes": [rc.value for rc in self.reason_codes],
            "scoped_eligibility_digest": self.scoped_eligibility_digest,
            "bound_rule_version": self.bound_rule_version,
            "bound_nonce": self.bound_nonce,
            "expires_at_epoch": self.expires_at_epoch,
            "is_bearer_credential": False,
            "invariants": [
                {
                    "id": ir.invariant_id,
                    "status": ir.status.value,
                    "reason": ir.reason_code.value,
                }
                for ir in self.invariant_results
            ],
        }

    @classmethod
    def from_dict(cls, value: Any) -> DecisionVerdict:
        data = _check_dict_keys(
            value,
            required=(
                "verdict",
                "scoped_eligibility_digest",
                "bound_rule_version",
                "bound_nonce",
                "expires_at_epoch",
                "reason_codes",
                "invariant_results",
            ),
            optional=("is_bearer_credential",),
            name="DecisionVerdict",
        )
        raw_reasons = data["reason_codes"]
        _require(
            type(raw_reasons) is list or type(raw_reasons) is tuple,
            "reason_codes must be a sequence",
        )
        _require(len(raw_reasons) <= MAX_LIST_LEN, "reason_codes exceeds max length")
        reasons = tuple(
            _parse_enum(ReasonCode, item, "reason_code") for item in raw_reasons
        )
        raw_invariants = data["invariant_results"]
        _require(
            type(raw_invariants) is list or type(raw_invariants) is tuple,
            "invariant_results must be a sequence",
        )
        _require(
            len(raw_invariants) == len(INVARIANT_IDS),
            "invariant_results must contain exactly 14 entries",
        )
        invariants = tuple(
            ir if type(ir) is InvariantResult else InvariantResult.from_dict(ir)
            for ir in raw_invariants
        )
        return cls(
            verdict=_parse_enum(Verdict, data["verdict"], "verdict"),
            scoped_eligibility_digest=data["scoped_eligibility_digest"],
            bound_rule_version=data["bound_rule_version"],
            bound_nonce=data["bound_nonce"],
            expires_at_epoch=data["expires_at_epoch"],
            reason_codes=reasons,
            invariant_results=invariants,
            is_bearer_credential=data.get("is_bearer_credential", False),
        )


_SCHEMA_RECORD_TYPES = (
    IdentityContext,
    ObservationScope,
    AsymmetricRule,
    WorldRulesSnapshot,
    MutationSpec,
    ActionProposal,
    EvaluationContext,
    InvariantResult,
    DecisionVerdict,
)

__all__ = [
    "SCHEMA_VERSION",
    "EVALUATOR_VERSION",
    "DEFAULT_POLICY_VERSION",
    "MAX_ID_LEN",
    "MAX_TEXT_LEN",
    "MAX_LIST_LEN",
    "MAX_MAP_ENTRIES",
    "MAX_JSON_BYTES",
    "MAX_DEPTH",
    "MAX_INT",
    "MIN_INT",
    "INVARIANT_IDS",
    "ALLOWED_MUTATION_KINDS",
    "ALLOWED_IDENTITY_STATUSES",
    "DENY_REASONS",
    "REVIEW_REASONS",
    "REASON_PRIORITY",
    "SchemaError",
    "Verdict",
    "InvariantStatus",
    "ReasonCode",
    "IdentityContext",
    "ObservationScope",
    "AsymmetricRule",
    "WorldRulesSnapshot",
    "MutationSpec",
    "ActionProposal",
    "EvaluationContext",
    "InvariantResult",
    "DecisionVerdict",
    "canonical_json_bytes",
    "canonical_sha256",
    "parse_strict_json_bytes",
    "compute_proposal_payload_hash",
    "compute_replay_set_digest",
]
