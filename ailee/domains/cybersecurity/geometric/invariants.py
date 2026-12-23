# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase I research contracts and bounded synthetic evidence validation.

Neither a well-formed observation nor a content digest authenticates telemetry.
The evaluation context (including replay information) must come from an
independent integration boundary, not from the observation being evaluated.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Optional, Tuple

RESEARCH_POLICY_ID = "ailee/cybersecurity/geometric/phase1/v2"
NUMERICAL_CONTRACT = "integer-quadratic-sqrt2/v1"
TICKS_PER_UNIT = 10_000
MAX_FEATURES = 16
MAX_ABS_TICKS = 1_000_000
MAX_IDENTIFIER_LENGTH = 128
MAX_REPLAY_IDS = 256
MAX_EPOCH_MS = 253_402_300_799_999
MAX_AGE_MS = 86_400_000

# Verification obligations, not a claim of machine-checked formal proof.
INVARIANTS = (
    ("G1", "Determinism"),
    ("G2", "Input integrity"),
    ("G3", "Authority preservation"),
    ("G4", "Containment precedence"),
    ("G5", "Configuration integrity"),
    ("G6", "Evidence binding"),
    ("G7", "No fallback authorization"),
    ("G8", "Computational boundedness"),
    ("G9", "Experimental isolation"),
    ("G10", "Auditability"),
    ("G11", "Calibration integrity"),
    ("G12", "Projection integrity"),
    ("G13", "Observation origin is not authentication"),
)

_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


class GeometricDisposition(str, Enum):
    """Geometric research findings; deliberately not DecisionOutcome."""

    ACCEPTED = "ACCEPTED"
    REVIEW = "REVIEW"
    REJECTED = "REJECTED"
    INVALID_EVIDENCE = "INVALID_EVIDENCE"


class GeometricReason(str, Enum):
    WITHIN_WINDOW = "WITHIN_WINDOW"
    ON_BOUNDARY = "ON_BOUNDARY"
    OUTSIDE_WINDOW = "OUTSIDE_WINDOW"
    OBSERVATION_NOT_VERIFIED = "OBSERVATION_NOT_VERIFIED"
    INVALID_EVIDENCE = "INVALID_EVIDENCE"
    INVALID_CONTEXT = "INVALID_CONTEXT"
    SCHEMA_MISMATCH = "SCHEMA_MISMATCH"
    FEATURE_ORDER_MISMATCH = "FEATURE_ORDER_MISMATCH"
    INVALID_FEATURE_VALUE = "INVALID_FEATURE_VALUE"
    BINDING_MISMATCH = "BINDING_MISMATCH"
    FUTURE_EVIDENCE = "FUTURE_EVIDENCE"
    STALE_EVIDENCE = "STALE_EVIDENCE"
    REPLAYED_EVIDENCE = "REPLAYED_EVIDENCE"
    MATHEMATICAL_FAILURE = "MATHEMATICAL_FAILURE"


class GeometricValidationError(ValueError):
    """A configuration or mathematical input violates the numerical contract."""


def _identifier(value: object) -> bool:
    return (
        type(value) is str
        and 1 <= len(value) <= MAX_IDENTIFIER_LENGTH
        and _IDENTIFIER.fullmatch(value) is not None
    )


def _digest_id(value: object) -> bool:
    return (
        type(value) is str and len(value) == 71 and _DIGEST.fullmatch(value) is not None
    )


def _integer(value: object, lower: int, upper: int) -> bool:
    # Exact built-in types prevent invoking caller-defined arithmetic/coercions.
    return type(value) is int and lower <= value <= upper


def _bounded_tuple(value: object, minimum: int, maximum: int) -> bool:
    return type(value) is tuple and minimum <= len(value) <= maximum


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GeometricValidationError(message)


def _fingerprint(domain: str, payload: object) -> str:
    """Domain-separated content identifier of *already validated* bounded data.

    SHA-256 is used only for reproducibility/binding, not authentication or a
    new cryptographic primitive. Enum values in these records are strings.
    """
    encoded = json.dumps(
        [domain, payload],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class FeatureSpec:
    """One ordered feature, in integer ticks of a normalized, dimensionless unit."""

    name: str
    lower_ticks: int
    upper_ticks: int

    def __post_init__(self) -> None:
        _require(_identifier(self.name), "invalid feature name")
        _require(
            _integer(self.lower_ticks, -MAX_ABS_TICKS, MAX_ABS_TICKS)
            and _integer(self.upper_ticks, -MAX_ABS_TICKS, MAX_ABS_TICKS)
            and self.lower_ticks < self.upper_ticks,
            "invalid feature bounds",
        )


@dataclass(frozen=True)
class FeatureSchema:
    version: str
    normalization_id: str
    features: Tuple[FeatureSpec, ...]
    schema_id: str = field(init=False)

    def __post_init__(self) -> None:
        _require(
            _identifier(self.version) and _identifier(self.normalization_id),
            "invalid schema or normalization identifier",
        )
        _require(
            _bounded_tuple(self.features, 1, MAX_FEATURES), "invalid schema dimensions"
        )
        _require(
            all(type(spec) is FeatureSpec for spec in self.features),
            "invalid feature spec",
        )
        _require(len(set(self.names)) == len(self.features), "duplicate feature names")
        object.__setattr__(
            self,
            "schema_id",
            _fingerprint(
                "feature-schema/v1",
                {
                    "version": self.version,
                    "normalization_id": self.normalization_id,
                    "ticks_per_unit": TICKS_PER_UNIT,
                    "features": [asdict(spec) for spec in self.features],
                },
            ),
        )

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(spec.name for spec in self.features)

    def validate_vector(self, ticks: object) -> Tuple[int, ...]:
        _require(
            _bounded_tuple(ticks, len(self.features), len(self.features)),
            "vector dimension or immutable tuple contract violated",
        )
        _require(
            all(
                _integer(value, spec.lower_ticks, spec.upper_ticks)
                for value, spec in zip(ticks, self.features)
            ),  # type: ignore[arg-type]
            "feature ticks outside bounds or not exact integers",
        )
        return ticks  # type: ignore[return-value]


class EvidenceOrigin(str, Enum):
    SYNTHETIC = "SYNTHETIC"
    VERIFIED_AT_INGRESS = "VERIFIED_AT_INGRESS"
    REPORTED = "REPORTED"
    MODEL_OUTPUT = "MODEL_OUTPUT"


@dataclass(frozen=True)
class FeatureReading:
    name: str
    ticks: int
    origin: EvidenceOrigin


@dataclass(frozen=True)
class SecurityObservation:
    """Untrusted observation frame. Validation occurs at evaluation, not parsing."""

    schema_id: str
    request_id: str
    observation_id: str
    observed_at_ms: int
    readings: Tuple[FeatureReading, ...]


@dataclass(frozen=True)
class ObservationContext:
    """Explicit, independently supplied evaluation state; no implicit clock.

    Prior IDs are a bounded snapshot of the ingress replay state. This does
    not replace durable or atomic replay protection at the trusted boundary.
    """

    request_id: str
    observation_id: str
    evaluation_time_ms: int
    prior_observation_ids: Tuple[str, ...]
    expected_binding_id: Optional[str] = None


@dataclass(frozen=True)
class ObservationCheck:
    observation: Optional[SecurityObservation]
    context: Optional[ObservationContext]
    reason: Optional[GeometricReason]

    @property
    def verified_or_synthetic(self) -> bool:
        return self.observation is not None and all(
            reading.origin
            in (EvidenceOrigin.SYNTHETIC, EvidenceOrigin.VERIFIED_AT_INGRESS)
            for reading in self.observation.readings
        )


def _frame_observation(
    value: object,
) -> Tuple[Optional[SecurityObservation], Optional[GeometricReason]]:
    # Never serialize or echo arbitrary objects, oversized inputs or nonfinite
    # numbers. A structurally bounded rejected frame can still be fingerprinted.
    if (
        type(value) is not SecurityObservation
        or not _digest_id(value.schema_id)
        or not _identifier(value.request_id)
        or not _identifier(value.observation_id)
        or not _integer(value.observed_at_ms, 0, MAX_EPOCH_MS)
        or not _bounded_tuple(value.readings, 0, MAX_FEATURES)
    ):
        return None, GeometricReason.INVALID_EVIDENCE
    for reading in value.readings:
        if (
            type(reading) is not FeatureReading
            or not _identifier(reading.name)
            or type(reading.origin) is not EvidenceOrigin
        ):
            return None, GeometricReason.INVALID_EVIDENCE
        if not _integer(reading.ticks, -MAX_ABS_TICKS, MAX_ABS_TICKS):
            return None, GeometricReason.INVALID_FEATURE_VALUE
    return value, None


def _frame_context(value: object) -> Optional[ObservationContext]:
    if (
        type(value) is not ObservationContext
        or not _identifier(value.request_id)
        or not _identifier(value.observation_id)
        or not _integer(value.evaluation_time_ms, 0, MAX_EPOCH_MS)
        or not _bounded_tuple(value.prior_observation_ids, 0, MAX_REPLAY_IDS)
        or (
            value.expected_binding_id is not None
            and not _digest_id(value.expected_binding_id)
        )
        or not all(_identifier(item) for item in value.prior_observation_ids)
        or len(set(value.prior_observation_ids)) != len(value.prior_observation_ids)
    ):
        return None
    return value


def check_observation(
    schema: FeatureSchema, observation: object, context: object, max_age_ms: int
) -> ObservationCheck:
    """Common integrity gate for every experimental and conventional comparator."""
    _require(
        type(schema) is FeatureSchema and _integer(max_age_ms, 0, MAX_AGE_MS),
        "invalid observation policy",
    )
    obs, error = _frame_observation(observation)
    ctx = _frame_context(context)
    if ctx is None:
        return ObservationCheck(obs, None, GeometricReason.INVALID_CONTEXT)
    if obs is None:
        return ObservationCheck(None, ctx, error)
    if obs.schema_id != schema.schema_id:
        reason = GeometricReason.SCHEMA_MISMATCH
    elif tuple(reading.name for reading in obs.readings) != schema.names:
        reason = GeometricReason.FEATURE_ORDER_MISMATCH
    elif not all(
        _integer(reading.ticks, spec.lower_ticks, spec.upper_ticks)
        for reading, spec in zip(obs.readings, schema.features)
    ):
        reason = GeometricReason.INVALID_FEATURE_VALUE
    elif obs.request_id != ctx.request_id or obs.observation_id != ctx.observation_id:
        reason = GeometricReason.BINDING_MISMATCH
    elif obs.observed_at_ms > ctx.evaluation_time_ms:
        reason = GeometricReason.FUTURE_EVIDENCE
    elif ctx.evaluation_time_ms - obs.observed_at_ms > max_age_ms:
        reason = GeometricReason.STALE_EVIDENCE
    elif obs.observation_id in ctx.prior_observation_ids:
        reason = GeometricReason.REPLAYED_EVIDENCE
    else:
        reason = None
    return ObservationCheck(obs, ctx, reason)


def _counterfactual_pass(
    existing_allowed: object, geometric_accepted: object, containment_active: object
) -> bool:
    """G3/G4/G7 truth table, solely for non-authorizing comparisons."""
    return (
        existing_allowed is True
        and geometric_accepted is True
        and containment_active is False
    )
