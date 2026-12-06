# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Non-authorizing geometric research observer for the Cybersecurity Domain.

It has no execute/authorize method, adapter, mutable policy, clock, network,
or replay ledger. Comparing with an existing decision cannot change that
decision. The counterfactual is evidence for research, not a permission token.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from ..cybersecurity import (
    ActionTier,
    CybersecurityAuditRecord,
    CybersecurityDecision,
    CybersecurityReason,
    DecisionOutcome,
    MAX_URL_LENGTH,
    PolicyIdentifier,
)
from .acceptance_window import (
    AcceptanceWindow,
    HyperrectangleWindow,
    HypersphereWindow,
    WindowEvaluation,
    WindowReason,
    _is_rational_window,
)
from .calibration import CalibrationArtifact
from .invariants import (
    MAX_AGE_MS,
    MAX_EPOCH_MS,
    NUMERICAL_CONTRACT,
    RESEARCH_POLICY_ID,
    GeometricDisposition,
    GeometricReason,
    ObservationCheck,
    ObservationContext,
    SecurityObservation,
    check_observation,
    _counterfactual_pass,
    _frame_observation,
    _fingerprint,
    _identifier,
    _integer,
    _require,
)
from .projection import ProjectionConfig, ProjectionKind, ProjectionResult


@dataclass(frozen=True)
class GeometricConfig:
    projection: ProjectionConfig
    window: AcceptanceWindow
    max_age_ms: int
    calibration: Optional[CalibrationArtifact] = field(default=None, repr=False)
    configuration_id: str = field(init=False)

    def __post_init__(self) -> None:
        _require(
            type(self.projection) is ProjectionConfig
            and type(self.window) in (HyperrectangleWindow, HypersphereWindow),
            "invalid projection or acceptance window",
        )
        _require(
            self.window.dimension == self.projection.projected_dimension
            and self.window.normalizer_squared == self.projection.normalizer_squared,
            "window dimension or scale does not match projection",
        )
        _require(
            self.projection.kind is not ProjectionKind.RATIONAL_ORTHOGONAL
            or _is_rational_window(self.window),
            "rational reference requires a rational window",
        )
        _require(_integer(self.max_age_ms, 0, MAX_AGE_MS), "invalid freshness limit")
        if self.calibration is not None:
            _require(
                type(self.calibration) is CalibrationArtifact
                and self.calibration.require_window(self.projection) == self.window,
                "calibration artifact does not establish the selected window",
            )
        object.__setattr__(
            self,
            "configuration_id",
            _fingerprint(
                "geometric-config/v1",
                {
                    "policy_id": RESEARCH_POLICY_ID,
                    "numerical_contract": NUMERICAL_CONTRACT,
                    "projection_id": self.projection.projection_id,
                    "schema_id": self.projection.schema.schema_id,
                    "window_id": self.window.window_id,
                    "max_age_ms": self.max_age_ms,
                    "calibration_id": (
                        self.calibration.artifact_id if self.calibration else None
                    ),
                },
            ),
        )

    @classmethod
    def from_calibration(
        cls,
        projection: ProjectionConfig,
        artifact: CalibrationArtifact,
        *,
        max_age_ms: int,
    ) -> GeometricConfig:
        """Explicit construction of a new observer configuration, never an update."""
        _require(type(artifact) is CalibrationArtifact, "invalid calibration artifact")
        return cls(
            projection, artifact.require_window(projection), max_age_ms, artifact
        )


def _observation_payload(observation: SecurityObservation) -> dict:
    return {
        "schema_id": observation.schema_id,
        "request_id": observation.request_id,
        "observation_id": observation.observation_id,
        "observed_at_ms": observation.observed_at_ms,
        "readings": [
            (item.name, item.ticks, item.origin.value) for item in observation.readings
        ],
    }


def _observation_id(observation: SecurityObservation) -> str:
    return _fingerprint("geometric-observation/v1", _observation_payload(observation))


@dataclass(frozen=True)
class GeometricAuditRecord:
    configuration_id: str
    schema_id: str
    projection_id: str
    window_id: str
    calibration_id: Optional[str]
    projection_kind: ProjectionKind
    ambient_dimension: int
    projected_dimension: int
    discarded_dimensions: int
    internal_lattice_injective: bool
    disposition: GeometricDisposition
    reason: GeometricReason
    observation: Optional[SecurityObservation]
    context: Optional[ObservationContext]
    projection: Optional[ProjectionResult]
    window_evaluation: Optional[WindowEvaluation]
    policy_id: str = field(init=False, default=RESEARCH_POLICY_ID)
    numerical_contract: str = field(init=False, default=NUMERICAL_CONTRACT)
    experimental_only: bool = field(init=False, default=True)
    evidence_digest: Optional[str] = field(init=False)
    context_digest: Optional[str] = field(init=False)
    audit_id: str = field(init=False)

    def __post_init__(self) -> None:
        # All input frames here have already passed bounded structural checks.
        # Invalid unframeable objects are explicitly absent, never serialized.
        observation_digest = (
            _observation_id(self.observation) if self.observation is not None else None
        )
        context_digest = (
            _fingerprint("geometric-context/v1", asdict(self.context))
            if self.context is not None
            else None
        )
        object.__setattr__(self, "evidence_digest", observation_digest)
        object.__setattr__(self, "context_digest", context_digest)
        projection = self.projection
        evaluation = self.window_evaluation
        object.__setattr__(
            self,
            "audit_id",
            _fingerprint(
                "geometric-audit/v1",
                {
                    "configuration_id": self.configuration_id,
                    "schema_id": self.schema_id,
                    "projection_id": self.projection_id,
                    "window_id": self.window_id,
                    "calibration_id": self.calibration_id,
                    "projection_kind": self.projection_kind.value,
                    "ambient_dimension": self.ambient_dimension,
                    "projected_dimension": self.projected_dimension,
                    "discarded_dimensions": self.discarded_dimensions,
                    "internal_lattice_injective": self.internal_lattice_injective,
                    "policy_id": self.policy_id,
                    "numerical_contract": self.numerical_contract,
                    "experimental_only": self.experimental_only,
                    "disposition": self.disposition.value,
                    "reason": self.reason.value,
                    "evidence_digest": observation_digest,
                    "context_digest": context_digest,
                    "projection": (
                        None
                        if projection is None
                        else {
                            "projection_id": projection.projection_id,
                            "normalizer_squared": projection.normalizer_squared,
                            "parallel": [
                                (value.a, value.b) for value in projection.parallel
                            ],
                            "perpendicular": [
                                (value.a, value.b) for value in projection.perpendicular
                            ],
                        }
                    ),
                    "window_evaluation": (
                        None if evaluation is None else asdict(evaluation)
                    ),
                },
            ),
        )

    def to_dict(self) -> dict:
        """Bounded JSON-serializable snapshot for an independent research audit."""
        return asdict(self)


@dataclass(frozen=True)
class GeometricDecision:
    audit: GeometricAuditRecord

    @property
    def disposition(self) -> GeometricDisposition:
        return self.audit.disposition

    @property
    def reason(self) -> GeometricReason:
        return self.audit.reason


class ComparisonReason(str, Enum):
    RESEARCH_CONDITIONS_MET = "RESEARCH_CONDITIONS_MET"
    CONTAINMENT_ACTIVE = "CONTAINMENT_ACTIVE"
    CONTAINMENT_UNKNOWN = "CONTAINMENT_UNKNOWN"
    INVALID_EXISTING_DECISION = "INVALID_EXISTING_DECISION"
    MISSING_COMPARISON_BINDING = "MISSING_COMPARISON_BINDING"
    EXISTING_DECISION_BINDING_MISMATCH = "EXISTING_DECISION_BINDING_MISMATCH"
    EXISTING_DECISION_NOT_ALLOWED = "EXISTING_DECISION_NOT_ALLOWED"
    GEOMETRIC_NOT_ACCEPTED = "GEOMETRIC_NOT_ACCEPTED"


@dataclass(frozen=True)
class ExistingDecisionSnapshot:
    """Only recorded fields, not a new authentication or authorization check."""

    request_id: str
    timestamp_us: int
    outcome: DecisionOutcome
    reported_authorized: bool
    reason: CybersecurityReason
    policy_id: PolicyIdentifier
    action_tier: ActionTier
    target_digest: Optional[str]

    def binding_id(self, evidence_digest: str) -> str:
        return _fingerprint(
            "geometric-decision-evidence-binding/v1", [asdict(self), evidence_digest]
        )


def _existing_snapshot(decision: object) -> Optional[ExistingDecisionSnapshot]:
    if (
        type(decision) is not CybersecurityDecision
        or type(decision.audit) is not CybersecurityAuditRecord
        or type(decision.outcome) is not DecisionOutcome
        or type(decision.authorized) is not bool
        or decision.authorized != (decision.outcome is DecisionOutcome.ALLOW)
        or type(decision.reason) is not CybersecurityReason
        or type(decision.policy_id) is not PolicyIdentifier
        or type(decision.action_tier) is not ActionTier
    ):
        return None
    audit = decision.audit
    if (
        not _identifier(audit.request_id)
        or audit.outcome is not decision.outcome
        or audit.reason is not decision.reason
        or audit.policy_id is not decision.policy_id
        or audit.action_tier is not decision.action_tier
        or type(audit.timestamp) is not datetime
        or audit.timestamp.tzinfo is not timezone.utc
    ):
        return None
    url = decision.canonical_url
    if url is not None and (type(url) is not str or len(url) > MAX_URL_LENGTH):
        return None
    if type(audit.canonical_url) is not type(url) or audit.canonical_url != url:
        return None
    if decision.outcome is DecisionOutcome.ALLOW and (
        not url
        or decision.reason is not CybersecurityReason.AUTHORIZED
        or decision.policy_id is not PolicyIdentifier.POLICY_ACTION_AUTHORIZATION
        or type(decision.advisory_signals) is not tuple
        or len(decision.advisory_signals) != 0
        or type(audit.advisory_signals) is not tuple
        or len(audit.advisory_signals) != 0
    ):
        return None
    delta = audit.timestamp - datetime(1970, 1, 1, tzinfo=timezone.utc)
    timestamp_us = (
        delta.days * 86_400 + delta.seconds
    ) * 1_000_000 + delta.microseconds
    if not 0 <= timestamp_us // 1000 <= MAX_EPOCH_MS:
        return None
    return ExistingDecisionSnapshot(
        audit.request_id,
        timestamp_us,
        decision.outcome,
        decision.authorized,
        decision.reason,
        decision.policy_id,
        decision.action_tier,
        _fingerprint("cybersecurity-target/v1", url) if url is not None else None,
    )


def comparison_binding_id(
    decision: CybersecurityDecision, observation: SecurityObservation
) -> Optional[str]:
    """Capture the action/observation pairing independently at trusted ingress."""
    snapshot = _existing_snapshot(decision)
    framed, _ = _frame_observation(observation)
    if snapshot is None or framed is None or snapshot.request_id != framed.request_id:
        return None
    return snapshot.binding_id(_observation_id(framed))


def _matches_context(
    existing: Optional[ExistingDecisionSnapshot],
    ctx: Optional[ObservationContext],
    evidence_digest: Optional[str],
) -> bool:
    return (
        existing is not None
        and ctx is not None
        and ctx.expected_binding_id is not None
        and evidence_digest is not None
        and existing.request_id == ctx.request_id
        and existing.timestamp_us // 1000 == ctx.evaluation_time_ms
        and existing.binding_id(evidence_digest) == ctx.expected_binding_id
    )


@dataclass(frozen=True)
class CounterfactualComparison:
    existing: Optional[ExistingDecisionSnapshot]
    geometric: GeometricDecision
    containment_active: Optional[bool]
    counterfactual_pass: bool
    reason: ComparisonReason
    experimental_only: bool = field(init=False, default=True)
    comparison_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "comparison_id",
            _fingerprint(
                "geometric-comparison/v1",
                {
                    "existing": (
                        asdict(self.existing) if self.existing is not None else None
                    ),
                    "geometric_audit_id": self.geometric.audit.audit_id,
                    "containment_active": self.containment_active,
                    "counterfactual_pass": self.counterfactual_pass,
                    "reason": self.reason.value,
                    "experimental_only": self.experimental_only,
                },
            ),
        )


@dataclass(frozen=True)
class GeometricGovernor:
    """Immutable observer: all state affecting a result is explicit input."""

    configuration: GeometricConfig

    def __post_init__(self) -> None:
        _require(
            type(self.configuration) is GeometricConfig,
            "validated geometric configuration required",
        )

    def _record(
        self,
        check: ObservationCheck,
        disposition: GeometricDisposition,
        reason: GeometricReason,
        projection: Optional[ProjectionResult] = None,
        window_evaluation: Optional[WindowEvaluation] = None,
    ) -> GeometricDecision:
        config = self.configuration
        return GeometricDecision(
            GeometricAuditRecord(
                configuration_id=config.configuration_id,
                schema_id=config.projection.schema.schema_id,
                projection_id=config.projection.projection_id,
                window_id=config.window.window_id,
                calibration_id=(
                    config.calibration.artifact_id if config.calibration else None
                ),
                projection_kind=config.projection.kind,
                ambient_dimension=config.projection.ambient_dimension,
                projected_dimension=config.projection.projected_dimension,
                discarded_dimensions=config.projection.discarded_dimensions,
                internal_lattice_injective=config.projection.internal_lattice_injective,
                disposition=disposition,
                reason=reason,
                observation=check.observation,
                context=check.context,
                projection=projection,
                window_evaluation=window_evaluation,
            )
        )

    def evaluate(
        self, observation: SecurityObservation, context: ObservationContext
    ) -> GeometricDecision:
        config = self.configuration
        check = check_observation(
            config.projection.schema, observation, context, config.max_age_ms
        )
        if check.reason is not None:
            return self._record(
                check, GeometricDisposition.INVALID_EVIDENCE, check.reason
            )
        # Success of the integrity gate establishes both bounded frames.
        assert check.observation is not None and check.context is not None
        projection = None
        try:
            projection = config.projection.project(
                tuple(item.ticks for item in check.observation.readings)
            )
            window = config.window.evaluate(
                projection.perpendicular,
                normalizer_squared=projection.normalizer_squared,
            )
        except Exception:
            # Narrowly scoped to the mathematical evaluation. Unexpected
            # implementation faults cannot produce an accepted disposition;
            # raw exception messages are not copied into the audit.
            return self._record(
                check,
                GeometricDisposition.INVALID_EVIDENCE,
                GeometricReason.MATHEMATICAL_FAILURE,
                projection,
            )
        if window.margin is None or window.reason in (
            WindowReason.INVALID_POINT,
            WindowReason.SCALE_MISMATCH,
        ):
            return self._record(
                check,
                GeometricDisposition.INVALID_EVIDENCE,
                GeometricReason.MATHEMATICAL_FAILURE,
                projection,
                window,
            )
        if not window.member:
            disposition, reason = (
                GeometricDisposition.REJECTED,
                GeometricReason.OUTSIDE_WINDOW,
            )
        elif not check.verified_or_synthetic:
            disposition, reason = (
                GeometricDisposition.REVIEW,
                GeometricReason.OBSERVATION_NOT_VERIFIED,
            )
        else:
            disposition = GeometricDisposition.ACCEPTED
            reason = (
                GeometricReason.ON_BOUNDARY
                if window.reason is WindowReason.ON_BOUNDARY
                else GeometricReason.WITHIN_WINDOW
            )
        return self._record(check, disposition, reason, projection, window)

    def compare(
        self,
        existing_decision: CybersecurityDecision,
        observation: SecurityObservation,
        context: ObservationContext,
        *,
        containment_active: bool,
    ) -> CounterfactualComparison:
        """Evaluate C ∧ G ∧ ¬K counterfactually; never grant execution authority.

        The existing decision and containment state must be supplied by trusted
        integration. A positive comparison requires the independently retained
        decision/observation binding from that integration.
        """
        geometric = self.evaluate(observation, context)
        existing = _existing_snapshot(existing_decision)
        ctx = geometric.audit.context
        contained = containment_active if type(containment_active) is bool else None
        bound = _matches_context(existing, ctx, geometric.audit.evidence_digest)
        allowed = bool(
            bound
            and existing.reported_authorized
            and existing.outcome is DecisionOutcome.ALLOW
        )
        accepted = geometric.disposition is GeometricDisposition.ACCEPTED
        passed = _counterfactual_pass(allowed, accepted, contained)
        if contained is True:
            reason = ComparisonReason.CONTAINMENT_ACTIVE
        elif contained is None:
            reason = ComparisonReason.CONTAINMENT_UNKNOWN
        elif existing is None:
            reason = ComparisonReason.INVALID_EXISTING_DECISION
        elif ctx is not None and ctx.expected_binding_id is None:
            reason = ComparisonReason.MISSING_COMPARISON_BINDING
        elif not bound:
            reason = ComparisonReason.EXISTING_DECISION_BINDING_MISMATCH
        elif not allowed:
            reason = ComparisonReason.EXISTING_DECISION_NOT_ALLOWED
        elif not accepted:
            reason = ComparisonReason.GEOMETRIC_NOT_ACCEPTED
        else:
            reason = ComparisonReason.RESEARCH_CONDITIONS_MET
        return CounterfactualComparison(existing, geometric, contained, passed, reason)
