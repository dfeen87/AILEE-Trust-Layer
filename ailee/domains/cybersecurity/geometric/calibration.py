# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Versioned, one-shot nominal acceptance calibration for offline research.

The target comes from the workload's stated false-positive budget, not the
approximately 1% cryptographic acceptance target in Krüger–Feeney (May 2026).
Only the calibration split selects a bound; validation may reject but never
changes it. Held-out data cannot enter this fitting interface.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from math import sqrt
from typing import Tuple, Union

from .acceptance_window import (
    AcceptanceWindow,
    HyperrectangleWindow,
    HypersphereWindow,
    WindowKind,
    _coordinates,
    _is_rational_window,
    _max_deviation,
    _squared_distance,
)
from .invariants import (
    GeometricValidationError,
    _bounded_tuple,
    _digest_id,
    _fingerprint,
    _identifier,
    _integer,
    _require,
)
from .projection import ProjectionConfig, ProjectionKind, Quadratic

CALIBRATION_VERSION = "closed-order-statistic/v2"
MAX_CALIBRATION_SAMPLES = 4096
MIN_CALIBRATION_SAMPLES = 64
BASIS_POINTS = 10_000
MIN_TAIL_SAMPLES = 5


class SplitRole(str, Enum):
    CALIBRATION = "CALIBRATION"
    VALIDATION = "VALIDATION"
    HELD_OUT = "HELD_OUT"


class SampleLabel(str, Enum):
    NOMINAL = "NOMINAL"
    NON_NOMINAL = "NON_NOMINAL"


class CalibrationStatus(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"


class CalibrationReason(str, Enum):
    CALIBRATED = "CALIBRATED"
    INVALID_DATASET = "INVALID_DATASET"
    INSUFFICIENT_SAMPLES = "INSUFFICIENT_SAMPLES"
    WRONG_PARTITION = "WRONG_PARTITION"
    NON_NOMINAL_SAMPLE = "NON_NOMINAL_SAMPLE"
    SPLIT_OVERLAP = "SPLIT_OVERLAP"
    DEGENERATE_DATASET = "DEGENERATE_DATASET"
    CONFIGURATION_MISMATCH = "CONFIGURATION_MISMATCH"
    INVALID_BOUND = "INVALID_BOUND"
    FIT_TARGET_MISSED = "FIT_TARGET_MISSED"
    VALIDATION_TARGET_MISSED = "VALIDATION_TARGET_MISSED"
    ARTIFACT_MISMATCH = "ARTIFACT_MISMATCH"


class CalibrationError(GeometricValidationError):
    def __init__(self, reason: CalibrationReason):
        super().__init__(reason.value)
        self.reason = reason


@dataclass(frozen=True)
class CalibrationSample:
    sample_id: str
    ticks: Tuple[int, ...]
    label: SampleLabel


@dataclass(frozen=True)
class CalibrationDataset:
    """Caller-declared, independently selected split; labels are not authenticated."""

    dataset_id: str
    workload_id: str
    schema_id: str
    role: SplitRole
    seed: int
    samples: Tuple[CalibrationSample, ...]


@dataclass(frozen=True)
class CalibrationPlan:
    geometry: WindowKind
    center: Tuple[Quadratic, ...]
    target_acceptance_bps: int
    fit_tolerance_bps: int
    validation_tolerance_bps: int
    min_samples: int = 128

    def __post_init__(self) -> None:
        _require(
            type(self.geometry) is WindowKind and _coordinates(self.center),
            "invalid calibration geometry or center",
        )
        _require(
            _integer(self.target_acceptance_bps, 1, BASIS_POINTS - 1),
            "invalid target acceptance",
        )
        tail = min(
            self.target_acceptance_bps, BASIS_POINTS - self.target_acceptance_bps
        )
        _require(
            _integer(self.fit_tolerance_bps, 0, tail - 1)
            and _integer(self.validation_tolerance_bps, 0, tail - 1),
            "invalid target tolerance",
        )
        _require(
            _integer(
                self.min_samples, MIN_CALIBRATION_SAMPLES, MAX_CALIBRATION_SAMPLES
            ),
            "invalid minimum sample count",
        )


@dataclass(frozen=True)
class RateEvidence:
    accepted: int
    total: int

    def __post_init__(self) -> None:
        _require(
            _integer(self.total, 1, MAX_CALIBRATION_SAMPLES)
            and _integer(self.accepted, 0, self.total),
            "invalid rate counts",
        )

    @property
    def acceptance_rate(self) -> float:
        """Reporting only; never used in calibration or decision arithmetic."""
        return self.accepted / self.total

    def wilson_interval(self) -> Tuple[float, float]:
        """Approximate 95% binomial Wilson interval; reporting, not a gate."""
        p, n, z = self.acceptance_rate, self.total, 1.959963984540054
        denom = 1 + z * z / n
        mid = (p + z * z / (2 * n)) / denom
        half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
        return max(0.0, mid - half), min(1.0, mid + half)

    def within_target(self, target_bps: int, tolerance_bps: int) -> bool:
        return (
            abs(self.accepted * BASIS_POINTS - self.total * target_bps)
            <= self.total * tolerance_bps
        )


@dataclass(frozen=True)
class SplitReport:
    dataset_id: str
    workload_id: str
    role: SplitRole
    seed: int
    fingerprint: str
    tick_multiset_id: str
    rate: RateEvidence
    sample_ids: Tuple[str, ...] = field(repr=False)

    def __post_init__(self) -> None:
        _require(
            _identifier(self.dataset_id)
            and _identifier(self.workload_id)
            and type(self.role) is SplitRole
            and _integer(self.seed, 0, 2**32 - 1)
            and _digest_id(self.fingerprint)
            and _digest_id(self.tick_multiset_id)
            and type(self.rate) is RateEvidence,
            "invalid split report",
        )
        _require(
            _bounded_tuple(self.sample_ids, self.rate.total, self.rate.total)
            and all(_identifier(item) for item in self.sample_ids)
            and len(set(self.sample_ids)) == len(self.sample_ids),
            "invalid split report sample ids",
        )


@dataclass(frozen=True)
class CalibrationArtifact:
    schema_id: str
    projection_id: str
    plan: CalibrationPlan
    calibration: SplitReport
    validation: SplitReport
    candidate_window: AcceptanceWindow
    ties_at_bound: int
    status: CalibrationStatus
    reason: CalibrationReason
    artifact_id: str = field(init=False)
    version: str = field(init=False, default=CALIBRATION_VERSION)
    selection_passes: int = field(init=False, default=1)

    def __post_init__(self) -> None:
        _require(
            _digest_id(self.schema_id)
            and _digest_id(self.projection_id)
            and type(self.plan) is CalibrationPlan
            and type(self.calibration) is SplitReport
            and type(self.validation) is SplitReport
            and type(self.candidate_window) in (HyperrectangleWindow, HypersphereWindow)
            and type(self.status) is CalibrationStatus
            and type(self.reason) is CalibrationReason,
            "invalid calibration artifact",
        )
        _require(
            self.calibration.role is SplitRole.CALIBRATION
            and self.validation.role is SplitRole.VALIDATION
            and self.calibration.workload_id == self.validation.workload_id
            and self.calibration.dataset_id != self.validation.dataset_id
            and self.calibration.seed != self.validation.seed
            and self.calibration.tick_multiset_id != self.validation.tick_multiset_id
            and not set(self.calibration.sample_ids).intersection(
                self.validation.sample_ids
            ),
            "calibration artifact splits overlap",
        )
        tail = min(
            self.plan.target_acceptance_bps,
            BASIS_POINTS - self.plan.target_acceptance_bps,
        )
        _require(
            all(
                report.rate.total >= self.plan.min_samples
                and tail * report.rate.total >= MIN_TAIL_SAMPLES * BASIS_POINTS
                for report in (self.calibration, self.validation)
            ),
            "insufficient artifact sample counts",
        )
        fit_rate = self.calibration.rate
        rank = _target_rank(fit_rate.total, self.plan.target_acceptance_bps)
        _require(
            self.candidate_window.kind is self.plan.geometry
            and self.candidate_window.dimension == len(self.plan.center)
            and _integer(self.ties_at_bound, 1, fit_rate.accepted)
            and fit_rate.accepted - self.ties_at_bound < rank <= fit_rate.accepted,
            "inconsistent calibration geometry, closed rank or ties",
        )
        if type(self.candidate_window) is HypersphereWindow:
            _require(
                self.candidate_window.center == self.plan.center,
                "calibration sphere center mismatch",
            )
        else:
            box = self.candidate_window
            widths = tuple(
                hi - center for hi, center in zip(box.upper, self.plan.center)
            )
            _require(
                all(
                    center - lo == width
                    for center, lo, width in zip(self.plan.center, box.lower, widths)
                )
                and all(width == widths[0] for width in widths),
                "calibration box center or width mismatch",
            )
        fit_ok = self.calibration.rate.within_target(
            self.plan.target_acceptance_bps, self.plan.fit_tolerance_bps
        )
        validation_ok = self.validation.rate.within_target(
            self.plan.target_acceptance_bps, self.plan.validation_tolerance_bps
        )
        expected_reason = (
            CalibrationReason.FIT_TARGET_MISSED
            if not fit_ok
            else (
                CalibrationReason.VALIDATION_TARGET_MISSED
                if not validation_ok
                else CalibrationReason.CALIBRATED
            )
        )
        _require(
            self.reason is expected_reason
            and self.status
            is (
                CalibrationStatus.PASSED
                if fit_ok and validation_ok
                else CalibrationStatus.FAILED
            ),
            "inconsistent calibration status",
        )
        # Include both immutable split identities and observed counts. The fit
        # candidate's identity is independent of validation observations.
        object.__setattr__(
            self,
            "artifact_id",
            _fingerprint(
                "calibration-artifact/v2",
                {
                    "version": self.version,
                    "schema_id": self.schema_id,
                    "projection_id": self.projection_id,
                    "plan": asdict(self.plan),
                    "fit_split": asdict(self.calibration),
                    "validation_split": asdict(self.validation),
                    "window_id": self.candidate_window.window_id,
                    "ties_at_bound": self.ties_at_bound,
                    "status": self.status.value,
                    "reason": self.reason.value,
                },
            ),
        )

    def require_window(self, projection: ProjectionConfig) -> AcceptanceWindow:
        """Explicit selection only; failed artifacts never supply a usable window."""
        if (
            type(projection) is not ProjectionConfig
            or projection.projection_id != self.projection_id
            or projection.schema.schema_id != self.schema_id
            or projection.normalizer_squared != self.candidate_window.normalizer_squared
            or projection.projected_dimension != self.candidate_window.dimension
            or (
                projection.kind is ProjectionKind.RATIONAL_ORTHOGONAL
                and not _is_rational_window(self.candidate_window)
            )
        ):
            raise CalibrationError(CalibrationReason.CONFIGURATION_MISMATCH)
        if (
            self.status is not CalibrationStatus.PASSED
            or self.reason is not CalibrationReason.CALIBRATED
        ):
            raise CalibrationError(self.reason)
        return self.candidate_window

    def verify_sources(
        self,
        projection: ProjectionConfig,
        calibration: CalibrationDataset,
        validation: CalibrationDataset,
    ) -> None:
        """Replay the complete artifact from independently retained source frames."""
        if self != calibrate_window(projection, self.plan, calibration, validation):
            raise CalibrationError(CalibrationReason.ARTIFACT_MISMATCH)


def _validate_split(
    projection: ProjectionConfig,
    plan: CalibrationPlan,
    dataset: object,
    expected_role: SplitRole,
) -> CalibrationDataset:
    if (
        type(dataset) is not CalibrationDataset
        or not _identifier(dataset.dataset_id)
        or not _identifier(dataset.workload_id)
        or not _digest_id(dataset.schema_id)
        or dataset.schema_id != projection.schema.schema_id
        or not _integer(dataset.seed, 0, 2**32 - 1)
        or type(dataset.role) is not SplitRole
        or not _bounded_tuple(dataset.samples, 0, MAX_CALIBRATION_SAMPLES)
    ):
        raise CalibrationError(CalibrationReason.INVALID_DATASET)
    if dataset.role is not expected_role:
        raise CalibrationError(CalibrationReason.WRONG_PARTITION)
    n = len(dataset.samples)
    if (
        n < plan.min_samples
        or min(plan.target_acceptance_bps, BASIS_POINTS - plan.target_acceptance_bps)
        * n
        < MIN_TAIL_SAMPLES * BASIS_POINTS
    ):
        raise CalibrationError(CalibrationReason.INSUFFICIENT_SAMPLES)
    ids = set()
    for sample in dataset.samples:
        if (
            type(sample) is not CalibrationSample
            or not _identifier(sample.sample_id)
            or sample.sample_id in ids
            or type(sample.label) is not SampleLabel
        ):
            raise CalibrationError(CalibrationReason.INVALID_DATASET)
        if sample.label is not SampleLabel.NOMINAL:
            raise CalibrationError(CalibrationReason.NON_NOMINAL_SAMPLE)
        try:
            projection.schema.validate_vector(sample.ticks)
        except GeometricValidationError:
            raise CalibrationError(CalibrationReason.INVALID_DATASET) from None
        ids.add(sample.sample_id)
    # Simple non-representativeness check, not a guarantee that samples are
    # independent, truthful or representative of a real operational population.
    if any(
        len({sample.ticks[i] for sample in dataset.samples}) < 2
        for i in range(projection.ambient_dimension)
    ):
        raise CalibrationError(CalibrationReason.DEGENERATE_DATASET)
    return dataset


def _tick_multiset_id(dataset: CalibrationDataset) -> str:
    # Preserve multiplicities, ignoring order and declared identity.
    return _fingerprint(
        "calibration-tick-multiset/v1", sorted(s.ticks for s in dataset.samples)
    )


def _disjoint(
    left: Union[CalibrationDataset, SplitReport], right: CalibrationDataset
) -> None:
    if isinstance(left, SplitReport):
        left_ids, left_content = left.sample_ids, left.tick_multiset_id
    else:
        left_ids, left_content = _sample_ids(left), _tick_multiset_id(left)
    if (
        left.dataset_id == right.dataset_id
        or left.seed == right.seed
        or set(left_ids).intersection(sample.sample_id for sample in right.samples)
        or left_content == _tick_multiset_id(right)
    ):
        raise CalibrationError(CalibrationReason.SPLIT_OVERLAP)


def _sample_ids(dataset: CalibrationDataset) -> Tuple[str, ...]:
    return tuple(sample.sample_id for sample in dataset.samples)


def _split_report(dataset: CalibrationDataset, accepted: int) -> SplitReport:
    # The input order is retained and bound, even though quantile selection is
    # order independent. Hash only bounded, fully validated sample frames.
    fingerprint = _fingerprint(
        "calibration-dataset/v1",
        {
            "dataset_id": dataset.dataset_id,
            "workload_id": dataset.workload_id,
            "schema_id": dataset.schema_id,
            "role": dataset.role.value,
            "seed": dataset.seed,
            "samples": [
                (item.sample_id, item.ticks, item.label.value)
                for item in dataset.samples
            ],
        },
    )
    return SplitReport(
        dataset.dataset_id,
        dataset.workload_id,
        dataset.role,
        dataset.seed,
        fingerprint,
        _tick_multiset_id(dataset),
        RateEvidence(accepted, len(dataset.samples)),
        _sample_ids(dataset),
    )


def _points(
    projection: ProjectionConfig,
    dataset: CalibrationDataset,
    *,
    require_diversity: bool,
) -> Tuple[Tuple[Quadratic, ...], ...]:
    points = tuple(
        projection.project(sample.ticks).perpendicular for sample in dataset.samples
    )
    if require_diversity and any(
        len({point[i] for point in points}) < 2
        for i in range(projection.projected_dimension)
    ):
        raise CalibrationError(CalibrationReason.DEGENERATE_DATASET)
    return points


def _target_rank(count: int, target_bps: int) -> int:
    # Closed quantile with integer round-half-up target rank.
    return (count * target_bps + BASIS_POINTS // 2) // BASIS_POINTS


def calibrate_window(
    projection: ProjectionConfig,
    plan: CalibrationPlan,
    calibration: CalibrationDataset,
    validation: CalibrationDataset,
) -> CalibrationArtifact:
    """A single bounded O(n log n) order-statistic selection; no retries or tuning."""
    if (
        type(projection) is not ProjectionConfig
        or type(plan) is not CalibrationPlan
        or len(plan.center) != projection.projected_dimension
        or (
            projection.kind is ProjectionKind.RATIONAL_ORTHOGONAL
            and any(c.b for c in plan.center)
        )
    ):
        raise CalibrationError(CalibrationReason.CONFIGURATION_MISMATCH)
    fit = _validate_split(projection, plan, calibration, SplitRole.CALIBRATION)
    check = _validate_split(projection, plan, validation, SplitRole.VALIDATION)
    if fit.workload_id != check.workload_id:
        raise CalibrationError(CalibrationReason.CONFIGURATION_MISMATCH)
    _disjoint(fit, check)
    fit_points = _points(projection, fit, require_diversity=True)
    score = (
        _squared_distance if plan.geometry is WindowKind.HYPERSPHERE else _max_deviation
    )
    fit_scores = sorted(score(point, plan.center) for point in fit_points)
    rank = _target_rank(len(fit_scores), plan.target_acceptance_bps)
    bound = fit_scores[rank - 1]
    try:
        if plan.geometry is WindowKind.HYPERSPHERE:
            window: AcceptanceWindow = HypersphereWindow(
                plan.center, bound, projection.normalizer_squared
            )
        else:
            window = HyperrectangleWindow(
                tuple(c - bound for c in plan.center),
                tuple(c + bound for c in plan.center),
                projection.normalizer_squared,
            )
    except GeometricValidationError:
        raise CalibrationError(CalibrationReason.INVALID_BOUND) from None

    # No validation statistics enter candidate selection. Validation cannot
    # cause a different window to be chosen, even when the target is missed.
    validation_points = _points(projection, check, require_diversity=True)
    fit_report = _split_report(fit, sum(s <= bound for s in fit_scores))
    validation_report = _split_report(
        check,
        sum(
            window.evaluate(
                point, normalizer_squared=projection.normalizer_squared
            ).member
            for point in validation_points
        ),
    )
    if not fit_report.rate.within_target(
        plan.target_acceptance_bps, plan.fit_tolerance_bps
    ):
        status, reason = CalibrationStatus.FAILED, CalibrationReason.FIT_TARGET_MISSED
    elif not validation_report.rate.within_target(
        plan.target_acceptance_bps, plan.validation_tolerance_bps
    ):
        status, reason = (
            CalibrationStatus.FAILED,
            CalibrationReason.VALIDATION_TARGET_MISSED,
        )
    else:
        status, reason = CalibrationStatus.PASSED, CalibrationReason.CALIBRATED
    return CalibrationArtifact(
        projection.schema.schema_id,
        projection.projection_id,
        plan,
        fit_report,
        validation_report,
        window,
        sum(s == bound for s in fit_scores),
        status,
        reason,
    )


def assess_held_out(
    projection: ProjectionConfig,
    artifact: CalibrationArtifact,
    held_out: CalibrationDataset,
) -> SplitReport:
    """Read-only measurement of a nominal held-out split; never alters a bound."""
    if type(artifact) is not CalibrationArtifact:
        raise CalibrationError(CalibrationReason.CONFIGURATION_MISMATCH)
    window = artifact.require_window(projection)
    dataset = _validate_split(projection, artifact.plan, held_out, SplitRole.HELD_OUT)
    if dataset.workload_id != artifact.calibration.workload_id:
        raise CalibrationError(CalibrationReason.CONFIGURATION_MISMATCH)
    for report in (artifact.calibration, artifact.validation):
        _disjoint(report, dataset)
    return _split_report(
        dataset,
        sum(
            window.evaluate(
                point, normalizer_squared=projection.normalizer_squared
            ).member
            for point in _points(projection, dataset, require_diversity=False)
        ),
    )
