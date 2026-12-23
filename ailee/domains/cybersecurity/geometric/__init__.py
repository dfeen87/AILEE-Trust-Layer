# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Experimental Phase I geometric research API (opt-in, non-authorizing).

The existing Cybersecurity Domain and Local Computing enforcement are unchanged.
No default window, calibration, external access or execution occurs on import.
"""

from .acceptance_window import (
    HyperrectangleWindow,
    HypersphereWindow,
    MarginKind,
    WindowEvaluation,
    WindowKind,
    WindowReason,
)
from .calibration import (
    CalibrationArtifact,
    CalibrationDataset,
    CalibrationError,
    CalibrationPlan,
    CalibrationReason,
    CalibrationSample,
    CalibrationStatus,
    SampleLabel,
    SplitRole,
    assess_held_out,
    calibrate_window,
)
from .governor import (
    ComparisonReason,
    CounterfactualComparison,
    GeometricAuditRecord,
    GeometricConfig,
    GeometricDecision,
    GeometricGovernor,
    comparison_binding_id,
)
from .invariants import (
    INVARIANTS,
    TICKS_PER_UNIT,
    EvidenceOrigin,
    FeatureReading,
    FeatureSchema,
    FeatureSpec,
    GeometricDisposition,
    GeometricReason,
    GeometricValidationError,
    ObservationContext,
    SecurityObservation,
)
from .projection import ProjectionConfig, ProjectionKind, ProjectionResult, Quadratic

__all__ = [
    "CalibrationArtifact",
    "CalibrationDataset",
    "CalibrationError",
    "CalibrationPlan",
    "CalibrationReason",
    "CalibrationSample",
    "CalibrationStatus",
    "ComparisonReason",
    "CounterfactualComparison",
    "EvidenceOrigin",
    "FeatureReading",
    "FeatureSchema",
    "FeatureSpec",
    "GeometricAuditRecord",
    "GeometricConfig",
    "GeometricDecision",
    "GeometricDisposition",
    "GeometricGovernor",
    "GeometricReason",
    "GeometricValidationError",
    "HyperrectangleWindow",
    "HypersphereWindow",
    "INVARIANTS",
    "MarginKind",
    "ObservationContext",
    "ProjectionConfig",
    "ProjectionKind",
    "ProjectionResult",
    "Quadratic",
    "SampleLabel",
    "SecurityObservation",
    "SplitRole",
    "TICKS_PER_UNIT",
    "WindowEvaluation",
    "WindowKind",
    "WindowReason",
    "assess_held_out",
    "calibrate_window",
    "comparison_binding_id",
]
