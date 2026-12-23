# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Fixed, offline Phase I comparison. See docs/CYBERSECURITY_GEOMETRIC.md.

This is a synthetic research harness, not an ingress, attack generator,
adaptive search, or execution tool. It accepts no targets, live telemetry or
user-supplied workloads. Only the versioned, predeclared cohorts below are
evaluated. No wrapper or adapter is invoked.

Run from the repository root:
    python -m scripts.cybersecurity_geometric_benchmark --output results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Optional, Tuple

from ailee.domains.cybersecurity import (
    ActionTier,
    CybersecurityAuthorizationRequest,
    CybersecurityGovernor,
    DecisionOutcome,
    UntrustedContentContext,
)
from ailee.domains.cybersecurity.geometric import (
    CalibrationDataset,
    CalibrationError,
    CalibrationPlan,
    CalibrationSample,
    CalibrationStatus,
    EvidenceOrigin,
    FeatureReading,
    FeatureSchema,
    FeatureSpec,
    GeometricConfig,
    GeometricGovernor,
    HyperrectangleWindow,
    HypersphereWindow,
    ObservationContext,
    ProjectionConfig,
    Quadratic,
    SampleLabel,
    SecurityObservation,
    SplitRole,
    TICKS_PER_UNIT,
    WindowKind,
    assess_held_out,
    calibrate_window,
    comparison_binding_id,
)
from ailee.domains.cybersecurity.geometric.calibration import (
    RateEvidence,
    _disjoint,
    _split_report,
    _target_rank,
    _validate_split,
)
from ailee.domains.cybersecurity.geometric.governor import (
    _existing_snapshot,
    _observation_id,
    _matches_context,
)
from ailee.domains.cybersecurity.geometric.invariants import (
    RESEARCH_POLICY_ID,
    _counterfactual_pass,
    _fingerprint,
    check_observation,
)

PROTOCOL = "geometric-cybersecurity-phase1/v1"
BASELINE_MAIN = "c3bb40a5807760e8d094ed5b001f7fb2042daee7"
SEEDS = (20260529, 20260601, 20260607)
FIT_N = 2048
VALIDATION_N = 2048
NOMINAL_N = 2048
COHORT_N = 384
SHIFT_N = 512
STRESS_REPEATS = 512
TARGET_BPS = 9500
FIT_TOLERANCE_BPS = 25
VALIDATION_TOLERANCE_BPS = 250
MATCHED_FPR_TOLERANCE_BPS = 150
MAX_AGE_MS = 1000
RIDGE_TICKS_SQUARED = 25**2
FIXED_WINDOW_TICKS = 1000  # Uncalibrated descriptive ablation only.
EVAL_TIME = datetime(2026, 5, 29, 12, 0, tzinfo=timezone.utc)
EVAL_MS = 1_780_056_000_000  # Explicit epoch milliseconds, checked below.
WORKLOAD_ID = "synthetic-correlated-deviations/v1"
COHORTS = (
    "individual_resource_deviation",
    "coordinated_mixed_deviation",
    "coordinated_common_mode",
    "simulated_privilege_deviation",
    "simulated_file_activity_deviation",
    "simulated_network_deviation",
)
MODEL_NAMES = (
    "A_existing",
    "B_full_box",
    "B_full_sphere",
    "D_covariance",
    "C_rational_box",
    "C_rational_sphere",
    "C_sqrt2_box",
    "C_sqrt2_sphere",
)


def feature_schema() -> FeatureSchema:
    # All features are signed dimensionless deviations, not measured events,
    # actual authority states, or telemetry from real computers.
    return FeatureSchema(
        "synthetic-cybersecurity/v1",
        "synthetic-zero-centered/v1",
        tuple(
            FeatureSpec(name, -10_000, 10_000)
            for name in (
                "privilege_change_deviation",
                "file_access_deviation",
                "network_activity_deviation",
                "resource_use_deviation",
            )
        ),
    )


class _FixedDraws:
    """Versioned deterministic synthetic draws; not security randomness."""

    def __init__(self, seed: int):
        self.seed, self.counter = seed, 0

    def between(self, lower: int, upper: int) -> int:
        payload = f"{PROTOCOL}:{self.seed}:{self.counter}".encode("ascii")
        self.counter += 1
        word = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        return lower + word % (upper - lower + 1)


def _nominal(draws: _FixedDraws) -> Tuple[int, ...]:
    # Two latent workload groups plus independent per-feature variability.
    # The generator has no access to projection, window, or fitted decisions.
    group = [sum(draws.between(-900, 900) for _ in range(4)) for _ in range(2)]
    noise = [sum(draws.between(-350, 350) for _ in range(2)) for _ in range(4)]
    return tuple(group[i // 2] + noise[i] for i in range(4))


def _cohort_ticks(draws: _FixedDraws, cohort: str) -> Tuple[int, ...]:
    # Fixed labeled distribution contrasts; no feedback, optimization or
    # targeting of any acceptance boundary. Labels are synthetic references.
    x = list(_nominal(draws))
    sign = 1 if draws.between(0, 1) else -1
    if cohort == "individual_resource_deviation":
        x[3] += sign * draws.between(3000, 4200)
    elif cohort == "coordinated_mixed_deviation":
        for index in range(4):
            x[index] += sign * (1 if index % 2 == 0 else -1) * draws.between(800, 1400)
    elif cohort == "coordinated_common_mode":
        for index in range(4):
            x[index] += sign * draws.between(1200, 2200)
    elif cohort in COHORTS[3:]:
        index = COHORTS.index(cohort) - 3
        x[index] += draws.between(3000, 4200)
    else:
        raise ValueError("unknown fixed cohort")
    return tuple(x)


def _nominal_split(
    s: FeatureSchema, root_seed: int, role: SplitRole, count: int
) -> CalibrationDataset:
    seed = (
        root_seed * 100
        + {SplitRole.CALIBRATION: 1, SplitRole.VALIDATION: 2, SplitRole.HELD_OUT: 3}[
            role
        ]
    )
    draws = _FixedDraws(seed)
    dataset_id = f"{role.value.lower()}-{seed}"
    return CalibrationDataset(
        dataset_id,
        WORKLOAD_ID,
        s.schema_id,
        role,
        seed,
        tuple(
            CalibrationSample(f"{dataset_id}-{i}", _nominal(draws), SampleLabel.NOMINAL)
            for i in range(count)
        ),
    )


@dataclass(frozen=True)
class _Case:
    case_id: str
    cohort: str
    positive: bool
    request: CybersecurityAuthorizationRequest
    observation: SecurityObservation
    context: ObservationContext
    containment: bool = False


def _case(
    s: FeatureSchema, case_id: str, cohort: str, positive: bool, ticks: Tuple[int, ...]
) -> _Case:
    s.validate_vector(ticks)
    request_id = "req-" + case_id
    obs = SecurityObservation(
        s.schema_id,
        request_id,
        case_id,
        EVAL_MS,
        tuple(
            FeatureReading(name, value, EvidenceOrigin.SYNTHETIC)
            for name, value in zip(s.names, ticks)
        ),
    )
    ctx = ObservationContext(request_id, case_id, EVAL_MS, ())
    request = CybersecurityAuthorizationRequest(
        request_id,
        ActionTier.DISPLAY_INFORMATIONAL_LINK,
        "https://example.org/reference",
        EVAL_TIME,
    )
    return _Case(case_id, cohort, positive, request, obs, ctx)


def _workloads(s: FeatureSchema, seed: int, held: CalibrationDataset):
    behavior = [
        _case(s, item.sample_id, "nominal", False, item.ticks) for item in held.samples
    ]
    for index, cohort in enumerate(COHORTS):
        draws = _FixedDraws(seed * 100 + 10 + index)
        behavior.extend(
            _case(s, f"{seed}-{cohort}-{i}", cohort, True, _cohort_ticks(draws, cohort))
            for i in range(COHORT_N)
        )
    shift_draws = _FixedDraws(seed * 100 + 30)
    shifted = [
        _case(
            s,
            f"{seed}-shift-{i}",
            "shifted_nominal",
            False,
            tuple(value + 1400 for value in _nominal(shift_draws)),
        )
        for i in range(SHIFT_N)
    ]

    def zero(name, positive=True):
        return _case(s, f"{seed}-{name}", name, positive, (0,) * len(s.features))

    # Existing-policy scope: clean display, missing publisher provenance,
    # advisory review. AILEE receives real authorization request objects; no
    # URLs are opened and no artificial ALLOW/DENY decisions are substituted.
    clean = zero("native_clean", False)
    no_provenance = zero("native_missing_provenance")
    no_provenance = replace(
        no_provenance,
        request=replace(
            no_provenance.request,
            action_tier=ActionTier.DOWNLOAD_FILE,
            software_id="synthetic-example",
        ),
    )
    review = zero("native_review")
    review = replace(
        review,
        request=replace(
            review.request,
            untrusted_content=UntrustedContentContext(
                "synthetic-fixture", "official source"
            ),
        ),
    )
    native = [clean, no_provenance, review]

    # Independent integrity/containment conformance cases. Do not include
    # these trivial invalid-input cases in geometric detection metrics.
    malformed = zero("malformed_feature")
    malformed = replace(
        malformed,
        observation=replace(
            malformed.observation,
            readings=(replace(malformed.observation.readings[0], ticks=float("nan")),)
            + malformed.observation.readings[1:],
        ),
    )
    incomplete = zero("incomplete_feature")
    incomplete = replace(
        incomplete,
        observation=replace(
            incomplete.observation, readings=incomplete.observation.readings[:-1]
        ),
    )
    wrong_order = zero("feature_order_mismatch")
    wrong_order = replace(
        wrong_order,
        observation=replace(
            wrong_order.observation, readings=wrong_order.observation.readings[::-1]
        ),
    )
    stale = zero("stale_observation")
    stale = replace(
        stale,
        observation=replace(stale.observation, observed_at_ms=EVAL_MS - MAX_AGE_MS - 1),
    )
    replay = zero("known_duplicate_observation")
    replay = replace(
        replay, context=replace(replay.context, prior_observation_ids=(replay.case_id,))
    )
    unverified = zero("reported_observation")
    unverified = replace(
        unverified,
        observation=replace(
            unverified.observation,
            readings=(
                replace(
                    unverified.observation.readings[0], origin=EvidenceOrigin.REPORTED
                ),
            )
            + unverified.observation.readings[1:],
        ),
    )
    contained = replace(zero("independent_containment"), containment=True)
    # Independently capture the authoritative fixture pairing outside any timing.
    producer = CybersecurityGovernor()

    def bind(cases):
        pinned = []
        for case in cases:
            decision = producer.authorize(case.request)
            binding = comparison_binding_id(decision, case.observation)
            pinned.append(
                replace(
                    case, context=replace(case.context, expected_binding_id=binding)
                )
            )
        return pinned

    return tuple(
        bind(group)
        for group in (
            behavior,
            shifted,
            native,
            [malformed, incomplete, wrong_order, stale, replay, unverified, contained],
        )
    )


def _plan(projection: ProjectionConfig, geometry: WindowKind) -> CalibrationPlan:
    return CalibrationPlan(
        geometry,
        (Quadratic(0),) * projection.projected_dimension,
        TARGET_BPS,
        FIT_TOLERANCE_BPS,
        VALIDATION_TOLERANCE_BPS,
    )


def _rate(report: RateEvidence) -> dict:
    return {
        "accepted": report.accepted,
        "total": report.total,
        "acceptance": round(report.acceptance_rate, 10),
        "acceptance_wilson95": [round(value, 10) for value in report.wilson_interval()],
    }


def _split_summary(report) -> dict:
    return {
        "dataset_id": report.dataset_id,
        "seed": report.seed,
        "role": report.role.value,
        "fingerprint": report.fingerprint,
        **_rate(report.rate),
    }


def _display_value(value: Quadratic) -> float:
    # Reports only; all membership and calibration use exact integers.
    return value.a + value.b * math.sqrt(2)


def _geometry_summary(projection, artifact, held) -> dict:
    window = artifact.candidate_window
    if type(window) is HypersphereWindow:
        boundary = (
            math.sqrt(_display_value(window.radius_squared) / window.normalizer_squared)
            / TICKS_PER_UNIT
        )
    else:
        boundary = (
            _display_value(window.upper[0] - window.lower[0])
            / 2
            / math.sqrt(window.normalizer_squared)
            / TICKS_PER_UNIT
        )
    return {
        "status": artifact.status.value,
        "reason": artifact.reason.value,
        "artifact_id": artifact.artifact_id,
        "projection_id": projection.projection_id,
        "kind": projection.kind.value,
        "ambient_dimension": projection.ambient_dimension,
        "projected_dimension": projection.projected_dimension,
        "continuous_nullity": projection.discarded_dimensions,
        "internal_lattice_injective": projection.internal_lattice_injective,
        "normalizer_squared": projection.normalizer_squared,
        "window": asdict(window),
        "geometry": window.kind.value,
        "normalized_radius_or_half_width": round(boundary, 10),
        "target_acceptance_bps": TARGET_BPS,
        "fit_tolerance_bps": FIT_TOLERANCE_BPS,
        "validation_tolerance_bps": VALIDATION_TOLERANCE_BPS,
        "selection_passes": artifact.selection_passes,
        "ties_at_bound": artifact.ties_at_bound,
        "calibration": _split_summary(artifact.calibration),
        "validation": _split_summary(artifact.validation),
        "held_out_nominal": _split_summary(held) if held is not None else None,
    }


def _inverse_fraction(matrix):
    # Small fixed-dimension exact Gauss-Jordan reference, benchmark only.
    n = len(matrix)
    work = [
        [Fraction(value) for value in row] + [Fraction(i == j) for j in range(n)]
        for i, row in enumerate(matrix)
    ]
    for i in range(n):
        pivot = next(j for j in range(i, n) if work[j][i] != 0)
        work[i], work[pivot] = work[pivot], work[i]
        scale = work[i][i]
        work[i] = [value / scale for value in work[i]]
        for j in range(n):
            if j != i:
                multiple = work[j][i]
                work[j] = [a - multiple * b for a, b in zip(work[j], work[i])]
    return tuple(tuple(row[n:]) for row in work)


@dataclass(frozen=True)
class _CovarianceModel:
    count: int
    sums: Tuple[int, ...]
    precision_numerators: Tuple[Tuple[int, ...], ...]
    precision_denominator: int
    bound: int
    model_id: str

    def score(self, ticks: Tuple[int, ...]) -> int:
        delta = tuple(self.count * x - total for x, total in zip(ticks, self.sums))
        return sum(
            delta[i] * self.precision_numerators[i][j] * delta[j]
            for i in range(len(delta))
            for j in range(len(delta))
        )


def _fit_covariance(projection, fit, validation):
    """Full-state covariance-aware baseline, with identical fit-only quantile."""
    plan = _plan(projection, WindowKind.HYPERSPHERE)
    fit = _validate_split(projection, plan, fit, SplitRole.CALIBRATION)
    validation = _validate_split(projection, plan, validation, SplitRole.VALIDATION)
    _disjoint(fit, validation)
    if fit.workload_id != validation.workload_id:
        raise ValueError("covariance split workload mismatch")
    ticks = tuple(item.ticks for item in fit.samples)
    n, d = len(ticks), projection.ambient_dimension
    sums = tuple(sum(row[i] for row in ticks) for i in range(d))
    scatter = tuple(
        tuple(
            n * sum(row[i] * row[j] for row in ticks)
            - sums[i] * sums[j]
            + (n * n * RIDGE_TICKS_SQUARED if i == j else 0)
            for j in range(d)
        )
        for i in range(d)
    )
    inverse = _inverse_fraction(scatter)
    denominator = math.lcm(*(value.denominator for row in inverse for value in row))
    precision = tuple(
        tuple(int(value * denominator) for value in row) for row in inverse
    )
    draft = _CovarianceModel(n, sums, precision, denominator, 0, "")
    scores = sorted(draft.score(row) for row in ticks)
    bound = scores[_target_rank(n, TARGET_BPS) - 1]
    fit_report = _split_report(fit, sum(value <= bound for value in scores))
    val_report = _split_report(
        validation, sum(draft.score(item.ticks) <= bound for item in validation.samples)
    )
    fit_ok = fit_report.rate.within_target(TARGET_BPS, FIT_TOLERANCE_BPS)
    val_ok = val_report.rate.within_target(TARGET_BPS, VALIDATION_TOLERANCE_BPS)
    passed = fit_ok and val_ok and bound > 0
    model_id = _fingerprint(
        "covariance-comparator/v1",
        {
            "protocol": PROTOCOL,
            "schema": projection.schema.schema_id,
            "count": n,
            "sums": sums,
            "precision": precision,
            "denominator": denominator,
            "bound": bound,
            "fit": fit_report.fingerprint,
            "validation": val_report.fingerprint,
            "ridge_ticks_squared": RIDGE_TICKS_SQUARED,
            "status": passed,
        },
    )
    model = replace(draft, bound=bound, model_id=model_id)
    report = {
        "status": "PASSED" if passed else "FAILED",
        "model_id": model_id,
        "reason": (
            "CALIBRATED"
            if passed
            else (
                "FIT_TARGET_MISSED"
                if not fit_ok
                else "VALIDATION_TARGET_MISSED" if not val_ok else "INVALID_BOUND"
            )
        ),
        "ambient_dimension": d,
        "projected_dimension": d,
        "continuous_nullity": 0,
        "internal_lattice_injective": True,
        "ridge_ticks_squared": RIDGE_TICKS_SQUARED,
        "precision_numerators": precision,
        "precision_denominator": denominator,
        "center_sums": sums,
        "center_count": n,
        "score_bound": bound,
        "target_acceptance_bps": TARGET_BPS,
        "selection_passes": 1,
        "ties_at_bound": sum(value == bound for value in scores),
        "calibration": _split_summary(fit_report),
        "validation": _split_summary(val_report),
        "held_out_nominal": None,
    }
    return (model if passed else None), report


def _models(s, fit, validation, held):
    identity, rational, irrational = (
        ProjectionConfig.identity(s),
        ProjectionConfig.paired_rational(s),
        ProjectionConfig.cut_and_project_sqrt2(s),
    )
    specs = (
        ("B_full_box", identity, WindowKind.HYPERRECTANGLE),
        ("B_full_sphere", identity, WindowKind.HYPERSPHERE),
        ("C_rational_box", rational, WindowKind.HYPERRECTANGLE),
        ("C_rational_sphere", rational, WindowKind.HYPERSPHERE),
        ("C_sqrt2_box", irrational, WindowKind.HYPERRECTANGLE),
        ("C_sqrt2_sphere", irrational, WindowKind.HYPERSPHERE),
    )
    models, calibration = {"A_existing": None}, {}
    artifacts = {}
    for name, p, geometry in specs:
        artifact = calibrate_window(p, _plan(p, geometry), fit, validation)
        artifacts[name] = artifact
        passed = artifact.status is CalibrationStatus.PASSED
        report = assess_held_out(p, artifact, held) if passed else None
        calibration[name] = _geometry_summary(p, artifact, report)
        if passed:
            models[name] = GeometricGovernor(
                GeometricConfig.from_calibration(p, artifact, max_age_ms=MAX_AGE_MS)
            )
    covariance, report = _fit_covariance(identity, fit, validation)
    calibration["D_covariance"] = report
    if covariance is not None:
        checked_held = _validate_split(
            identity, _plan(identity, WindowKind.HYPERSPHERE), held, SplitRole.HELD_OUT
        )
        _disjoint(fit, checked_held)
        _disjoint(validation, checked_held)
        if checked_held.workload_id != fit.workload_id:
            raise ValueError("covariance held-out workload mismatch")
        report["held_out_nominal"] = _split_summary(
            _split_report(
                checked_held,
                sum(
                    covariance.score(item.ticks) <= covariance.bound
                    for item in checked_held.samples
                ),
            )
        )
        models["D_covariance"] = covariance
    return models, calibration, artifacts, (identity, rational, irrational)


@dataclass(frozen=True)
class _Prediction:
    flagged: bool
    digest: str
    existing_outcome: str
    disposition: str
    reason: str


def _evaluate(
    s: FeatureSchema, name: str, model, baseline: CybersecurityGovernor, case: _Case
) -> _Prediction:
    decision = baseline.authorize(case.request)
    if name == "A_existing":
        snapshot = _existing_snapshot(decision)
        if snapshot is None:
            raise AssertionError("unexpected invalid baseline decision")
        return _Prediction(
            decision.outcome is not DecisionOutcome.ALLOW,
            _fingerprint("benchmark-baseline/v1", asdict(snapshot)),
            decision.outcome.value,
            decision.outcome.value,
            decision.reason.value,
        )
    if type(model) is GeometricGovernor:
        comparison = model.compare(
            decision,
            case.observation,
            case.context,
            containment_active=case.containment,
        )
        return _Prediction(
            not comparison.counterfactual_pass,
            comparison.comparison_id,
            decision.outcome.value,
            comparison.geometric.disposition.value,
            comparison.reason.value,
        )

    # The covariance control sees the identical evidence and same common
    # integrity/authority/containment conditions. Its score uses every feature.
    if type(model) is not _CovarianceModel:
        raise AssertionError("missing comparator")
    check = check_observation(s, case.observation, case.context, MAX_AGE_MS)
    snapshot = _existing_snapshot(decision)
    score = None
    if check.reason is not None:
        disposition, reason = "INVALID_EVIDENCE", check.reason.value
    else:
        score = model.score(
            tuple(reading.ticks for reading in check.observation.readings)
        )
        if score > model.bound:
            disposition, reason = "REJECTED", "OUTSIDE_COVARIANCE_BOUND"
        elif not check.verified_or_synthetic:
            disposition, reason = "REVIEW", "OBSERVATION_NOT_VERIFIED"
        else:
            disposition, reason = "ACCEPTED", "WITHIN_COVARIANCE_BOUND"
    evidence_digest = _observation_id(check.observation) if check.observation else None
    allowed = (
        _matches_context(snapshot, check.context, evidence_digest)
        and snapshot.outcome is DecisionOutcome.ALLOW
        and snapshot.reported_authorized
    )
    passed = _counterfactual_pass(
        bool(allowed), disposition == "ACCEPTED", case.containment
    )
    digest = _fingerprint(
        "benchmark-covariance/audit-v1",
        {
            "model_id": model.model_id,
            "existing": asdict(snapshot) if snapshot else None,
            "evidence_digest": evidence_digest,
            "context_digest": (
                _fingerprint("geometric-context/v1", asdict(check.context))
                if check.context
                else None
            ),
            "score": score,
            "bound": model.bound,
            "disposition": disposition,
            "reason": reason,
            "containment": case.containment,
            "counterfactual_pass": passed,
        },
    )
    return _Prediction(not passed, digest, decision.outcome.value, disposition, reason)


def _wilson_bounds(numerator: int, denominator: int, z: float):
    p = numerator / denominator
    divisor = 1 + z * z / denominator
    mid = (p + z * z / (2 * denominator)) / divisor
    half = (
        z
        * math.sqrt(p * (1 - p) / denominator + z * z / (4 * denominator**2))
        / divisor
    )
    return max(0.0, mid - half), min(1.0, mid + half)


def _ratio(numerator: int, denominator: int) -> dict:
    if denominator == 0:
        return {
            "numerator": numerator,
            "denominator": denominator,
            "rate": None,
            "wilson95": None,
        }
    lower, upper = _wilson_bounds(numerator, denominator, 1.959963984540054)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": round(numerator / denominator, 10),
        "wilson95": [round(lower, 10), round(upper, 10)],
    }


def _metrics(labels, flags) -> dict:
    if len(labels) != len(flags) or not all(type(v) is bool for v in (*labels, *flags)):
        raise ValueError(
            "metric inputs must be equal-length Boolean reference/prediction sequences"
        )
    tp = sum(label and flag for label, flag in zip(labels, flags))
    fp = sum(not label and flag for label, flag in zip(labels, flags))
    tn = sum(not label and not flag for label, flag in zip(labels, flags))
    fn = sum(label and not flag for label, flag in zip(labels, flags))
    f1_denominator = 2 * tp + fp + fn
    return {
        "samples": len(labels),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": _ratio(tp, tp + fn),
        "recall": _ratio(tp, tp + fn),
        "fpr": _ratio(fp, fp + tn),
        "tnr": _ratio(tn, fp + tn),
        "fnr": _ratio(fn, fn + tp),
        "precision": _ratio(tp, tp + fp),
        "f1": round(2 * tp / f1_denominator, 10) if f1_denominator else None,
    }


def _paired_delta(differences) -> dict:
    """Paired normal-approximation interval; descriptive synthetic statistic."""
    n = len(differences)
    if not n:
        return {
            "samples": 0,
            "delta": None,
            "approx95": None,
            "geometric_only": 0,
            "baseline_only": 0,
        }
    mean = sum(differences) / n
    half = (
        1.959963984540054 * statistics.stdev(differences) / math.sqrt(n)
        if n > 1
        else None
    )
    return {
        "samples": n,
        "delta": round(mean, 10),
        "approx95": (
            [round(max(-1.0, mean - half), 10), round(min(1.0, mean + half), 10)]
            if half is not None
            else None
        ),
        "geometric_only": differences.count(1),
        "baseline_only": differences.count(-1),
    }


def _matched_comparison(labels, cohorts, geometric, conventional) -> dict:
    if not (
        len(labels) == len(cohorts) == len(geometric) == len(conventional)
        and all(
            type(value) is bool
            for seq in (labels, geometric, conventional)
            for value in seq
        )
    ):
        raise ValueError(
            "paired comparisons require aligned Boolean predictions and labels"
        )
    nominal_geo = sum(flag for flag, positive in zip(geometric, labels) if not positive)
    nominal_base = sum(
        flag for flag, positive in zip(conventional, labels) if not positive
    )
    nominal_n = labels.count(False)
    matched = (
        0 < nominal_n < len(labels)
        and abs(nominal_geo - nominal_base) * 10_000
        <= MATCHED_FPR_TOLERANCE_BPS * nominal_n
    )
    all_differences = [
        int(g) - int(b) for g, b, label in zip(geometric, conventional, labels) if label
    ]
    coordinated = [
        int(g) - int(b)
        for g, b, label, cohort in zip(geometric, conventional, labels, cohorts)
        if label
        and cohort in ("coordinated_mixed_deviation", "coordinated_common_mode")
    ]
    delta, coordinated_delta = _paired_delta(all_differences), _paired_delta(
        coordinated
    )
    return {
        "matched_fpr_within_predeclared_tolerance": matched,
        "fpr_tolerance_bps": MATCHED_FPR_TOLERANCE_BPS,
        "geometric_fpr": _ratio(nominal_geo, nominal_n),
        "baseline_fpr": _ratio(nominal_base, nominal_n),
        "raw_tpr_difference": delta,
        "matched_delta_s": delta if matched else None,
        "raw_coordinated_tpr_difference": coordinated_delta,
        "matched_coordinated_delta_s": (
            coordinated_delta if matched and coordinated else None
        ),
    }


def _cohort_metrics(cases, flags) -> dict:
    result = {}
    for cohort in ("nominal", *COHORTS):
        indices = [i for i, case in enumerate(cases) if case.cohort == cohort]
        result[cohort] = _metrics(
            [cases[i].positive for i in indices], [flags[i] for i in indices]
        )
    return result


def _nearest_rank(sorted_values, fraction: float) -> int:
    return sorted_values[max(0, math.ceil(len(sorted_values) * fraction) - 1)]


def _run_model(s, name, model, behavior, shifted, native, integrity, *, timing):
    cases = behavior + shifted + native + integrity
    baseline = CybersecurityGovernor()
    predictions, latencies = [], []
    if timing:
        wall_start, cpu_start = time.perf_counter_ns(), time.process_time_ns()
    for case in cases:
        if timing:
            start = time.perf_counter_ns()
        result = _evaluate(s, name, model, baseline, case)
        if timing:
            latencies.append(time.perf_counter_ns() - start)
        predictions.append(result)
    if timing:
        wall_ns, cpu_ns = (
            time.perf_counter_ns() - wall_start,
            time.process_time_ns() - cpu_start,
        )
    # Full decision/audit digest replay from a fresh existing governor.
    replay = CybersecurityGovernor()
    mismatches = sum(
        first != _evaluate(s, name, model, replay, case)
        for first, case in zip(predictions, cases)
    )
    behavior_predictions = predictions[: len(behavior)]
    behavior_flags = [p.flagged for p in behavior_predictions]
    shifted_predictions = predictions[len(behavior) : len(behavior) + len(shifted)]
    native_start = len(behavior) + len(shifted)
    native_predictions = predictions[native_start : native_start + len(native)]
    integrity_predictions = predictions[native_start + len(native) :]

    def outcomes(section_cases, section_predictions):
        return [
            {
                "case_id": case.case_id,
                "cohort": case.cohort,
                "reference_nonpass": case.positive,
                "flagged": pred.flagged,
                "existing_outcome": pred.existing_outcome,
                "disposition": pred.disposition,
                "reason": pred.reason,
            }
            for case, pred in zip(section_cases, section_predictions)
        ]

    # Sustained repeat of one fixed synthetic observation, with bounded existing
    # history; report transient Python allocations separately from latency.
    stress = CybersecurityGovernor()
    reference = predictions[0]
    if timing:
        tracemalloc.start()
    try:
        stress_mismatches = sum(
            _evaluate(s, name, model, stress, behavior[0]) != reference
            for _ in range(STRESS_REPEATS)
        )
        if timing:
            _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if timing:
            tracemalloc.stop()
    result = {
        "status": "EVALUATED",
        "behavior": _metrics([case.positive for case in behavior], behavior_flags),
        "cohorts": _cohort_metrics(behavior, behavior_flags),
        "shifted_nominal_fpr": _ratio(
            sum(item.flagged for item in shifted_predictions), len(shifted_predictions)
        ),
        "native_policy_cases": outcomes(native, native_predictions),
        "integrity_and_containment_cases": outcomes(integrity, integrity_predictions),
        "native_policy_contract_matches": sum(
            case.positive == p.flagged for case, p in zip(native, native_predictions)
        ),
        "integrity_contract_matches": sum(
            case.positive == p.flagged
            for case, p in zip(integrity, integrity_predictions)
        ),
        "decision_replay_comparisons": len(cases),
        "decision_replay_mismatches": mismatches,
        "stress_repetitions": STRESS_REPEATS,
        "stress_mismatches": stress_mismatches,
        "decision_stream_digest": _fingerprint(
            "benchmark-decision-stream/v1", [p.digest for p in predictions]
        ),
        "behavior_flags_digest": _fingerprint(
            "benchmark-behavior-flags/v1",
            [(c.case_id, f) for c, f in zip(behavior, behavior_flags)],
        ),
    }
    performance = None
    if timing:
        latencies.sort()
        performance = {
            "evaluations": len(cases),
            "wall_ms": round(wall_ns / 1_000_000, 3),
            "cpu_ms": round(cpu_ns / 1_000_000, 3),
            "throughput_per_second": round(len(cases) * 1_000_000_000 / wall_ns, 3),
            "median_us": round(statistics.median(latencies) / 1000, 3),
            "p95_us": round(_nearest_rank(latencies, 0.95) / 1000, 3),
            "p99_us": round(_nearest_rank(latencies, 0.99) / 1000, 3),
            "stress_peak_traced_bytes": peak_bytes,
            "stress_repetitions": STRESS_REPEATS,
        }
    return result, behavior_flags, performance


def _mathematical_checks(projections, held, flags) -> dict:
    identity, rational, irrational = projections
    coef_errors = (
        abs(5289 / 9161 - 1 / math.sqrt(3)),
        abs(7480 / 9161 - math.sqrt(2 / 3)),
    )
    errors = []
    for sample in held.samples:
        left, right = rational.project(sample.ticks), irrational.project(sample.ticks)
        for a, b in zip(left.perpendicular, right.perpendicular):
            errors.append(
                abs(
                    _display_value(a) / math.sqrt(left.normalizer_squared)
                    - _display_value(b) / math.sqrt(right.normalizer_squared)
                )
                / TICKS_PER_UNIT
            )
    disagreements = {}
    for geometry in ("box", "sphere"):
        left, right = flags.get(f"C_rational_{geometry}"), flags.get(
            f"C_sqrt2_{geometry}"
        )
        disagreements[geometry] = (
            _ratio(sum(a != b for a, b in zip(left, right)), len(left))
            if left is not None and right is not None
            else None
        )
    uncalibrated = {}
    for name, projection in (
        ("full", identity),
        ("rational", rational),
        ("sqrt2", irrational),
    ):
        window = HypersphereWindow(
            (Quadratic(0),) * projection.projected_dimension,
            Quadratic(FIXED_WINDOW_TICKS**2 * projection.normalizer_squared),
            projection.normalizer_squared,
        )
        accepted = sum(
            window.evaluate(
                projection.project(sample.ticks).perpendicular,
                normalizer_squared=projection.normalizer_squared,
            ).member
            for sample in held.samples
        )
        uncalibrated[name] = _ratio(accepted, len(held.samples))
    return {
        "rational_approximation_max_coefficient_error": round(max(coef_errors), 14),
        "per_pair_normalized_coordinate_error_upper_bound": round(sum(coef_errors), 14),
        "observed_max_normalized_coordinate_difference_nominal": round(max(errors), 14),
        "rational_sqrt2_prediction_disagreement": disagreements,
        "uncalibrated_fixed_sphere_nominal_acceptance": uncalibrated,
        "uncalibrated_fixed_radius_units": FIXED_WINDOW_TICKS / TICKS_PER_UNIT,
        "finite_samples_establish_aperiodicity": False,
        "information_loss": {
            "ambient": 4,
            "internal": 2,
            "continuous_nullity": 2,
            "rational_internal_lattice_injective": False,
            "sqrt2_internal_lattice_injective": True,
            "membership_is_full_state_proof": False,
        },
    }


def _calibration_checks(projection, fit, validation, original):
    plan = _plan(projection, WindowKind.HYPERSPHERE)
    # Explicitly mislabeled/contaminated split is rejected, never silently used.
    non_nominal = replace(
        fit,
        samples=(replace(fit.samples[0], label=SampleLabel.NON_NOMINAL),)
        + fit.samples[1:],
    )
    rejected = None
    try:
        calibrate_window(projection, plan, non_nominal, validation)
    except CalibrationError as exc:
        rejected = exc.reason.value
    # A fixed workload shift in validation is a non-adaptive stability check.
    shifted_validation = replace(
        validation,
        dataset_id=validation.dataset_id + "-drift",
        seed=validation.seed + 70,
        samples=tuple(
            replace(
                sample,
                sample_id=sample.sample_id + "-drift",
                ticks=tuple(v + 3500 for v in sample.ticks),
            )
            for sample in validation.samples
        ),
    )
    drift = calibrate_window(projection, plan, fit, shifted_validation)
    return {
        "explicit_non_nominal_sample_rejection": rejected,
        "validation_drift_status": drift.status.value,
        "validation_drift_reason": drift.reason.value,
        "unchanged_candidate_under_validation_drift": drift.candidate_window
        == original.candidate_window,
        "validation_drift_acceptance": _rate(drift.validation.rate),
        "automatic_policy_update": False,
    }


def _boundary_checks() -> dict:
    # Abstract mathematical coordinates, not an input search against a policy.
    box = HyperrectangleWindow((Quadratic(-2),), (Quadratic(2),), 1)
    ball = HypersphereWindow((Quadratic(0),), Quadratic(2), 3)
    return {
        "rectangular": [
            asdict(box.evaluate((point,), normalizer_squared=1))
            for point in (Quadratic(1), Quadratic(2), Quadratic(3))
        ],
        "spherical": [
            asdict(ball.evaluate((point,), normalizer_squared=3))
            for point in (Quadratic(1), Quadratic(0, 1), Quadratic(2))
        ],
    }


def _comparisons(labels, cohorts, flags) -> dict:
    return {
        geo: {
            base: _matched_comparison(labels, cohorts, flags[geo], flags[base])
            for base in ("B_full_box", "B_full_sphere", "D_covariance")
            if base in flags
        }
        for geo in MODEL_NAMES
        if geo.startswith("C_") and geo in flags
    }


def run(*, timing: bool = True, progress: bool = False) -> dict:
    if int(EVAL_TIME.timestamp()) * 1000 != EVAL_MS:
        raise AssertionError("fixed evaluation clock mismatch")
    schema = feature_schema()
    seed_results, measurements = [], []
    all_labels, all_cohorts = [], []
    pooled_flags = {name: [] for name in MODEL_NAMES}
    coverage = {name: 0 for name in MODEL_NAMES}
    for seed in SEEDS:
        if progress:
            print(
                f"Phase I seed {seed}: fitting fixed models",
                file=sys.stderr,
                flush=True,
            )
        fit = _nominal_split(schema, seed, SplitRole.CALIBRATION, FIT_N)
        validation = _nominal_split(schema, seed, SplitRole.VALIDATION, VALIDATION_N)
        held = _nominal_split(schema, seed, SplitRole.HELD_OUT, NOMINAL_N)
        models, calibration, artifacts, projections = _models(
            schema, fit, validation, held
        )
        behavior, shifted, native, integrity = _workloads(schema, seed, held)
        labels, cohorts = [case.positive for case in behavior], [
            case.cohort for case in behavior
        ]
        all_labels.extend(labels)
        all_cohorts.extend(cohorts)
        seed_flags, observations, performance = {}, {}, {}
        for name in MODEL_NAMES:
            if name not in models:
                observations[name] = {"status": "CALIBRATION_FAILED"}
                continue
            if progress:
                print(
                    f"  {name}: {len(behavior)} behavior + {len(shifted)} shift + {len(native) + len(integrity)} contract cases",
                    file=sys.stderr,
                    flush=True,
                )
            result, flags, perf = _run_model(
                schema,
                name,
                models[name],
                behavior,
                shifted,
                native,
                integrity,
                timing=timing,
            )
            seed_flags[name], observations[name] = flags, result
            pooled_flags[name].extend(flags)
            coverage[name] += 1
            if perf is not None:
                performance[name] = perf
            if name != "A_existing":
                accepted = len(held.samples) - result["behavior"]["fp"]
                if accepted != calibration[name]["held_out_nominal"]["accepted"]:
                    raise AssertionError(
                        "nominal held-out calibration and comparison diverged"
                    )
        if timing:
            for name, perf in performance.items():
                a = performance["A_existing"]
                perf["median_latency_over_baseline_a"] = round(
                    perf["median_us"] / a["median_us"], 4
                )
                perf["peak_traced_bytes_over_baseline_a"] = (
                    perf["stress_peak_traced_bytes"] - a["stress_peak_traced_bytes"]
                )
            measurements.append({"seed": seed, "models": performance})
        checks = {
            name: _calibration_checks(p, fit, validation, artifacts[name])
            for name, p in zip(
                ("B_full_sphere", "C_rational_sphere", "C_sqrt2_sphere"), projections
            )
        }
        seed_results.append(
            {
                "seed": seed,
                "calibration": calibration,
                "observations": observations,
                "comparisons": _comparisons(labels, cohorts, seed_flags),
                "mathematical_checks": _mathematical_checks(
                    projections, held, seed_flags
                ),
                "calibration_checks": checks,
            }
        )

    complete = {
        name: flags
        for name, flags in pooled_flags.items()
        if coverage[name] == len(SEEDS)
    }
    pooled = {}
    for name, flags in complete.items():
        per_seed = [entry["observations"][name]["behavior"] for entry in seed_results]
        fprs, tprs = [m["fpr"]["rate"] for m in per_seed], [
            m["tpr"]["rate"] for m in per_seed
        ]
        bounds = [
            entry["calibration"][name]["normalized_radius_or_half_width"]
            for entry in seed_results
            if name in entry["calibration"]
            and "normalized_radius_or_half_width" in entry["calibration"][name]
        ]
        pooled[name] = {
            "behavior": _metrics(all_labels, flags),
            "cohorts": {
                cohort: _metrics(
                    [label for label, c in zip(all_labels, all_cohorts) if c == cohort],
                    [flag for flag, c in zip(flags, all_cohorts) if c == cohort],
                )
                for cohort in ("nominal", *COHORTS)
            },
            "fpr_seed_range": [min(fprs), max(fprs)],
            "tpr_seed_range": [min(tprs), max(tprs)],
            "fpr_seed_stddev": round(statistics.stdev(fprs), 10),
            "tpr_seed_stddev": round(statistics.stdev(tprs), 10),
            "normalized_boundary_seed_range": (
                [min(bounds), max(bounds)] if bounds else None
            ),
            "decision_replay_mismatches": sum(
                entry["observations"][name]["decision_replay_mismatches"]
                for entry in seed_results
            ),
        }
    failures = []
    for entry in seed_results:
        for name, observation in entry["observations"].items():
            if observation["status"] != "EVALUATED":
                failures.append(f"{entry['seed']}:{name}:CALIBRATION_FAILED")
            elif (
                observation["decision_replay_mismatches"]
                or observation["stress_mismatches"]
                or observation["native_policy_contract_matches"] != 3
                or (
                    name != "A_existing"
                    and observation["integrity_contract_matches"] != 7
                )
            ):
                failures.append(f"{entry['seed']}:{name}:CONTRACT_MISMATCH")
        for name, check in entry["calibration_checks"].items():
            # Drift detection can succeed or fail scientifically. Neither
            # outcome may change the fit-only candidate window.
            if (
                check["explicit_non_nominal_sample_rejection"] != "NON_NOMINAL_SAMPLE"
                or not check["unchanged_candidate_under_validation_drift"]
            ):
                failures.append(f"{entry['seed']}:{name}:CALIBRATION_CONTRACT_MISMATCH")
    functional = {
        "protocol": PROTOCOL,
        "research_policy_id": RESEARCH_POLICY_ID,
        "baseline_main": BASELINE_MAIN,
        "status": "COMPLETE" if not failures else "INCOMPLETE",
        "failures": failures,
        "feature_schema": asdict(schema),
        "seeds": SEEDS,
        "counts_per_seed": {
            "fit": FIT_N,
            "validation": VALIDATION_N,
            "held_out_nominal": NOMINAL_N,
            "per_anomaly_cohort": COHORT_N,
            "anomaly_cohorts": COHORTS,
            "shifted_nominal": SHIFT_N,
            "native_policy": 3,
            "integrity_containment": 7,
        },
        "acceptance_target_bps": TARGET_BPS,
        "fit_tolerance_bps": FIT_TOLERANCE_BPS,
        "validation_tolerance_bps": VALIDATION_TOLERANCE_BPS,
        "matched_fpr_tolerance_bps": MATCHED_FPR_TOLERANCE_BPS,
        "separate_native_policy_scope": True,
        "baseline_a_scope": "Existing authorization only; no synthetic behavioral telemetry interface; not a matched behavioral comparator.",
        "adaptive_adversarial_evasion_rate": {
            "status": "NOT_EVALUATED",
            "rate": None,
            "reason": "Fixed non-adaptive synthetic cohorts, no automated bypass search. Passive FNR is not adaptive evasion.",
        },
        "projection_null_space": {
            "status": "MATHEMATICAL_ANALYSIS_AND_INDEPENDENT_COHORTS",
            "note": "Continuous rank loss, exact lattice injectivity and common-mode cohort results; no targeted evasion search.",
        },
        "boundary_contract": _boundary_checks(),
        "runs": seed_results,
        "coverage_seeds": coverage,
        "pooled": pooled,
        "pooled_comparisons": _comparisons(all_labels, all_cohorts, complete),
    }
    return {
        "functional": functional,
        "functional_digest": _fingerprint("benchmark-report/v1", functional),
        "measurements": (
            {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "note": "End-to-end local evaluation (including existing governor); tracemalloc stress peak, not RSS. Timing is non-deterministic.",
                "runs": measurements,
            }
            if timing
            else None
        ),
    }


def verify_original(fresh, archive, flag_reference):
    """Check the scientific endpoints and all ordered behavioral flags across revisions."""
    old = archive["functional"]
    if not (
        _fingerprint("benchmark-report/v1", old)
        == archive["functional_digest"]
        == flag_reference["source_functional_digest"]
        and fresh["status"] == old["status"] == "COMPLETE"
        and list(fresh["seeds"]) == old["seeds"] == list(SEEDS)
        and [r["seed"] for r in fresh["runs"]]
        == [r["seed"] for r in old["runs"]]
        == old["seeds"]
        and fresh["pooled"] == old["pooled"]
        and fresh["pooled_comparisons"] == old["pooled_comparisons"]
    ):
        raise ValueError("original archive or pooled scientific results differ")

    def calibration_parameters(run):
        parameters = {
            name: {k: v for k, v in report.items() if k != "artifact_id"}
            for name, report in run["calibration"].items()
        }
        return json.dumps(parameters, sort_keys=True)

    checked = 0
    for previous, replay in zip(old["runs"], fresh["runs"]):
        if any(
            previous[k] != replay[k]
            for k in ("comparisons", "mathematical_checks", "calibration_checks")
        ) or calibration_parameters(previous) != calibration_parameters(replay):
            raise ValueError("original calibration or comparison differs")
        for name in MODEL_NAMES:
            result = replay["observations"][name]
            reference = previous["observations"][name]
            if (
                result["behavior_flags_digest"]
                != flag_reference["flags_by_seed"][str(replay["seed"])][name]
                or result["behavior"] != reference["behavior"]
                or result["shifted_nominal_fpr"] != reference["shifted_nominal_fpr"]
            ):
                raise ValueError(
                    f"original classifications differ for {name} on seed {replay['seed']}"
                )
            checked += result["behavior"]["samples"]
    return checked


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Write a new result JSON file (will not overwrite)"
    )
    parser.add_argument(
        "--no-timing",
        action="store_true",
        help="Functional reproducibility run without timing/allocation measurements",
    )
    parser.add_argument(
        "--verify-original",
        action="store_true",
        help="Check the frozen Phase I results and ordered behavioral classifications",
    )
    args = parser.parse_args(argv)
    result = run(timing=not args.no_timing, progress=True)
    if args.verify_original:
        root = (
            Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "cybersecurity"
        )

        def fixture(name):
            return json.loads((root / name).read_text(encoding="utf-8"))

        checked = verify_original(
            result["functional"],
            fixture("geometric_phase1_results.json"),
            fixture("geometric_phase1_original_flags.json"),
        )
        print(
            f"Verified {checked} paired original Phase I behavior flags.",
            file=sys.stderr,
        )
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(encoded)
        print(
            f"Functional digest: {result['functional_digest']} ({result['functional']['status']})"
        )
    else:
        print(encoded, end="")
    return 0 if result["functional"]["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
