# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Offline Phase I contracts, mathematical reference checks and integration."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone
from decimal import Decimal, localcontext
from itertools import product
import json
import os
import random
import subprocess
import sys
from unittest.mock import patch

import pytest

from ailee.domains.cybersecurity import (
    ActionTier,
    CybersecurityActionWrapper,
    CybersecurityAuthorizationRequest,
    CybersecurityGovernor,
    CybersecurityReason,
    DecisionOutcome,
    UntrustedContentContext,
)
from ailee.domains.cybersecurity.geometric import (
    CalibrationDataset,
    CalibrationError,
    CalibrationPlan,
    CalibrationReason,
    CalibrationSample,
    CalibrationStatus,
    ComparisonReason,
    EvidenceOrigin,
    FeatureReading,
    FeatureSchema,
    FeatureSpec,
    GeometricConfig,
    GeometricDisposition,
    GeometricGovernor,
    GeometricReason,
    GeometricValidationError,
    HyperrectangleWindow,
    HypersphereWindow,
    MarginKind,
    ObservationContext,
    ProjectionConfig,
    ProjectionKind,
    Quadratic,
    SampleLabel,
    SecurityObservation,
    SplitRole,
    WindowKind,
    WindowReason,
    assess_held_out,
    calibrate_window,
    comparison_binding_id,
)
from ailee.domains.cybersecurity.geometric.calibration import MAX_CALIBRATION_SAMPLES
from ailee.domains.cybersecurity.geometric.invariants import MAX_REPLAY_IDS

NOW = datetime(2026, 5, 29, 12, 0, tzinfo=timezone.utc)
NOW_MS = int(NOW.timestamp()) * 1000


def schema(n=4):
    return FeatureSchema(
        "test-v1",
        "normalized-test/v1",
        tuple(FeatureSpec(f"axis-{i}", -10_000, 10_000) for i in range(n)),
    )


def observer(n=4, kind="identity"):
    s = schema(n)
    projection = {
        "identity": ProjectionConfig.identity,
        "rational": ProjectionConfig.paired_rational,
        "irrational": ProjectionConfig.cut_and_project_sqrt2,
    }[kind](s)
    window = HypersphereWindow(
        (Quadratic(0),) * projection.projected_dimension,
        Quadratic(100 * projection.normalizer_squared),
        projection.normalizer_squared,
    )
    return GeometricGovernor(GeometricConfig(projection, window, 1_000))


def observation(gov, ticks=None, origin=EvidenceOrigin.SYNTHETIC):
    s = gov.configuration.projection.schema
    values = (0,) * len(s.features) if ticks is None else ticks
    obs = SecurityObservation(
        s.schema_id,
        "req-01",
        "obs-01",
        NOW_MS,
        tuple(
            FeatureReading(name, value, origin) for name, value in zip(s.names, values)
        ),
    )
    return obs, ObservationContext("req-01", "obs-01", NOW_MS, ())


def existing_outcome(outcome):
    request = CybersecurityAuthorizationRequest(
        "req-01",
        ActionTier.DISPLAY_INFORMATIONAL_LINK,
        "https://example.org/reference",
        NOW,
    )
    if outcome is DecisionOutcome.DENY:
        request = replace(
            request, action_tier=ActionTier.RECOMMEND_SOFTWARE, software_id="example"
        )
    elif outcome is DecisionOutcome.REVIEW:
        request = replace(
            request,
            untrusted_content=UntrustedContentContext("fixture", "official source"),
        )
    decision = CybersecurityGovernor().authorize(request)
    assert decision.outcome is outcome
    return decision


def test_quadratic_arithmetic_against_independent_decimal_reference():
    # Bounded generated property checks on abstract mathematical integers,
    # not a search for operational inputs or classifier exceptions.
    rng = random.Random(6723)
    with localcontext() as ctx:
        ctx.prec = 80
        root = Decimal(2).sqrt()
        for _ in range(512):
            x, y = (
                Quadratic(
                    rng.randint(-100_000, 100_000), rng.randint(-100_000, 100_000)
                )
                for _ in range(2)
            )
            ref_x, ref_y = Decimal(x.a) + x.b * root, Decimal(y.a) + y.b * root
            assert (x < y) == (ref_x < ref_y)
            assert x.sign == ((ref_x > 0) - (ref_x < 0))
            for value, expected in (
                (x + y, ref_x + ref_y),
                (x - y, ref_x - ref_y),
                (x * y, ref_x * ref_y),
            ):
                assert abs(Decimal(value.a) + value.b * root - expected) < Decimal(
                    "1e-60"
                )
    assert Quadratic(0).sign == 0
    assert Quadratic(0, 1) * Quadratic(0, 1) == Quadratic(2)
    assert Quadratic(-1, 1).sign == 1 and Quadratic(1, -1).sign == -1


@pytest.mark.parametrize(
    "parts", [(True, 0), (0, False), (1.0, 0), (0, float("nan")), (2**121, 0)]
)
def test_quadratic_invalid_components(parts):
    with pytest.raises(GeometricValidationError):
        Quadratic(*parts)


@pytest.mark.parametrize(
    "projector",
    [
        ProjectionConfig.identity,
        ProjectionConfig.paired_rational,
        ProjectionConfig.cut_and_project_sqrt2,
    ],
)
def test_orthogonal_decomposition_norm_and_repeatability(projector):
    s = schema()
    p = projector(s)
    p = replace(p, offset_ticks=(13, -7, 2, 19))
    rng = random.Random(81)
    for _ in range(128):
        raw = tuple(rng.randint(-10_000, 10_000) for _ in s.features)
        coords = p.project(raw)
        norm = sum(
            (x * x for x in coords.parallel + coords.perpendicular), Quadratic(0)
        )
        expected = p.normalizer_squared * sum(
            (v + off) ** 2 for v, off in zip(raw, p.offset_ticks)
        )
        assert norm == Quadratic(expected)
        assert coords == p.project(raw)
        assert (
            coords.discarded_dimensions == p.ambient_dimension - p.projected_dimension
        )


def test_exact_cut_and_project_coordinate_formula_and_lattice_metadata():
    s = schema(2)
    p = ProjectionConfig.cut_and_project_sqrt2(s)
    result = p.project((7, 11))
    assert p.kind is ProjectionKind.SQRT2_CUT_AND_PROJECT
    assert result.parallel == (Quadratic(7, 11),)
    assert result.perpendicular == (Quadratic(11, -7),)
    assert result.normalizer_squared == 3
    # Neutral finite lattice patch: exact irrational coordinate equality is
    # not a rounded float comparison. This is not an empirical proof of aperiodicity.
    points = tuple(product(range(-3, 4), repeat=2))
    assert len({p.project(point).perpendicular for point in points}) == len(points)
    assert p.internal_lattice_injective and p.discarded_dimensions == 1
    rational = ProjectionConfig.paired_rational(s)
    assert rational.kind is ProjectionKind.RATIONAL_ORTHOGONAL
    assert (
        not rational.internal_lattice_injective and rational.discarded_dimensions == 1
    )
    assert ProjectionConfig.identity(s).internal_lattice_injective


def test_schema_and_configuration_identity_and_immutability():
    s = schema(2)
    assert s.schema_id == schema(2).schema_id
    reversed_schema = replace(s, features=s.features[::-1])
    assert reversed_schema.schema_id != s.schema_id
    p = ProjectionConfig.cut_and_project_sqrt2(s)
    assert p.projection_id == ProjectionConfig.cut_and_project_sqrt2(s).projection_id
    assert (
        p.projection_id
        != ProjectionConfig.cut_and_project_sqrt2(reversed_schema).projection_id
    )
    assert p.projection_id != replace(p, offset_ticks=(1, 0)).projection_id
    with pytest.raises(FrozenInstanceError):
        p.offset_ticks = (2, 3)
    with pytest.raises(GeometricValidationError):
        replace(s, features=(s.features[0], s.features[0]))
    with pytest.raises(GeometricValidationError):
        replace(s, features=list(s.features))
    with pytest.raises(GeometricValidationError):
        replace(s, features=())


@pytest.mark.parametrize(
    "parallel,perpendicular,denominator",
    [
        (((1, 0),), ((1, 0),), 1),  # rank deficient
        (((1, 0),), ((0, 2),), 1),  # wrong normalization
        (((1, 1),), ((1, 1),), 1),  # not orthogonal
        (((1,),), ((0, 1),), 1),  # ragged row
        (((1, 0),), (), 1),  # missing perpendicular space
        (((1, 0),), ((0, 1),), True),  # bool is not an integer coefficient/scale
        (((1, 0),), ((0, 2**300),), 1),
        ([[1, 0]], ((0, 1),), 1),
    ],
)
def test_rational_projection_rejects_invalid_matrices(
    parallel, perpendicular, denominator
):
    with pytest.raises(GeometricValidationError):
        ProjectionConfig.rational(schema(2), parallel, perpendicular, denominator)


def test_aperiodic_kind_requires_exact_canonical_construction():
    p = ProjectionConfig.paired_rational(schema(2))
    with pytest.raises(GeometricValidationError):
        replace(p, kind=ProjectionKind.SQRT2_CUT_AND_PROJECT)
    with pytest.raises(GeometricValidationError):
        ProjectionConfig.cut_and_project_sqrt2(schema(3))
    with pytest.raises(GeometricValidationError):
        replace(p, offset_ticks=(0, float("inf")))


@pytest.mark.parametrize(
    "values",
    [
        (),
        (0,),
        (0, 0, 0),
        (True, 1),
        (float("nan"), 0),
        (float("inf"), 0),
        (10_001, 0),
        (2**4096, 0),
        [0, 0],
    ],
)
def test_projection_rejects_invalid_vectors(values):
    with pytest.raises(GeometricValidationError):
        ProjectionConfig.cut_and_project_sqrt2(schema(2)).project(values)


def test_closed_box_and_sphere_margins_in_exact_coordinates():
    box = HyperrectangleWindow((Quadratic(-2),), (Quadratic(2),), 1)
    sphere = HypersphereWindow((Quadratic(0),), Quadratic(2), 3)
    for point, member, reason, margin in (
        (Quadratic(1), True, WindowReason.INSIDE, Quadratic(1)),
        (Quadratic(2), True, WindowReason.ON_BOUNDARY, Quadratic(0)),
        (Quadratic(3), False, WindowReason.OUTSIDE, Quadratic(-1)),
    ):
        outcome = box.evaluate((point,), normalizer_squared=1)
        assert (outcome.member, outcome.reason, outcome.margin) == (
            member,
            reason,
            margin,
        )
        assert outcome.margin_kind is MarginKind.FACE_SLACK
    for point, member, reason, margin in (
        (Quadratic(1), True, WindowReason.INSIDE, Quadratic(1)),
        (Quadratic(0, 1), True, WindowReason.ON_BOUNDARY, Quadratic(0)),
        (Quadratic(2), False, WindowReason.OUTSIDE, Quadratic(-2)),
    ):
        outcome = sphere.evaluate((point,), normalizer_squared=3)
        assert (outcome.member, outcome.reason, outcome.margin) == (
            member,
            reason,
            margin,
        )
        assert outcome.margin_kind is MarginKind.SQUARED_RADIUS_SLACK


@pytest.mark.parametrize(
    "point",
    [
        (),
        (Quadratic(0), Quadratic(0)),
        (float("nan"),),
        (float("inf"),),
        (True,),
        [Quadratic(0)],
        (Quadratic(2**100),),
    ],
)
def test_window_invalid_points_cannot_be_members(point):
    sphere = HypersphereWindow((Quadratic(0),), Quadratic(2), 1)
    result = sphere.evaluate(point, normalizer_squared=1)
    assert (
        not result.member
        and result.reason is WindowReason.INVALID_POINT
        and result.margin is None
    )
    assert not sphere.evaluate((Quadratic(0),), normalizer_squared=3).member


def test_invalid_window_configuration_is_rejected():
    with pytest.raises(GeometricValidationError):
        HyperrectangleWindow((Quadratic(1),), (Quadratic(1),), 1)
    with pytest.raises(GeometricValidationError):
        HypersphereWindow((Quadratic(0),), Quadratic(0), 1)
    with pytest.raises(GeometricValidationError):
        HypersphereWindow((Quadratic(0),), Quadratic(1, -1), 1)
    with pytest.raises(GeometricValidationError):
        HypersphereWindow((), Quadratic(1), 1)


def _split(s, role, seed, *, shift=0, count=128, tied=False):
    points = ((100, 0), (-100, 0), (0, 100), (0, -100))
    signs = random.Random(seed)
    return CalibrationDataset(
        f"dataset-{seed}",
        "synthetic-test-v1",
        s.schema_id,
        role,
        seed,
        tuple(
            CalibrationSample(
                f"sample-{seed}-{i}",
                (
                    points[i % 4]
                    if tied
                    else (signs.choice((-1, 1)) * (i + 1 + shift), 2 * (i + 1 + shift))
                ),
                SampleLabel.NOMINAL,
            )
            for i in range(count)
        ),
    )


@pytest.mark.parametrize("geometry", list(WindowKind))
def test_calibration_quantile_split_separation_and_held_out(geometry):
    p = ProjectionConfig.identity(schema(2))
    plan = CalibrationPlan(geometry, (Quadratic(0), Quadratic(0)), 7500, 0, 100)
    fit = _split(p.schema, SplitRole.CALIBRATION, 11)
    validation = _split(p.schema, SplitRole.VALIDATION, 12)
    held = _split(p.schema, SplitRole.HELD_OUT, 13)
    artifact = calibrate_window(p, plan, fit, validation)
    assert (
        artifact.status is CalibrationStatus.PASSED and artifact.selection_passes == 1
    )
    assert artifact.calibration.rate.accepted == artifact.validation.rate.accepted == 96
    lower, upper = artifact.calibration.rate.wilson_interval()
    assert lower < 0.75 < upper
    assert artifact == calibrate_window(p, plan, fit, validation)
    report = assess_held_out(p, artifact, held)
    assert report.rate.accepted == 96 and report.fingerprint not in (
        artifact.calibration.fingerprint,
        artifact.validation.fingerprint,
    )
    c = GeometricConfig.from_calibration(p, artifact, max_age_ms=1000)
    assert c.window == artifact.candidate_window
    failed = calibrate_window(
        p, plan, fit, _split(p.schema, SplitRole.VALIDATION, 14, shift=200)
    )
    assert failed.status is CalibrationStatus.FAILED
    assert failed.reason is CalibrationReason.VALIDATION_TARGET_MISSED
    assert failed.candidate_window == artifact.candidate_window  # no retuning
    with pytest.raises(CalibrationError):
        GeometricConfig.from_calibration(p, failed, max_age_ms=1000)
    with pytest.raises(GeometricValidationError):
        replace(
            failed, status=CalibrationStatus.PASSED, reason=CalibrationReason.CALIBRATED
        )
    with pytest.raises(CalibrationError):
        assess_held_out(p, artifact, replace(fit, role=SplitRole.HELD_OUT))
    with pytest.raises(CalibrationError):
        GeometricConfig.from_calibration(
            ProjectionConfig.cut_and_project_sqrt2(p.schema), artifact, max_age_ms=1000
        )


def test_calibration_failure_modes_and_no_fallback():
    p = ProjectionConfig.identity(schema(2))
    plan = CalibrationPlan(WindowKind.HYPERSPHERE, (Quadratic(0),) * 2, 7500, 100, 100)
    fit, validation = _split(p.schema, SplitRole.CALIBRATION, 21), _split(
        p.schema, SplitRole.VALIDATION, 22
    )
    bad_label = replace(
        fit,
        samples=(replace(fit.samples[0], label=SampleLabel.NON_NOMINAL),)
        + fit.samples[1:],
    )
    duplicate = replace(
        validation,
        samples=(replace(validation.samples[0], sample_id=fit.samples[0].sample_id),)
        + validation.samples[1:],
    )
    cases = (
        (bad_label, validation, CalibrationReason.NON_NOMINAL_SAMPLE),
        (
            replace(fit, role=SplitRole.HELD_OUT),
            validation,
            CalibrationReason.WRONG_PARTITION,
        ),
        (
            replace(fit, samples=fit.samples[:20]),
            validation,
            CalibrationReason.INSUFFICIENT_SAMPLES,
        ),
        (
            replace(fit, samples=(fit.samples[0],) * (MAX_CALIBRATION_SAMPLES + 1)),
            validation,
            CalibrationReason.INVALID_DATASET,
        ),
        (
            replace(
                fit, samples=tuple(replace(item, ticks=(1, 2)) for item in fit.samples)
            ),
            validation,
            CalibrationReason.DEGENERATE_DATASET,
        ),
        (
            replace(
                fit,
                samples=(replace(fit.samples[0], ticks=(float("nan"), 0)),)
                + fit.samples[1:],
            ),
            validation,
            CalibrationReason.INVALID_DATASET,
        ),
        (fit, duplicate, CalibrationReason.SPLIT_OVERLAP),
        (fit, replace(validation, seed=fit.seed), CalibrationReason.SPLIT_OVERLAP),
    )
    for first, second, reason in cases:
        with pytest.raises(CalibrationError) as exc:
            calibrate_window(p, plan, first, second)
        assert exc.value.reason is reason
    tied = calibrate_window(
        p, plan, _split(p.schema, SplitRole.CALIBRATION, 23, tied=True), validation
    )
    assert (
        tied.status is CalibrationStatus.FAILED
        and tied.reason is CalibrationReason.FIT_TARGET_MISSED
    )
    assert tied.ties_at_bound == 128
    with pytest.raises(CalibrationError):
        tied.require_window(p)


@pytest.mark.parametrize("kind", ["identity", "rational", "irrational"])
def test_governor_determinism_audit_and_evidence_binding(kind):
    gov = observer(kind=kind)
    obs, ctx = observation(gov, (1, 2, 3, 4))
    d = gov.evaluate(obs, ctx)
    assert d.disposition is GeometricDisposition.ACCEPTED
    assert d == gov.evaluate(obs, ctx)
    assert d.audit.observation == obs and d.audit.context == ctx
    assert d.audit.evidence_digest and d.audit.context_digest and d.audit.audit_id
    assert d.audit.configuration_id == gov.configuration.configuration_id
    assert (
        d.audit.experimental_only
        and d.audit.discarded_dimensions
        == gov.configuration.projection.discarded_dimensions
    )
    assert (
        d.audit.internal_lattice_injective
        == gov.configuration.projection.internal_lattice_injective
    )
    json.dumps(d.audit.to_dict(), sort_keys=True, allow_nan=False)
    altered = replace(
        obs, readings=(replace(obs.readings[0], ticks=2),) + obs.readings[1:]
    )
    assert gov.evaluate(altered, ctx).audit.evidence_digest != d.audit.evidence_digest
    assert (
        gov.evaluate(
            obs, replace(ctx, evaluation_time_ms=NOW_MS + 1)
        ).audit.context_digest
        != d.audit.context_digest
    )


def test_origin_labels_never_authenticate_observations():
    gov = observer()
    for origin in (EvidenceOrigin.REPORTED, EvidenceOrigin.MODEL_OUTPUT):
        obs, ctx = observation(gov, origin=origin)
        d = gov.evaluate(obs, ctx)
        assert (
            d.audit.window_evaluation.member
            and d.disposition is GeometricDisposition.REVIEW
        )
    obs, ctx = observation(gov, origin=EvidenceOrigin.VERIFIED_AT_INGRESS)
    assert gov.evaluate(obs, ctx).disposition is GeometricDisposition.ACCEPTED


def test_all_invalid_evidence_is_explained_without_serializing_invalid_payload():
    gov = observer()
    obs, ctx = observation(gov)
    bad_values = (True, float("nan"), float("inf"), 2**4096, "0")
    cases = [
        (
            replace(
                obs,
                readings=(replace(obs.readings[0], ticks=value),) + obs.readings[1:],
            ),
            ctx,
            GeometricReason.INVALID_FEATURE_VALUE,
            False,
        )
        for value in bad_values
    ]
    cases += [
        (None, ctx, GeometricReason.INVALID_EVIDENCE, False),
        (
            replace(obs, readings=obs.readings[:-1]),
            ctx,
            GeometricReason.FEATURE_ORDER_MISMATCH,
            True,
        ),
        (
            replace(obs, readings=obs.readings[::-1]),
            ctx,
            GeometricReason.FEATURE_ORDER_MISMATCH,
            True,
        ),
        (
            replace(obs, schema_id=schema(2).schema_id),
            ctx,
            GeometricReason.SCHEMA_MISMATCH,
            True,
        ),
        (
            replace(obs, observed_at_ms=NOW_MS + 1),
            ctx,
            GeometricReason.FUTURE_EVIDENCE,
            True,
        ),
        (
            replace(obs, observed_at_ms=NOW_MS - 1001),
            ctx,
            GeometricReason.STALE_EVIDENCE,
            True,
        ),
        (
            obs,
            replace(ctx, prior_observation_ids=(obs.observation_id,)),
            GeometricReason.REPLAYED_EVIDENCE,
            True,
        ),
        (
            obs,
            replace(ctx, request_id="other-req"),
            GeometricReason.BINDING_MISMATCH,
            True,
        ),
        (obs, None, GeometricReason.INVALID_CONTEXT, True),
        (
            obs,
            replace(ctx, prior_observation_ids=("old",) * (MAX_REPLAY_IDS + 1)),
            GeometricReason.INVALID_CONTEXT,
            True,
        ),
        (
            replace(
                obs,
                readings=(replace(obs.readings[0], ticks=10_001),) + obs.readings[1:],
            ),
            ctx,
            GeometricReason.INVALID_FEATURE_VALUE,
            True,
        ),
    ]
    for bad_obs, bad_ctx, reason, digest_present in cases:
        d = gov.evaluate(bad_obs, bad_ctx)
        assert (
            d.disposition is GeometricDisposition.INVALID_EVIDENCE
            and d.reason is reason
        )
        assert (d.audit.evidence_digest is not None) == digest_present
        assert d.audit.projection is None and d.audit.window_evaluation is None
        json.dumps(d.audit.to_dict(), allow_nan=False)
    assert (
        gov.evaluate(replace(obs, observed_at_ms=NOW_MS - 1000), ctx).disposition
        is GeometricDisposition.ACCEPTED
    )


@pytest.mark.parametrize("original", list(DecisionOutcome))
@pytest.mark.parametrize("contained", [False, True, None])
@pytest.mark.parametrize("findings", ["accept", "reject", "review", "invalid"])
def test_authority_containment_and_experimental_isolation(
    original, contained, findings
):
    gov = observer()
    baseline = existing_outcome(original)
    obs, ctx = observation(gov)
    if findings == "reject":
        obs = replace(
            obs, readings=(replace(obs.readings[0], ticks=100),) + obs.readings[1:]
        )
    elif findings == "review":
        obs = replace(
            obs,
            readings=(replace(obs.readings[0], origin=EvidenceOrigin.REPORTED),)
            + obs.readings[1:],
        )
    elif findings == "invalid":
        obs = replace(obs, readings=())
    ctx = replace(ctx, expected_binding_id=comparison_binding_id(baseline, obs))
    before = baseline
    with (
        patch.object(
            CybersecurityGovernor,
            "authorize",
            side_effect=AssertionError("unexpected authorization"),
        ),
        patch.object(
            CybersecurityActionWrapper,
            "execute",
            side_effect=AssertionError("unexpected execution"),
        ),
    ):
        comparison = gov.compare(baseline, obs, ctx, containment_active=contained)
    expected = (
        original is DecisionOutcome.ALLOW
        and contained is False
        and findings == "accept"
    )
    assert comparison.counterfactual_pass is expected
    assert comparison.experimental_only and comparison.existing.outcome is original
    assert comparison.existing.reported_authorized is baseline.authorized
    assert baseline is before
    if contained is True:
        assert comparison.reason is ComparisonReason.CONTAINMENT_ACTIVE
    assert not hasattr(gov, "authorize") and not hasattr(gov, "execute")


def test_comparison_mismatch_and_math_failure_do_not_pass():
    gov, existing = observer(), existing_outcome(DecisionOutcome.ALLOW)
    obs, ctx = observation(gov)
    ctx = replace(ctx, expected_binding_id=comparison_binding_id(existing, obs))
    wrong_time = replace(ctx, evaluation_time_ms=NOW_MS + 1)
    result = gov.compare(existing, obs, wrong_time, containment_active=False)
    assert (
        not result.counterfactual_pass
        and result.reason is ComparisonReason.EXISTING_DECISION_BINDING_MISMATCH
    )
    assert not gov.compare(
        replace(existing, authorized=False), obs, ctx, containment_active=False
    ).counterfactual_pass
    with patch.object(
        ProjectionConfig,
        "project",
        side_effect=GeometricValidationError("simulated failure"),
    ):
        result = gov.compare(existing, obs, ctx, containment_active=False)
    assert (
        not result.counterfactual_pass
        and result.geometric.reason is GeometricReason.MATHEMATICAL_FAILURE
    )
    with patch.object(
        ProjectionConfig,
        "project",
        side_effect=RuntimeError("simulated internal fault"),
    ):
        result = gov.evaluate(obs, ctx)
    assert result.disposition is GeometricDisposition.INVALID_EVIDENCE
    assert result.reason is GeometricReason.MATHEMATICAL_FAILURE


def test_immutable_configuration_rejects_invalid_replacement():
    gov = observer(kind="irrational")
    obs, ctx = observation(gov)
    before = gov.evaluate(obs, ctx)
    with pytest.raises(GeometricValidationError):
        replace(
            gov.configuration,
            window=HypersphereWindow((Quadratic(0),) * 2, Quadratic(9), 1),
        )
    with pytest.raises(FrozenInstanceError):
        gov.configuration = observer().configuration
    assert gov.evaluate(obs, ctx) == before


def test_bounded_maximum_dimension_and_no_retained_observation_history():
    gov = observer(16, "irrational")
    obs, ctx = observation(gov)
    first = gov.evaluate(obs, ctx)
    for _ in range(256):
        assert gov.evaluate(obs, ctx) == first
    assert tuple(vars(gov)) == ("configuration",)
    with pytest.raises(GeometricValidationError):
        schema(17)


def test_untrusted_objects_are_not_coerced_or_serialized():
    class Unexpected:
        def __repr__(self):
            raise AssertionError("unexpected repr")

        def __eq__(self, other):
            raise AssertionError("unexpected equality")

        def __iter__(self):
            raise AssertionError("unexpected iteration")

    gov = observer()
    obs, ctx = observation(gov)
    for altered in (
        replace(obs, schema_id=Unexpected()),
        replace(obs, readings=Unexpected()),
        replace(
            obs,
            readings=(replace(obs.readings[0], ticks=Unexpected()),) + obs.readings[1:],
        ),
    ):
        result = gov.evaluate(altered, ctx)
        assert result.disposition is GeometricDisposition.INVALID_EVIDENCE
        assert result.audit.evidence_digest is None
    p = ProjectionConfig.identity(schema(2))
    plan = CalibrationPlan(WindowKind.HYPERSPHERE, (Quadratic(0),) * 2, 7500, 100, 100)
    with pytest.raises(CalibrationError):
        calibrate_window(
            p,
            plan,
            replace(
                _split(p.schema, SplitRole.CALIBRATION, 31), schema_id=Unexpected()
            ),
            _split(p.schema, SplitRole.VALIDATION, 32),
        )


def test_observer_does_not_invoke_local_computing_or_external_operations():
    from ailee.local_computing.common.service import LocalComputingTrust

    gov = observer(kind="irrational")
    obs, ctx = observation(gov)
    existing = existing_outcome(DecisionOutcome.ALLOW)
    ctx = replace(ctx, expected_binding_id=comparison_binding_id(existing, obs))
    with (
        patch.object(
            LocalComputingTrust,
            "govern",
            side_effect=AssertionError("native governance"),
        ),
        patch("socket.socket", side_effect=AssertionError("network access")),
        patch("subprocess.Popen", side_effect=AssertionError("process execution")),
    ):
        assert gov.compare(
            existing, obs, ctx, containment_active=False
        ).counterfactual_pass


def test_audit_replay_across_python_hash_seeds():
    expression = (
        "from tests.test_cybersecurity_geometric import observer, observation; "
        "import json; g=observer(kind='irrational'); o,c=observation(g,(1,2,3,4)); "
        "print(json.dumps(g.evaluate(o,c).audit.to_dict(),sort_keys=True))"
    )
    outputs = [
        subprocess.check_output(
            [sys.executable, "-c", expression],
            text=True,
            env=dict(os.environ, PYTHONHASHSEED=str(seed)),
        )
        for seed in (0, 19, 173)
    ]
    assert outputs[0] == outputs[1] == outputs[2]


def test_independent_comparison_binding():
    gov = observer()
    obs, ctx = observation(gov)
    original = existing_outcome(DecisionOutcome.ALLOW)
    assert gov.evaluate(obs, ctx).disposition is GeometricDisposition.ACCEPTED
    unbound = gov.compare(original, obs, ctx, containment_active=False)
    assert not unbound.counterfactual_pass
    assert unbound.reason is ComparisonReason.MISSING_COMPARISON_BINDING
    ctx = replace(ctx, expected_binding_id=comparison_binding_id(original, obs))
    assert gov.compare(original, obs, ctx, containment_active=False).counterfactual_pass
    base = CybersecurityAuthorizationRequest(
        obs.request_id, original.action_tier, original.canonical_url, NOW
    )
    for request in (
        replace(base, url="https://example.org/another"),
        replace(base, action_tier=ActionTier.OPEN_WEBSITE),
        replace(base, evaluation_time=NOW.replace(microsecond=9)),
    ):
        other = CybersecurityGovernor().authorize(request)
        assert other.outcome is DecisionOutcome.ALLOW
        result = gov.compare(other, obs, ctx, containment_active=False)
        assert (
            not result.counterfactual_pass
            and result.reason is ComparisonReason.EXISTING_DECISION_BINDING_MISMATCH
        )
    for reading in (
        replace(obs.readings[0], ticks=1),
        replace(obs.readings[0], origin=EvidenceOrigin.VERIFIED_AT_INGRESS),
    ):
        changed = replace(obs, readings=(reading,) + obs.readings[1:])
        result = gov.compare(original, changed, ctx, containment_active=False)
        assert (
            result.geometric.disposition is GeometricDisposition.ACCEPTED
            and not result.counterfactual_pass
        )
    assert comparison_binding_id(original, replace(obs, request_id="other")) is None
    assert (
        gov.evaluate(obs, replace(ctx, expected_binding_id=True)).reason
        is GeometricReason.INVALID_CONTEXT
    )
    for fields in (
        {"canonical_url": None},
        {"canonical_url": ""},
        {"reason": CybersecurityReason.REVIEW_REQUIRED},
    ):
        other = replace(original, audit=replace(original.audit, **fields), **fields)
        assert comparison_binding_id(other, obs) is None
        assert (
            gov.compare(other, obs, ctx, containment_active=False).reason
            is ComparisonReason.INVALID_EXISTING_DECISION
        )


def test_split_content_and_calibration_source_verification():
    p = ProjectionConfig.identity(schema(2))
    plan = CalibrationPlan(WindowKind.HYPERSPHERE, (Quadratic(0),) * 2, 7500, 0, 100)
    fit, val = _split(p.schema, SplitRole.CALIBRATION, 101), _split(
        p.schema, SplitRole.VALIDATION, 102
    )
    artifact = calibrate_window(p, plan, fit, val)

    def copied(source, role):
        return replace(
            source,
            role=role,
            dataset_id="new",
            seed=201,
            samples=tuple(
                replace(row, sample_id=f"new-{i}")
                for i, row in enumerate(reversed(source.samples))
            ),
        )

    with pytest.raises(CalibrationError, match="SPLIT_OVERLAP"):
        calibrate_window(p, plan, fit, copied(fit, SplitRole.VALIDATION))
    for source in (fit, val):
        with pytest.raises(CalibrationError, match="SPLIT_OVERLAP"):
            assess_held_out(p, artifact, copied(source, SplitRole.HELD_OUT))
    artifact.verify_sources(p, fit, val)
    for metadata in (
        {"seed": 97},
        {"dataset_id": "another-fit"},
        {"sample_ids": tuple(reversed(artifact.calibration.sample_ids))},
    ):
        edited = replace(
            artifact, calibration=replace(artifact.calibration, **metadata)
        )
        assert artifact.artifact_id != edited.artifact_id
        with pytest.raises(CalibrationError, match="ARTIFACT_MISMATCH"):
            edited.verify_sources(p, fit, val)
    candidate = artifact.candidate_window
    changed = replace(candidate, radius_squared=candidate.radius_squared + Quadratic(1))
    with pytest.raises(CalibrationError, match="ARTIFACT_MISMATCH"):
        replace(artifact, candidate_window=changed).verify_sources(p, fit, val)
    with pytest.raises(GeometricValidationError, match="rank or ties"):
        replace(artifact, ties_at_bound=artifact.calibration.rate.accepted + 1)


def test_rational_artifact_rejects_irrational_bound():
    p = ProjectionConfig.identity(schema(2))
    plan = CalibrationPlan(WindowKind.HYPERSPHERE, (Quadratic(0),) * 2, 7500, 0, 100)
    artifact = calibrate_window(
        p,
        plan,
        _split(p.schema, SplitRole.CALIBRATION, 81),
        _split(p.schema, SplitRole.VALIDATION, 82),
    )
    window = artifact.candidate_window
    changed = replace(
        artifact,
        candidate_window=replace(
            window, radius_squared=window.radius_squared + Quadratic(0, 1)
        ),
    )
    with pytest.raises(CalibrationError, match="CONFIGURATION_MISMATCH"):
        assess_held_out(p, changed, _split(p.schema, SplitRole.HELD_OUT, 83))
