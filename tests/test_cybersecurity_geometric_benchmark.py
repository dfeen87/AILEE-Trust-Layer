# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Predeclared benchmark contracts and archived evidence verification."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import json
import pytest
from scripts import cybersecurity_geometric_validation as validation

from scripts import cybersecurity_geometric_benchmark as bench
from ailee.domains.cybersecurity import CybersecurityGovernor
from ailee.domains.cybersecurity.geometric import (
    GeometricConfig,
    GeometricGovernor,
    HypersphereWindow,
    ProjectionConfig,
    Quadratic,
    SplitRole,
)
from ailee.domains.cybersecurity.geometric.invariants import _fingerprint

ARCHIVE = (
    Path(__file__).parent
    / "fixtures"
    / "cybersecurity"
    / "geometric_phase1_results.json"
)


def test_fixed_generator_and_split_identity():
    schema = bench.feature_schema()
    fit = bench._nominal_split(schema, bench.SEEDS[0], SplitRole.CALIBRATION, 128)
    val = bench._nominal_split(schema, bench.SEEDS[0], SplitRole.VALIDATION, 128)
    held = bench._nominal_split(schema, bench.SEEDS[0], SplitRole.HELD_OUT, 128)
    assert fit == bench._nominal_split(
        schema, bench.SEEDS[0], SplitRole.CALIBRATION, 128
    )
    assert len({fit.seed, val.seed, held.seed}) == 3
    assert (
        len(
            {item.sample_id for dataset in (fit, val, held) for item in dataset.samples}
        )
        == 384
    )
    assert all(
        schema.validate_vector(item.ticks) == item.ticks
        for dataset in (fit, val, held)
        for item in dataset.samples
    )
    for cohort in bench.COHORTS:
        draws = bench._FixedDraws(67)
        for _ in range(64):
            schema.validate_vector(bench._cohort_ticks(draws, cohort))


def test_metric_arithmetic_and_undefined_rates():
    result = bench._metrics([True, True, False, False], [True, False, True, False])
    assert (result["tp"], result["fp"], result["tn"], result["fn"]) == (1, 1, 1, 1)
    assert all(
        result[name]["rate"] == 0.5
        for name in ("tpr", "fpr", "tnr", "fnr", "precision", "recall")
    )
    assert result["f1"] == 0.5
    nominal_only = bench._metrics([False, False], [False, False])
    assert (
        nominal_only["tpr"]["rate"] is None
        and nominal_only["precision"]["rate"] is None
    )
    assert nominal_only["f1"] is None


def test_matched_delta_uses_paired_labels_and_declines_unmatched_operating_points():
    labels = [False] * 200 + [True] * 4
    cohorts = ["nominal"] * 200 + ["coordinated_mixed_deviation"] * 4
    baseline = [True] * 10 + [False] * 190 + [True, False, False, True]
    geo = [True] * 11 + [False] * 189 + [True, True, True, False]
    result = bench._matched_comparison(labels, cohorts, geo, baseline)
    assert result["matched_fpr_within_predeclared_tolerance"]
    assert result["matched_delta_s"]["delta"] == 0.25
    assert result["matched_coordinated_delta_s"]["geometric_only"] == 2
    assert result["matched_coordinated_delta_s"]["baseline_only"] == 1
    unmatched = bench._matched_comparison(
        labels, cohorts, [True] * 40 + [False] * 160 + geo[-4:], baseline
    )
    assert not unmatched["matched_fpr_within_predeclared_tolerance"]
    assert (
        unmatched["matched_delta_s"] is None
        and unmatched["raw_tpr_difference"]["delta"] == 0.25
    )


def test_covariance_reference_inverse_is_exact():
    matrix = ((4, 2), (2, 3))
    inverse = bench._inverse_fraction(matrix)
    assert inverse == (
        (Fraction(3, 8), Fraction(-1, 4)),
        (Fraction(-1, 4), Fraction(1, 2)),
    )
    for i in range(2):
        for j in range(2):
            assert sum(matrix[i][k] * inverse[k][j] for k in range(2)) == int(i == j)


def test_covariance_calibration_does_not_consume_held_out_and_validation_cannot_refit():
    schema = bench.feature_schema()
    projection = ProjectionConfig.identity(schema)
    fit = bench._nominal_split(
        schema, bench.SEEDS[0], SplitRole.CALIBRATION, bench.FIT_N
    )
    validation = bench._nominal_split(
        schema, bench.SEEDS[0], SplitRole.VALIDATION, bench.VALIDATION_N
    )
    model, report = bench._fit_covariance(projection, fit, validation)
    assert model is not None and report["status"] == "PASSED"
    assert report["held_out_nominal"] is None
    shifted = replace(
        validation,
        dataset_id="validation-drift",
        seed=validation.seed + 1,
        samples=tuple(
            replace(item, ticks=tuple(value + 3500 for value in item.ticks))
            for item in validation.samples
        ),
    )
    _, drift_report = bench._fit_covariance(projection, fit, shifted)
    assert drift_report["center_sums"] == report["center_sums"]
    assert drift_report["precision_numerators"] == report["precision_numerators"]
    assert drift_report["score_bound"] == report["score_bound"]


def test_native_scope_and_common_integrity_conformance_are_separate():
    schema = bench.feature_schema()
    held = bench._nominal_split(schema, bench.SEEDS[0], SplitRole.HELD_OUT, 128)
    _, _, native, integrity = bench._workloads(schema, bench.SEEDS[0], held)
    projection = ProjectionConfig.identity(schema)
    model = GeometricGovernor(
        GeometricConfig(
            projection,
            HypersphereWindow((Quadratic(0),) * 4, Quadratic(10_000), 1),
            bench.MAX_AGE_MS,
        )
    )
    base = CybersecurityGovernor()
    assert all(
        bench._evaluate(schema, "A_existing", None, base, case).flagged == case.positive
        for case in native
    )
    assert all(
        not bench._evaluate(schema, "A_existing", None, base, case).flagged
        for case in integrity
    )
    assert all(
        bench._evaluate(schema, "B_full_sphere", model, base, case).flagged
        == case.positive
        for case in native + integrity
    )


def test_archived_functional_report_has_exact_counts_and_digest():
    with ARCHIVE.open(encoding="utf-8") as handle:
        result = json.load(handle)
    functional = result["functional"]
    assert result["functional_digest"] == _fingerprint(
        "benchmark-report/v1", functional
    )
    assert (
        functional["protocol"] == bench.PROTOCOL
        and functional["baseline_main"] == bench.BASELINE_MAIN
    )
    assert functional["seeds"] == list(bench.SEEDS)
    assert functional["adaptive_adversarial_evasion_rate"]["rate"] is None
    assert functional["separate_native_policy_scope"]
    for run in functional["runs"]:
        for name in bench.MODEL_NAMES:
            model = run["observations"][name]
            if model["status"] == "CALIBRATION_FAILED":
                assert run["calibration"][name]["status"] == "FAILED"
                continue
            metrics = model["behavior"]
            assert metrics["tp"] + metrics["fn"] == len(bench.COHORTS) * bench.COHORT_N
            assert metrics["tn"] + metrics["fp"] == bench.NOMINAL_N
            assert model["decision_replay_comparisons"] == (
                bench.NOMINAL_N
                + len(bench.COHORTS) * bench.COHORT_N
                + bench.SHIFT_N
                + 10
            )


def test_paired_match_requires_both_populations_and_aligned_predictions():
    for labels in ([], [True] * 4, [False] * 4):
        result = bench._matched_comparison(
            labels, ["nominal"] * len(labels), labels, labels
        )
        assert (
            result["matched_delta_s"] is None
            and result["matched_coordinated_delta_s"] is None
        )
    for predictions in ([True], [1, 0]):
        with pytest.raises(ValueError):
            bench._matched_comparison(
                [True, False], ["x", "nominal"], predictions, [True, False]
            )


@pytest.mark.parametrize(
    "project",
    [ProjectionConfig.paired_rational, ProjectionConfig.cut_and_project_sqrt2],
)
def test_two_space_expansion(project):
    from ailee.domains.cybersecurity.geometric import CalibrationError

    p = project(bench.feature_schema())
    rows = ((-3, 2, 1, 0), (3, 2, 0, -1), (0, 0, 0, 0), (-10000, 10000, 3, 6))
    model = validation._EnergyScore.from_fit(
        p, [validation._energies(p, row) for row in rows[:2]]
    )
    for row in rows:
        energy = validation._energies(p, row)
        assert sum(energy, Quadratic(0)) == Quadratic(
            sum(x * x for x in row) * p.normalizer_squared
        )
        assert model.projected(energy) == model.expanded(row)
    with pytest.raises(CalibrationError, match="DEGENERATE_DATASET"):
        validation._EnergyScore.from_fit(p, [(Quadratic(0), Quadratic(1))])


def test_paired_uncertainty_allows_unobserved_discordance():
    assert validation._paired_interval(bench._paired_delta([])) is None
    lower, upper = validation._paired_interval(bench._paired_delta([0] * 200))
    assert -0.03 < lower < 0 < upper < 0.03 and lower == -upper
    lower, upper = validation._paired_interval(bench._paired_delta([1] * 200))
    assert 0.94 < lower < upper == 1


def test_two_space_validation_can_veto_without_refitting():
    s = bench.feature_schema()
    p = ProjectionConfig.cut_and_project_sqrt2(s)
    fit = bench._nominal_split(s, bench.SEEDS[0], SplitRole.CALIBRATION, bench.FIT_N)
    val = bench._nominal_split(
        s, bench.SEEDS[0], SplitRole.VALIDATION, bench.VALIDATION_N
    )
    drift = replace(
        val,
        samples=tuple(
            replace(row, ticks=tuple(x + 3500 for x in row.ticks))
            for row in val.samples
        ),
    )
    model, bound, report = validation._fit_two_space(p, fit, val)
    other, other_bound, drift_report = validation._fit_two_space(p, fit, drift)
    assert (
        report["status"] == "PASSED"
        and drift_report["reason"] == "VALIDATION_TARGET_MISSED"
    )
    assert (model, bound) == (other, other_bound)
    assert (
        report["fit_and_validation_score_mismatches"]
        == drift_report["fit_and_validation_score_mismatches"]
        == 0
    )


def test_frozen_case_trace_and_validation_archive():
    old = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    gold = json.loads(
        ARCHIVE.with_name("geometric_phase1_original_flags.json").read_text(
            encoding="utf-8"
        )
    )
    assert (
        gold["source_functional_digest"]
        == "sha256:b1a781ce6ec289fe9a14c1bb5358e46886749cb8cfd63ca24a61bd26b7734b98"
    )
    assert gold["source_commit"] == "f9517ed4d3b1b5975720c78c786ec34346ffe9d8"
    replay = json.loads(json.dumps(old["functional"]))
    for run in replay["runs"]:
        for name, result in run["observations"].items():
            result["behavior_flags_digest"] = gold["flags_by_seed"][str(run["seed"])][
                name
            ]
    assert bench.verify_original(replay, old, gold) == 104448
    replay["runs"][0]["observations"]["C_sqrt2_sphere"][
        "behavior_flags_digest"
    ] = "changed"
    with pytest.raises(ValueError, match="classifications differ"):
        bench.verify_original(replay, old, gold)
    replay["runs"] = []
    with pytest.raises(ValueError):
        bench.verify_original(replay, old, gold)
    archive = json.loads(
        ARCHIVE.with_name("geometric_phase1_validation.json").read_text(
            encoding="utf-8"
        )
    )
    f = archive["functional"]
    assert archive["functional_digest"] == _fingerprint("independent-validation/v1", f)
    assert f["protocol_commit"] == validation.PROTOCOL_COMMIT
    assert f["seeds"] == list(validation.SEEDS) and set(validation.SEEDS).isdisjoint(
        bench.SEEDS
    )
    assert f["failures"] == [] and len(f["pooled"]) == 5
    for run in f["runs"]:
        assert all(
            v == {"score_mismatches": 0, "score_checks": 8960}
            for v in run["ambient_equivalence"].values()
        )
