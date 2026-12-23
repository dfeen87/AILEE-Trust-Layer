# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Offline follow-up registered in docs/CYBERSECURITY_GEOMETRIC_VALIDATION.md."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple

from ailee.domains.cybersecurity import CybersecurityGovernor, DecisionOutcome
from ailee.domains.cybersecurity.geometric import (
    CalibrationError,
    CalibrationReason,
    CalibrationStatus,
    ProjectionConfig,
    Quadratic,
    SplitRole,
    WindowKind,
    assess_held_out,
    calibrate_window,
)
from ailee.domains.cybersecurity.geometric.calibration import (
    _disjoint,
    _split_report,
    _target_rank,
    _validate_split,
)
from ailee.domains.cybersecurity.geometric.invariants import _fingerprint
from . import cybersecurity_geometric_benchmark as bench

PROTOCOL = "geometric-cybersecurity-independent-validation/v1"
PROTOCOL_COMMIT = "89c4760924c1938e0c5c32289161ffca5d23b476"
SEEDS = (20261011, 20261017, 20261023, 20261029, 20261104)
BASES = ("rational", "sqrt2")
COVARIANCE = "D_covariance"
METHODS = (COVARIANCE,) + tuple(
    f"{basis}_{region}" for basis in BASES for region in ("perpendicular", "both")
)


def _energies(projection, ticks):
    point = projection.project(ticks)
    return tuple(
        sum((x * x for x in row), Quadratic(0))
        for row in (point.parallel, point.perpendicular)
    )


@dataclass(frozen=True)
class _EnergyScore:
    parallel_sum: Quadratic
    perpendicular_sum: Quadratic
    ambient: Tuple[Quadratic, Quadratic, Quadratic]

    @classmethod
    def from_fit(cls, projection, energies):
        u = sum((p for p, _ in energies), Quadratic(0))
        v = sum((q for _, q in energies), Quadratic(0))
        if u.sign <= 0 or v.sign <= 0:
            raise CalibrationError(CalibrationReason.DEGENERATE_DATASET)
        c, h = projection.parallel_rows[0][:2]
        return cls(
            u,
            v,
            (
                u * h * h + v * c * c,
                Quadratic(2) * (v - u) * c * h,
                u * c * c + v * h * h,
            ),
        )

    def projected(self, energies):
        p, q = energies
        return q * self.parallel_sum + p * self.perpendicular_sum

    def expanded(self, ticks):
        # Independent path through the original feature coordinates.
        xx, xy, yy = self.ambient
        score = Quadratic(0)
        for a, b in zip(ticks[::2], ticks[1::2]):
            score += (
                xx * Quadratic(a * a) + xy * Quadratic(a * b) + yy * Quadratic(b * b)
            )
        return score


def _fit_two_space(projection, fit, validation):
    plan = bench._plan(projection, WindowKind.HYPERSPHERE)
    _validate_split(projection, plan, fit, SplitRole.CALIBRATION)
    _validate_split(projection, plan, validation, SplitRole.VALIDATION)
    if fit.workload_id != validation.workload_id:
        raise CalibrationError(CalibrationReason.CONFIGURATION_MISMATCH)
    _disjoint(fit, validation)
    energies = tuple(_energies(projection, row.ticks) for row in fit.samples)
    model = _EnergyScore.from_fit(projection, energies)
    fit_scores = [model.projected(e) for e in energies]
    rank = _target_rank(len(fit_scores), bench.TARGET_BPS)
    bound = sorted(fit_scores)[rank - 1]
    val_scores = [
        model.projected(_energies(projection, row.ticks)) for row in validation.samples
    ]
    fit_report = _split_report(fit, sum(s <= bound for s in fit_scores))
    val_report = _split_report(validation, sum(s <= bound for s in val_scores))
    mismatches = sum(
        s != model.expanded(row.ticks)
        for split, scores in ((fit, fit_scores), (validation, val_scores))
        for row, s in zip(split.samples, scores)
    )
    if bound.sign <= 0:
        reason = "INVALID_BOUND"
    elif not fit_report.rate.within_target(bench.TARGET_BPS, bench.FIT_TOLERANCE_BPS):
        reason = "FIT_TARGET_MISSED"
    elif not val_report.rate.within_target(
        bench.TARGET_BPS, bench.VALIDATION_TOLERANCE_BPS
    ):
        reason = "VALIDATION_TARGET_MISSED"
    else:
        reason = "CALIBRATED"
    return (
        model,
        bound,
        {
            "status": "PASSED" if reason == "CALIBRATED" else "FAILED",
            "reason": reason,
            "rank": rank,
            "bound": asdict(bound),
            "model": asdict(model),
            "fit": bench._split_summary(fit_report),
            "validation": bench._split_summary(val_report),
            "fit_and_validation_score_checks": len(fit_scores) + len(val_scores),
            "fit_and_validation_score_mismatches": mismatches,
        },
    )


def _summary(labels, cohorts, flags, shifted):
    common = [
        flag
        for flag, cohort in zip(flags, cohorts)
        if cohort == "coordinated_common_mode"
    ]
    return {
        "behavior": bench._metrics(labels, flags),
        "common_mode_tpr": bench._ratio(sum(common), len(common)),
        "shifted_nominal_fpr": bench._ratio(sum(shifted), len(shifted)),
    }


def _paired_interval(delta):
    # Marginal 97.5% Wilson intervals for the two discordant fractions.
    n = delta["samples"]
    if not n:
        return None
    z = 2.241402727604947
    plus = bench._wilson_bounds(delta["geometric_only"], n, z)
    minus = bench._wilson_bounds(delta["baseline_only"], n, z)
    return [round(plus[0] - minus[1], 10), round(plus[1] - minus[0], 10)]


def _comparisons(labels, cohorts, flags):
    result = {}
    for basis in BASES:
        candidate = f"{basis}_both"
        for control in (f"{basis}_perpendicular", COVARIANCE):
            if candidate not in flags or control not in flags:
                continue
            paired = bench._matched_comparison(
                labels, cohorts, flags[candidate], flags[control]
            )
            entry = {
                "matched": paired["matched_fpr_within_predeclared_tolerance"],
                "fpr_candidate": paired["geometric_fpr"]["rate"],
                "fpr_control": paired["baseline_fpr"]["rate"],
            }
            result[f"{candidate}_vs_{control}"] = entry
            for population, key in (
                ("all", "raw_tpr_difference"),
                ("coordinated", "raw_coordinated_tpr_difference"),
            ):
                delta = paired[key]
                entry[population] = {
                    "samples": delta["samples"],
                    "candidate_only": delta["geometric_only"],
                    "control_only": delta["baseline_only"],
                    "raw_delta": delta["delta"],
                    "matched_delta": delta["delta"] if entry["matched"] else None,
                    "paired_wilson_bonferroni95": _paired_interval(delta),
                }
    return result


def _seed_run(schema, seed):
    fit, val, held = (
        bench._nominal_split(schema, seed, role, n)
        for role, n in (
            (SplitRole.CALIBRATION, bench.FIT_N),
            (SplitRole.VALIDATION, bench.VALIDATION_N),
            (SplitRole.HELD_OUT, bench.NOMINAL_N),
        )
    )
    identity = ProjectionConfig.identity(schema)
    _validate_split(
        identity,
        bench._plan(identity, WindowKind.HYPERSPHERE),
        held,
        SplitRole.HELD_OUT,
    )
    _disjoint(fit, held)
    _disjoint(val, held)
    behavior, shifted, _, _ = bench._workloads(schema, seed, held)
    labels = [case.positive for case in behavior]
    cohorts = [case.cohort for case in behavior]
    cases = behavior + shifted
    base = CybersecurityGovernor()
    if any(
        base.authorize(case.request).outcome is not DecisionOutcome.ALLOW
        for case in cases
    ):
        raise ValueError("fixed native policy outcome differs")
    ticks = [tuple(r.ticks for r in case.observation.readings) for case in cases]
    flags, calibration, equivalence = {}, {}, {}
    covariance, calibration[COVARIANCE] = bench._fit_covariance(identity, fit, val)
    if covariance is not None:
        flags[COVARIANCE] = [covariance.score(row) > covariance.bound for row in ticks]
    for basis, projection in zip(
        BASES,
        (
            ProjectionConfig.paired_rational(schema),
            ProjectionConfig.cut_and_project_sqrt2(schema),
        ),
    ):
        single, both = f"{basis}_perpendicular", f"{basis}_both"
        artifact = calibrate_window(
            projection, bench._plan(projection, WindowKind.HYPERSPHERE), fit, val
        )
        passed = artifact.status is CalibrationStatus.PASSED
        nominal = assess_held_out(projection, artifact, held) if passed else None
        calibration[single] = bench._geometry_summary(projection, artifact, nominal)
        if passed:
            window = artifact.require_window(projection)
            flags[single] = [
                not window.evaluate(
                    projection.project(row).perpendicular,
                    normalizer_squared=projection.normalizer_squared,
                ).member
                for row in ticks
            ]
        try:
            model, bound, report = _fit_two_space(projection, fit, val)
        except CalibrationError as exc:
            calibration[both] = {"status": "FAILED", "reason": exc.reason.value}
            continue
        calibration[both] = report
        scores = [model.projected(_energies(projection, row)) for row in ticks]
        mismatches = sum(
            score != model.expanded(row) for score, row in zip(scores, ticks)
        )
        equivalence[basis] = {
            "score_checks": len(ticks) + report["fit_and_validation_score_checks"],
            "score_mismatches": mismatches
            + report["fit_and_validation_score_mismatches"],
        }
        if report["status"] == "PASSED" and not equivalence[basis]["score_mismatches"]:
            flags[both] = [score > bound for score in scores]
    behavior_flags = {name: values[: len(behavior)] for name, values in flags.items()}
    shift_flags = {name: values[len(behavior) :] for name, values in flags.items()}
    report = {
        "seed": seed,
        "native_allow_count": len(cases),
        "calibration": calibration,
        "ambient_equivalence": equivalence,
        "models": {
            name: _summary(labels, cohorts, values, shift_flags[name])
            for name, values in behavior_flags.items()
        },
        "comparisons": _comparisons(labels, cohorts, behavior_flags),
        "paired_prediction_digest": _fingerprint(
            "independent-predictions/v1",
            {"case_ids": [case.case_id for case in cases], "flags": flags},
        ),
    }
    return report, labels, cohorts, behavior_flags, shift_flags


def run():
    schema = bench.feature_schema()
    runs, labels, cohorts, failures = [], [], [], []
    pooled = {name: [] for name in METHODS}
    shifts = {name: [] for name in METHODS}
    for seed in SEEDS:
        report, reference, groups, flags, shifted = _seed_run(schema, seed)
        runs.append(report)
        labels.extend(reference)
        cohorts.extend(groups)
        for name in METHODS:
            if name in flags:
                pooled[name].extend(flags[name])
                shifts[name].extend(shifted[name])
            else:
                failures.append(f"{seed}:{name}:METHOD_UNAVAILABLE")
        for basis, checks in report["ambient_equivalence"].items():
            if checks["score_mismatches"]:
                failures.append(f"{seed}:{basis}:AMBIENT_SCORE_MISMATCH")
    complete = {
        name: flags for name, flags in pooled.items() if len(flags) == len(labels)
    }
    functional = {
        "protocol": PROTOCOL,
        "protocol_commit": PROTOCOL_COMMIT,
        "generator": bench.PROTOCOL,
        "schema_id": schema.schema_id,
        "seeds": SEEDS,
        "status": "COMPLETE" if not failures else "INCOMPLETE",
        "failures": failures,
        "runs": runs,
        "pooled": {
            name: _summary(labels, cohorts, flags, shifts[name])
            for name, flags in complete.items()
        },
        "comparisons": _comparisons(labels, cohorts, complete),
        "rational_vs_sqrt2_disagreement": {
            region: bench._ratio(
                sum(
                    a != b
                    for a, b in zip(
                        complete[f"rational_{region}"], complete[f"sqrt2_{region}"]
                    )
                ),
                len(labels),
            )
            for region in ("perpendicular", "both")
            if f"rational_{region}" in complete and f"sqrt2_{region}" in complete
        },
    }
    return {
        "functional": functional,
        "functional_digest": _fingerprint("independent-validation/v1", functional),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="new JSON output path"
    )
    args = parser.parse_args(argv)
    result = run()
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, sort_keys=True, indent=2, allow_nan=False)
        output.write("\n")
    print(result["functional_digest"], result["functional"]["status"])
    return 0 if result["functional"]["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
