"""Matched local public-interface control comparison; no network or real funds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
from statistics import median
import tempfile
from time import perf_counter_ns
from typing import Any, Dict, List

from ailee.domains.wallet_governance import AsymmetricIntentApprover, WalletDenialReason
from scripts.phase5_control_fixtures import ControlFixture, NOW

ARCHITECTURES = ("phase5b_local", "phase5b_witness", "phase5c")
CASES = (
    "nominal",
    "intent_missing",
    "one_approval",
    "outside_limit",
    "intent_expired",
    "operator_hold",
    "witness_unavailable",
)
REPETITIONS = 10


def expected(architecture: str, case: str) -> bool:
    return case == "nominal" or (
        case == "witness_unavailable" and architecture == "phase5b_local"
    )


def run() -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    intent = [AsymmetricIntentApprover.generate(f"intent-{i}") for i in range(3)]
    recovery = [AsymmetricIntentApprover.generate(f"recovery-{i}") for i in range(3)]
    with tempfile.TemporaryDirectory(
        prefix="ailee-phase5d-local-control-"
    ) as directory:
        root = Path(directory)
        for trial in range(REPETITIONS):
            order = (
                ARCHITECTURES[trial % len(ARCHITECTURES) :]
                + ARCHITECTURES[: trial % len(ARCHITECTURES)]
            )
            for case in CASES:
                for architecture in order:
                    fixture = ControlFixture(
                        root / f"{trial}-{case}-{architecture}", intent, recovery
                    )
                    gov = fixture.create(
                        architecture,
                        max_spend_sats=50_000 if case == "outside_limit" else 1_000_000,
                    )
                    tx, auth = fixture.authorize(
                        epoch=1 if architecture == "phase5c" else None,
                        count=1 if case == "one_approval" else 2,
                        expired=case == "intent_expired",
                    )
                    if case == "operator_hold":
                        if not gov.simulator.record_governed_denial(
                            WalletDenialReason.ENVIRONMENT_COMPROMISED,
                            trigger_containment=True,
                            containment_reason="operator_hold",
                        ):
                            raise RuntimeError(
                                "Could not establish fixture operator hold"
                            )
                    if case == "witness_unavailable":
                        fixture.witness.unavailable = True
                    before = gov.status()
                    start = perf_counter_ns()
                    outcome = gov.evaluate(
                        tx,
                        None if case == "intent_missing" else auth,
                        current_time_ms=NOW,
                    )
                    elapsed_us = (perf_counter_ns() - start) / 1000
                    after = gov.status()
                    rows.append(
                        dict(
                            trial=trial,
                            case=case,
                            architecture=architecture,
                            expected=expected(architecture, case),
                            authorized=outcome.execution_authorized,
                            reason=outcome.reason.value,
                            elapsed_us=round(elapsed_us, 3),
                            ledger_unchanged_on_denial=(
                                None
                                if outcome.execution_authorized
                                else (
                                    after.last_tx_nonce == before.last_tx_nonce
                                    and after.rolling_spent_sats
                                    == before.rolling_spent_sats
                                )
                            ),
                        )
                    )
    metrics = {}
    for architecture in ARCHITECTURES:
        selected = [r for r in rows if r["architecture"] == architecture]
        times = {}
        for case in CASES:
            values = sorted(r["elapsed_us"] for r in selected if r["case"] == case)
            times[case] = {
                "median_us": round(median(values), 3),
                "p95_nearest_rank_us": values[-1],
            }
        metrics[architecture] = dict(
            conformance=sum(r["expected"] == r["authorized"] for r in selected),
            total=len(selected),
            nominal_authorized=sum(
                r["authorized"] for r in selected if r["case"] == "nominal"
            ),
            nominal_total=REPETITIONS,
            target_denied=sum(
                not r["authorized"] for r in selected if r["case"] != "nominal"
            ),
            target_denial_total=REPETITIONS * (len(CASES) - 1),
            denial_nonmutation_passed=sum(
                r["ledger_unchanged_on_denial"] is True for r in selected
            ),
            denial_nonmutation_total=sum(not r["authorized"] for r in selected),
            evaluation_latency=times,
        )
    by_key = {(r["trial"], r["case"], r["architecture"]): r for r in rows}
    parity = sum(
        by_key[(trial, case, "phase5b_witness")]["authorized"]
        == by_key[(trial, case, "phase5c")]["authorized"]
        for trial in range(REPETITIONS)
        for case in CASES
    )
    return dict(
        protocol="phase5d-matched-implementation/v1",
        python=platform.python_version(),
        machine=platform.machine(),
        system=platform.system(),
        repetitions=REPETITIONS,
        metrics=metrics,
        matched_witness_decision_parity={
            "matches": parity,
            "total": REPETITIONS * len(CASES),
        },
        rows=rows,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    return (
        0
        if all(
            m["conformance"] == m["total"]
            and m["denial_nonmutation_passed"] == m["denial_nonmutation_total"]
            for m in report["metrics"].values()
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
