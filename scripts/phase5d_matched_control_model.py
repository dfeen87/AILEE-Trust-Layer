"""Declarative, offline Phase 5D matched-control comparison.

There are no transactions, executable attack cases, keys or network calls.
Architecture labels denote bounded control assumptions only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ailee.domains.wallet_governance import evaluate_execution_invariant


@dataclass(frozen=True)
class Observation:
    name: str
    group: str
    expected: Tuple[bool, bool, bool, bool]
    credential_verified: bool = True
    intent_present: bool = True
    approvals: int = 3
    policy_satisfied: bool = True
    fresh_evidence: bool = True
    contained: bool = False
    primary_commit_ready: bool = True
    witness_commit_ready: bool = True


ARCHITECTURES = (
    "single_approval_local",
    "threshold_2of3_local",
    "threshold_2of3_with_witness",
    "phase5c_model",
)

ALLOW_ALL = (True, True, True, True)
DENY_ALL = (False, False, False, False)
OBSERVATIONS = (
    Observation("fully_ready_three_approvals", "nominal", ALLOW_ALL),
    Observation("fully_ready_two_approvals", "nominal", ALLOW_ALL, approvals=2),
    Observation(
        "credential_unverified", "control", DENY_ALL, credential_verified=False
    ),
    Observation("intent_unavailable", "control", DENY_ALL, intent_present=False),
    Observation("no_approval_present", "control", DENY_ALL, approvals=0),
    Observation(
        "permission_not_satisfied", "control", DENY_ALL, policy_satisfied=False
    ),
    Observation("freshness_not_established", "control", DENY_ALL, fresh_evidence=False),
    Observation("operator_hold", "control", DENY_ALL, contained=True),
    Observation(
        "primary_commit_unavailable", "control", DENY_ALL, primary_commit_ready=False
    ),
    Observation(
        "one_approval_available", "degraded", (True, False, False, False), approvals=1
    ),
    Observation(
        "witness_unavailable",
        "degraded",
        (True, True, False, False),
        witness_commit_ready=False,
    ),
    Observation(
        "one_approval_and_witness_unavailable",
        "degraded",
        (True, False, False, False),
        approvals=1,
        witness_commit_ready=False,
    ),
)


def _reference(obs: Observation, quorum: int, witness_required: bool) -> bool:
    return (
        obs.credential_verified
        and obs.intent_present
        and obs.approvals >= quorum
        and obs.policy_satisfied
        and obs.fresh_evidence
        and not obs.contained
        and obs.primary_commit_ready
        and (not witness_required or obs.witness_commit_ready)
    )


def _phase5c(obs: Observation) -> bool:
    invariant = evaluate_execution_invariant(
        c_crypto_valid=obs.credential_verified,
        i_intent_authenticated=obs.intent_present and obs.approvals >= 2,
        p_permissions_valid=obs.policy_satisfied,
        f_freshness_continuity_valid=obs.fresh_evidence,
        k_containment_active=obs.contained,
    )
    return (
        invariant.execution_permitted
        and obs.primary_commit_ready
        and obs.witness_commit_ready
    )


def evaluate() -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for obs in OBSERVATIONS:
        decisions = (
            _reference(obs, 1, False),
            _reference(obs, 2, False),
            _reference(obs, 2, True),
            _phase5c(obs),
        )
        rows.append(
            {
                "observation": obs.name,
                "group": obs.group,
                "expected": dict(zip(ARCHITECTURES, obs.expected)),
                "authorized": dict(zip(ARCHITECTURES, decisions)),
            }
        )
    nominal = [r for r in rows if r["group"] == "nominal"]
    degraded = [r for r in rows if r["group"] == "degraded"]
    target_denied = [r for r in rows if not r["expected"]["phase5c_model"]]
    metrics = {}
    for name in ARCHITECTURES:
        metrics[name] = {
            "configured_control_matches": sum(
                r["authorized"][name] == r["expected"][name] for r in rows
            ),
            "configured_control_total": len(rows),
            "target_denial_matches": sum(
                not r["authorized"][name] for r in target_denied
            ),
            "target_denial_total": len(target_denied),
            "nominal_authorized": sum(r["authorized"][name] for r in nominal),
            "nominal_total": len(nominal),
            "degraded_authorized": sum(r["authorized"][name] for r in degraded),
            "degraded_total": len(degraded),
        }
    matched = sum(
        r["authorized"]["phase5c_model"]
        == r["authorized"]["threshold_2of3_with_witness"]
        for r in rows
    )
    return {
        "protocol": "phase5d-matched-control-model/v1",
        "scope": "declarative synthetic observations; decision abstraction, not deployed wallets",
        "rows": rows,
        "metrics": metrics,
        "matched_control_agreement": {"matches": matched, "total": len(rows)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate()
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(
        json.dumps(
            {
                "metrics": report["metrics"],
                "matched_control_agreement": report["matched_control_agreement"],
            },
            indent=2,
        )
    )
    return (
        0
        if all(
            m["configured_control_matches"] == m["configured_control_total"]
            for m in report["metrics"].values()
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
