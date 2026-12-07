"""Run the local Phase 5E abstract safety proof using the installed Z3 CLI."""

import argparse
import json
from pathlib import Path
import subprocess

MODEL = (
    Path(__file__).resolve().parents[1] / "verification" / "phase5e_containment.smt2"
)
OBLIGATIONS = (
    "initiation",
    "inductive_state_invariant",
    "authorization_requires_all_controls_and_commit",
    "denial_preserves_spend_and_transaction_nonce",
    "containment_blocks_execution",
    "containment_persists_without_recovery",
    "recovery_requires_independent_bound_quorum_and_commit",
    "trusted_state_loss_cannot_clear_via_ordinary_recovery",
    "failed_commit_fails_closed",
    "healthy_restart_preserves_state",
    "untrusted_restart_contained",
    "monotone_sequences_epochs_nonces_spend",
    "policy_transition_cannot_release_containment",
    "policy_epoch_advances_only_on_authorized_commit",
    "advisory_noninterference_by_model_construction",
)
NONVACUITY = (
    "nominal_execution_reachable",
    "operator_hold_reachable",
    "ordinary_recovery_reachable",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    solver = subprocess.run(
        ["z3", "-version"], capture_output=True, text=True, check=True, timeout=10
    )
    result = subprocess.run(
        ["z3", "-smt2", str(MODEL)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(lines) != 2 * (len(OBLIGATIONS) + len(NONVACUITY)):
        raise RuntimeError("Unexpected model-checker output")
    checks = dict(zip(lines[::2], lines[1::2]))
    expected = {name: "unsat" for name in OBLIGATIONS}
    expected.update({name: "sat" for name in NONVACUITY})
    report = {
        "protocol": "phase5e-abstract-inductive-safety/v1",
        "solver": solver.stdout.strip(),
        "scope": "symbolic abstract state-transition relation; not implementation equivalence",
        "checks": checks,
        "all_expected": checks == expected,
        "safety_obligations_discharged": sum(
            checks.get(n) == "unsat" for n in OBLIGATIONS
        ),
        "safety_obligations_total": len(OBLIGATIONS),
        "nonvacuity_checks_satisfiable": sum(
            checks.get(n) == "sat" for n in NONVACUITY
        ),
        "nonvacuity_checks_total": len(NONVACUITY),
    }
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["all_expected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
