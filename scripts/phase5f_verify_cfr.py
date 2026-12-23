"""Verify the v10.5.0 CFR-hardened Z3 transition model (F1-F8 safety + liveness)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from typing import Dict, Optional

MODEL = (
    Path(__file__).resolve().parents[1] / "verification" / "phase5f_cfr_hardened.smt2"
)
OBLIGATIONS = (
    "initiation",
    "inductive_invariant",
    "f1_f2_classical_break_plus_rogue_pq_cannot_execute",
    "f1_classical_recovery_cannot_clear_or_remediate",
    "f5_unbundled_hybrid_cannot_execute",
    "f6_unbound_inputs_or_bad_clock_cannot_execute",
    "f8_remediation_never_clears_containment",
    "f8_ordinary_recovery_blocked_under_T",
    "monotone_state_seq_epochs_time_spend",
)
LIVENESS_CHECKS = (
    "hardened_nominal_execution_reachable",
    "single_witness_fault_tolerated",
    "f8_two_phase_remediation_clears_T_preserving_K",
    "f8_phase2_recovery_reachable_after_remediation",
)


def find_z3() -> Optional[str]:
    for candidate in (shutil.which("z3"), "/opt/homebrew/bin/z3", "/usr/local/bin/z3"):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def run_verification() -> dict:
    z3_bin = find_z3()
    if z3_bin is None:
        raise RuntimeError("z3 binary not found")
    solver = subprocess.run(
        [z3_bin, "-version"], capture_output=True, text=True, check=True, timeout=10
    )
    result = subprocess.run(
        [z3_bin, "-smt2", str(MODEL)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(lines) != 2 * (len(OBLIGATIONS) + len(LIVENESS_CHECKS)):
        raise RuntimeError(
            f"Unexpected Z3 output line count {len(lines)}: {result.stdout}"
        )
    checks = dict(zip(lines[::2], lines[1::2]))
    expected = {name: "unsat" for name in OBLIGATIONS}
    expected.update({name: "sat" for name in LIVENESS_CHECKS})
    return {
        "protocol": "phase5f-cfr-hardened-inductive-safety-liveness/v1",
        "solver": solver.stdout.strip(),
        "scope": "hardened symbolic transition model with C_c/PQ split, key pinning, hybrid/UTXO/clock binding, and two-phase remediation",
        "checks": checks,
        "all_expected": checks == expected,
        "safety_obligations_discharged": sum(
            checks.get(n) == "unsat" for n in OBLIGATIONS
        ),
        "safety_obligations_total": len(OBLIGATIONS),
        "liveness_checks_satisfiable": sum(
            checks.get(n) == "sat" for n in LIVENESS_CHECKS
        ),
        "liveness_checks_total": len(LIVENESS_CHECKS),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_verification()
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["all_expected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
