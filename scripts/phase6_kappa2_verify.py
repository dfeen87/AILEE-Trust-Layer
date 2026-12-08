"""Verify the Phase 6 kappa >= 2 multi-domain Z3 transition model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from typing import Dict, Optional

MODEL = (
    Path(__file__).resolve().parents[1] / "verification" / "phase6_kappa2_multidomain.smt2"
)
UNSAT_OBLIGATIONS = (
    "kappa2_comp_a_alone_cannot_execute_unauthorized",
    "kappa2_comp_b_alone_cannot_execute_unauthorized",
    "kappa2_comp_r_alone_cannot_execute_or_rotate",
    "kappa2_single_witness_compromise_cannot_rollback_or_exec",
    "kappa2_remediation_under_host_wipe_preserves_watermarks",
)
SAT_CHECKS = (
    "kappa2_liveness_under_one_witness_outage",
    "kappa2_exact_bound_two_domains_can_collude",
)


def find_z3() -> Optional[str]:
    for candidate in (shutil.which("z3"), "/opt/homebrew/bin/z3", "/usr/local/bin/z3"):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def run_verification() -> Dict[str, object]:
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
    expected_count = 2 * (len(UNSAT_OBLIGATIONS) + len(SAT_CHECKS))
    if len(lines) != expected_count:
        raise RuntimeError(
            f"Unexpected Z3 output line count {len(lines)}: {result.stdout}"
        )
    checks = dict(zip(lines[::2], lines[1::2]))
    expected = {name: "unsat" for name in UNSAT_OBLIGATIONS}
    expected.update({name: "sat" for name in SAT_CHECKS})
    all_passed = all(checks.get(k) == v for k, v in expected.items())
    return {
        "protocol": "phase6-kappa2-multidomain-inductive-safety-liveness/v1",
        "solver": solver.stdout.strip(),
        "model_path": str(MODEL.relative_to(Path(__file__).resolve().parents[1])),
        "all_passed": all_passed,
        "safety_unsat_count": sum(1 for name in UNSAT_OBLIGATIONS if checks.get(name) == "unsat"),
        "safety_total": len(UNSAT_OBLIGATIONS),
        "liveness_sat_count": sum(1 for name in SAT_CHECKS if checks.get(name) == "sat"),
        "liveness_total": len(SAT_CHECKS),
        "checks": checks,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 6 kappa=2 Z3 model")
    parser.add_argument("--json-out")
    args = parser.parse_args(argv)
    report = run_verification()
    rendered = json.dumps(report, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
