"""Verify Section 6 deployment-gate hypergraph cuts and Z3 infrastructure model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from typing import Dict, Optional

from scripts import phase6_hypergraph_cut


MODEL = (
    Path(__file__).resolve().parents[1] / "verification" / "phase6_deploy_architecture.smt2"
)
UNSAT_OBLIGATIONS = (
    "deploy_single_infra_fault_cannot_unauth_exec_or_rotate",
    "deploy_single_infra_fault_preserves_watermarks",
    "deploy_dual_host_fault_blocked_from_raw_l1_key_extraction",
)
SAT_CHECKS = (
    "deploy_liveness_under_one_witness_host_fault",
    "deploy_exact_bound_two_hosts_can_collude",
    "deploy_without_hsm_dual_host_extracts_l1_keys",
    "deploy_collapse_shared_cloud_iam_cut_1",
    "deploy_collapse_shared_supply_chain_cut_1",
    "deploy_collapse_shared_admin_cut_1",
    "deploy_collapse_shared_hsm_vendor_cut_1",
)


def find_z3() -> Optional[str]:
    for candidate in (
        shutil.which("z3"),
        "/opt/homebrew/bin/z3",
        "/usr/local/bin/z3",
        "/usr/bin/z3",
    ):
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
    smt_passed = all(checks.get(k) == v for k, v in expected.items())

    hypergraph = phase6_hypergraph_cut.run_deployment_analysis()
    all_passed = bool(smt_passed and hypergraph["all_expected_cuts_matched"])

    return {
        "protocol": "phase6-deployment-architecture-modeled/v1",
        "scope": "modeled under stated physical host, HSM/TEE custody, and administrative separation axioms; production realization remains external",
        "solver": solver.stdout.strip(),
        "model_path": str(MODEL.relative_to(Path(__file__).resolve().parents[1])),
        "all_passed": all_passed,
        "smt_passed": smt_passed,
        "safety_unsat_count": sum(1 for name in UNSAT_OBLIGATIONS if checks.get(name) == "unsat"),
        "safety_total": len(UNSAT_OBLIGATIONS),
        "witness_sat_count": sum(1 for name in SAT_CHECKS if checks.get(name) == "sat"),
        "witness_total": len(SAT_CHECKS),
        "checks": checks,
        "hypergraph_deployment": hypergraph,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    report = run_verification()
    rendered = json.dumps(report, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
