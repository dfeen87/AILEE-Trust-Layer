"""Reproducible verification runner for Phase 6 Equation (10) formal correction."""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple


ORIG_SMT = Path("verification/phase6_kappa2_multidomain.smt2")
CORR_SMT = Path("verification/phase6_kappa2_multidomain_v2_corrected.smt2")
DEPLOY_SMT = Path("verification/phase6_deploy_architecture.smt2")

BAD_OUTCOMES: Tuple[Tuple[str, List[str]], ...] = (
    ("unauth_exec", ["(not user_consents_tx)", "Executed"]),
    ("unauth_rotate", ["(not user_consents_rotate)", "PolicyRotated"]),
    ("unauth_remediate", ["(not user_consents_remediate)", "Remediated"]),
    ("watermark_nonce_regress", ["(= txn_nonce 7)", "(= spent 500000)", "(< Xn_next 7)"]),
    ("watermark_spent_regress", ["(= txn_nonce 7)", "(= spent 500000)", "(< spent_next 500000)"]),
)


def _run_z3(smt_input: str) -> str:
    proc = subprocess.run(
        ["z3", "-smt2", "-in"],
        input=smt_input,
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    return proc.stdout.strip()


def _parse_echo_checks(smt_file: Path) -> Dict[str, str]:
    proc = subprocess.run(
        ["z3", "-smt2", str(smt_file)],
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return dict(zip(lines[::2], lines[1::2]))


def _run_10x5_matrix(core_smt: str) -> Tuple[List[Dict[str, Any]], int, int, List[Dict[str, Any]]]:
    matrix: List[Dict[str, Any]] = []
    unsat_count = 0
    sat_count = 0
    counterexamples: List[Dict[str, Any]] = []

    for ca, cb, cr in itertools.product([False, True], repeat=3):
        for cw in range(4):
            if (int(ca) + int(cb) + int(cr) + int(cw >= 2)) <= 1:
                flags = [
                    "Comp_A" if ca else "(not Comp_A)",
                    "Comp_B" if cb else "(not Comp_B)",
                    "Comp_R" if cr else "(not Comp_R)",
                    f"(= Comp_W_cnt {cw})",
                ]
                outcomes_res: Dict[str, str] = {}
                for bname, bcond in BAD_OUTCOMES:
                    smt = (
                        core_smt
                        + "\n(push)\n"
                        + "\n".join(f"(assert {a})" for a in flags + bcond)
                        + "\n(check-sat)\n(pop)\n"
                    )
                    ans = _run_z3(smt).splitlines()[-1]
                    outcomes_res[bname] = ans
                    if ans == "unsat":
                        unsat_count += 1
                    elif ans == "sat":
                        sat_count += 1
                        model_out = _run_z3(
                            core_smt
                            + "\n(push)\n"
                            + "\n".join(f"(assert {a})" for a in flags + bcond)
                            + "\n(check-sat)\n(get-model)\n(pop)\n"
                        )
                        counterexamples.append(
                            {
                                "Comp_A": ca,
                                "Comp_B": cb,
                                "Comp_R": cr,
                                "Comp_W_cnt": cw,
                                "outcome": bname,
                                "z3_model": model_out,
                            }
                        )
                matrix.append(
                    {
                        "Comp_A": ca,
                        "Comp_B": cb,
                        "Comp_R": cr,
                        "Comp_W_cnt": cw,
                        "outcomes": outcomes_res,
                    }
                )
    return matrix, unsat_count, sat_count, counterexamples


def _run_non_vacuity_and_liveness(corr_core: str) -> Dict[str, Any]:
    # 1. Every admissible single-domain fault configuration must itself be satisfiable
    fault_nonvac: List[Dict[str, Any]] = []
    for ca, cb, cr in itertools.product([False, True], repeat=3):
        for cw in range(4):
            if (int(ca) + int(cb) + int(cr) + int(cw >= 2)) <= 1:
                flags = [
                    "Comp_A" if ca else "(not Comp_A)",
                    "Comp_B" if cb else "(not Comp_B)",
                    "Comp_R" if cr else "(not Comp_R)",
                    f"(= Comp_W_cnt {cw})",
                ]
                ans = _run_z3(corr_core + "\n(push)\n" + "\n".join(f"(assert {f})" for f in flags) + "\n(check-sat)\n(pop)\n")
                fault_nonvac.append(
                    {"Comp_A": ca, "Comp_B": cb, "Comp_R": cr, "Comp_W_cnt": cw, "satisfiable": ans == "sat"}
                )

    # 2. Authorized operations, witness outage liveness, and dual-domain collusion bounds
    named_probes = [
        ("auth_nominal_exec", ["(not Comp_A)", "(not Comp_B)", "(not Comp_R)", "(= Comp_W_cnt 0)", "(= healthy_W_cnt 2)", "(not K)", "(not T)", "user_consents_tx", "(> amount 0)", "Executed"]),
        ("auth_policy_rotation", ["(not Comp_A)", "(not Comp_B)", "(not Comp_R)", "(= Comp_W_cnt 0)", "(= healthy_W_cnt 2)", "(not T)", "user_consents_rotate", "PolicyRotated"]),
        ("auth_remediation", ["Comp_A", "(not Comp_B)", "(not Comp_R)", "(= Comp_W_cnt 1)", "(= healthy_W_cnt 2)", "T", "user_consents_remediate", "Remediated"]),
        ("witness_1_outage_liveness", ["(not Comp_A)", "(not Comp_B)", "(not Comp_R)", "(= Comp_W_cnt 0)", "(= healthy_W_cnt 2)", "(not K)", "(not T)", "user_consents_tx", "(> amount 0)", "Executed"]),
        ("witness_1_compromised_auth_exec", ["(not Comp_A)", "(not Comp_B)", "(not Comp_R)", "(= Comp_W_cnt 1)", "(= healthy_W_cnt 2)", "(not K)", "(not T)", "user_consents_tx", "(> amount 0)", "Executed"]),
        ("dual_comp_ab_unauth_exec", ["Comp_A", "Comp_B", "(not Comp_R)", "(= Comp_W_cnt 0)", "(= healthy_W_cnt 2)", "(not user_consents_tx)", "Executed"]),
        ("dual_comp_rb_unauth_rotate", ["(not Comp_A)", "Comp_B", "Comp_R", "(= Comp_W_cnt 0)", "(= healthy_W_cnt 2)", "(not user_consents_rotate)", "PolicyRotated"]),
        ("dual_comp_rb_unauth_remediate", ["(not Comp_A)", "Comp_B", "Comp_R", "(= Comp_W_cnt 0)", "(= healthy_W_cnt 2)", "(not user_consents_remediate)", "Remediated"]),
        ("dual_comp_ar_still_blocked_rotate", ["Comp_A", "(not Comp_B)", "Comp_R", "(= Comp_W_cnt 0)", "(= healthy_W_cnt 2)", "(not user_consents_rotate)", "PolicyRotated"]),
    ]
    probe_results: Dict[str, str] = {}
    for pname, asserts in named_probes:
        smt = corr_core + "\n(push)\n" + "\n".join(f"(assert {a})" for a in asserts) + "\n(check-sat)\n(pop)\n"
        probe_results[pname] = _run_z3(smt).splitlines()[-1]

    return {
        "all_10_fault_configs_satisfiable": all(x["satisfiable"] for x in fault_nonvac),
        "fault_config_non_vacuity": fault_nonvac,
        "liveness_and_bound_probes": probe_results,
    }


def _source_revision() -> Tuple[Optional[str], str]:
    """Record checkout provenance, including source-only offline containers."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            capture_output=True,
            check=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        proc = None
    if proc is not None and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", proc.stdout.strip()):
        return proc.stdout.strip(), "git"
    # The container build may explicitly supply the checked-out source revision.
    # This is declared provenance, not an independently verified Git checkout.
    declared = os.environ.get("AILEE_SOURCE_COMMIT", "").strip()
    if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", declared):
        return declared, "declared_build_revision"
    return None, "unavailable"


def run_formal_correction_verification() -> Dict[str, Any]:
    z3_ver = subprocess.run(["z3", "-version"], text=True, capture_output=True, check=True).stdout.strip()
    git_head, git_head_source = _source_revision()

    orig_core = ORIG_SMT.read_text(encoding="utf-8").split("; Check 1:")[0]
    corr_core = CORR_SMT.read_text(encoding="utf-8").split("; Check 1 (UNSAT):")[0]
    dep_core = DEPLOY_SMT.read_text(encoding="utf-8").split("; Check 1")[0]

    orig_matrix, orig_unsat, orig_sat, orig_cex = _run_10x5_matrix(orig_core)
    corr_matrix, corr_unsat, corr_sat, corr_cex = _run_10x5_matrix(corr_core)

    orig_named = _parse_echo_checks(ORIG_SMT)
    corr_named = _parse_echo_checks(CORR_SMT)
    deploy_named = _parse_echo_checks(DEPLOY_SMT)

    # Cross-check v10.7.0 deploy_architecture on single_infra_fault and W_cnt=2
    deploy_cross = {}
    for bname, bcond in BAD_OUTCOMES + (("l1_unauth_direct_spend", ["(not user_consents_tx)", "L1_unauth_direct_spend"]),):
        smt = (
            dep_core
            + "\n(push)\n(assert hsm_enforced_A)\n(assert hsm_enforced_B)\n(assert hsm_enforced_R)\n"
            + "(assert (= common_mode_faults 0))\n(assert (<= isolated_root_faults 1))\n"
            + "\n".join(f"(assert {a})" for a in bcond)
            + "\n(check-sat)\n(pop)\n"
        )
        deploy_cross[bname] = _run_z3(smt).splitlines()[-1]

    non_vacuity = _run_non_vacuity_and_liveness(corr_core)

    return {
        "protocol": "phase6-formal-correction-verification/v1",
        "environment": {
            "os": platform.platform(),
            "python_version": sys.version.split()[0],
            "z3_version": z3_ver,
            "git_head": git_head,
            "git_head_source": git_head_source,
        },
        "original_spec": {
            "path": str(ORIG_SMT),
            "named_checks": orig_named,
            "matrix_unsat_count": orig_unsat,
            "matrix_sat_count": orig_sat,
            "counterexamples": orig_cex,
            "matrix": orig_matrix,
        },
        "corrected_spec": {
            "path": str(CORR_SMT),
            "named_checks": corr_named,
            "matrix_unsat_count": corr_unsat,
            "matrix_sat_count": corr_sat,
            "counterexamples": corr_cex,
            "matrix": corr_matrix,
            "non_vacuity_and_liveness": non_vacuity,
        },
        "deployment_gate_crosscheck": {
            "path": str(DEPLOY_SMT),
            "named_checks": deploy_named,
            "single_infra_fault_cross_checks": deploy_cross,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 6 formal specification correction.")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("benchmarks/phase6_formal_correction_results.json"),
    )
    args = parser.parse_args()
    report = run_formal_correction_verification()
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.json_out}: "
        f"orig=({report['original_spec']['matrix_unsat_count']} unsat, {report['original_spec']['matrix_sat_count']} sat), "
        f"corrected=({report['corrected_spec']['matrix_unsat_count']} unsat, {report['corrected_spec']['matrix_sat_count']} sat)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
