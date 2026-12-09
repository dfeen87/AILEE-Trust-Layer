"""Phase III independent oracle, adversarial edge-case audit, and manuscript/Eq(10) verification."""

from __future__ import annotations

import itertools
import statistics
import subprocess
import time
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .canonical import (
    OptimalityCertificate,
    validate_hitting_set_semantics,
    verify_certificate,
)
from .models import (
    AndGate,
    GateExpr,
    NotGate,
    OrGate,
    ThresholdGate,
    TrustSystemModel,
    VarGate,
)
from .runner_phase2 import _from_phase6_spec
from .solvers_phase2 import (
    MILPOptimizerSolver,
    MultiOrderingBDDSolver,
    OptimizedHittingSetSolver,
    SMTZ3Solver,
    StrictAILEEHypergraphSolver,
)


# ---------------------------------------------------------------------------
# 1. Separately Derived Independent Exhaustive Oracle (Bitmask Truth Table)
# ---------------------------------------------------------------------------

# int.bit_count was introduced in Python 3.10; retain exact popcount on 3.9.
_popcount = getattr(int, "bit_count", lambda value: bin(value).count("1"))


class IndependentExhaustiveOracle:
    """Separately derived exhaustive truth-table oracle over 2^n bitmasks.

    Does not share AST traversal or solver optimization logic with `solvers.py`
    or `solvers_phase2.py`; compiles GateExpr to a pure-Python closure and sweeps
    all bitmasks 0 .. (1 << n) - 1 for bounded n <= 18.
    """

    @staticmethod
    def _compile_closure(expr: GateExpr, idx: Dict[str, int]):
        if isinstance(expr, VarGate):
            bit = 1 << idx[expr.name]
            return lambda mask: bool(mask & bit)
        if isinstance(expr, NotGate):
            fn = IndependentExhaustiveOracle._compile_closure(expr.child, idx)
            return lambda mask: not fn(mask)
        if isinstance(expr, OrGate):
            fns = [IndependentExhaustiveOracle._compile_closure(c, idx) for c in expr.children]
            return lambda mask: any(f(mask) for f in fns)
        if isinstance(expr, AndGate):
            fns = [IndependentExhaustiveOracle._compile_closure(c, idx) for c in expr.children]
            return lambda mask: all(f(mask) for f in fns)
        if isinstance(expr, ThresholdGate):
            fns = [IndependentExhaustiveOracle._compile_closure(c, idx) for c in expr.children]
            k = expr.k
            return lambda mask: sum(1 for f in fns if f(mask)) >= k
        raise TypeError(f"Unsupported gate: {type(expr)}")

    @classmethod
    def analyze(cls, model: TrustSystemModel, max_n: int = 18) -> Dict[str, Any]:
        top = model.build_top_event()
        vars_sorted = sorted(set(model.roots) | set(top.variables()))
        n = len(vars_sorted)
        if n > max_n:
            return {"supported": False, "reason": f"n={n} > max_n={max_n}"}

        idx = {v: i for i, v in enumerate(vars_sorted)}
        fn = cls._compile_closure(top, idx)

        sat_masks: List[int] = []
        min_w: Optional[int] = None
        min_assignments: List[Tuple[str, ...]] = []
        for mask in range(1 << n):
            if fn(mask):
                sat_masks.append(mask)
                w = _popcount(mask)
                assignment = tuple(vars_sorted[i] for i in range(n) if (mask & (1 << i)))
                if min_w is None or w < min_w:
                    min_w = w
                    min_assignments = [assignment]
                elif w == min_w:
                    min_assignments.append(assignment)

        # Verify existence at min_w and non-existence < min_w
        exists_at_k = False
        none_below_k = True
        if min_w is not None:
            exists_at_k = any(_popcount(m) == min_w for m in sat_masks)
            none_below_k = not any(_popcount(m) < min_w for m in sat_masks)

        # Compute inclusion-minimal positive subsets (for monotone models, exact MCS)
        inclusion_minimal: List[Tuple[str, ...]] = []
        if top.is_monotone():
            sat_sorted = sorted(sat_masks, key=lambda m: (_popcount(m), m))
            minimal_masks: List[int] = []
            for m in sat_sorted:
                if not any((mm & m) == mm for mm in minimal_masks):
                    minimal_masks.append(m)
            inclusion_minimal = [
                tuple(vars_sorted[i] for i in range(n) if (mm & (1 << i)))
                for mm in minimal_masks
            ]

        return {
            "supported": True,
            "n_vars": n,
            "is_monotone": top.is_monotone(),
            "satisfiable": bool(sat_masks),
            "kappa": min_w,
            "exists_at_kappa": exists_at_k,
            "none_below_kappa": none_below_k,
            "min_satisfying_count": len(min_assignments),
            "min_assignments_sample": min_assignments[:10],
            "inclusion_minimal_count": len(inclusion_minimal) if top.is_monotone() else None,
            "inclusion_minimal_cuts": inclusion_minimal if top.is_monotone() else None,
        }


# ---------------------------------------------------------------------------
# 2. Adversarial Edge-Case & Certificate Circularity Audit
# ---------------------------------------------------------------------------

def audit_edge_cases_and_certificates() -> Dict[str, Any]:
    """Challenge every solver and `verify_certificate` with degenerate/adversarial inputs."""
    cases = [
        ("empty_model", TrustSystemModel(
            name="empty_model", components=(), roots=(), dependencies_by_component={}, bad_sets=()
        )),
        ("tautological_k0", TrustSystemModel(
            name="tautological_k0", components=("c0",), roots=("r0",),
            dependencies_by_component={"c0": frozenset({"r0"})},
            bad_sets=(("b0", frozenset({"c0"})),),
            top_event_override=OrGate((VarGate("r0"), NotGate(VarGate("r0")))),
        )),
        ("unsatisfiable_bot", TrustSystemModel(
            name="unsatisfiable_bot", components=("c0",), roots=("r0",),
            dependencies_by_component={"c0": frozenset({"r0"})},
            bad_sets=(("b0", frozenset({"c0"})),),
            top_event_override=AndGate((VarGate("r0"), NotGate(VarGate("r0")))),
        )),
        ("empty_bad_sets", TrustSystemModel(
            name="empty_bad_sets", components=("c0",), roots=("r0",),
            dependencies_by_component={"c0": frozenset({"r0"})},
            bad_sets=(),
        )),
        ("empty_mset", TrustSystemModel(
            name="empty_mset", components=("c0",), roots=("r0",),
            dependencies_by_component={"c0": frozenset({"r0"})},
            bad_sets=(("empty", frozenset()),),
        )),
        ("unknown_comp_in_mset", TrustSystemModel(
            name="unknown_comp_in_mset", components=("c0",), roots=("r0",),
            dependencies_by_component={"c0": frozenset({"r0"})},
            bad_sets=(("bad", frozenset({"c_missing"})),),
        )),
        ("disconnected_unused_root", TrustSystemModel(
            name="disconnected_unused_root", components=("c0", "c1"), roots=("r0", "r_unused"),
            dependencies_by_component={"c0": frozenset({"r0"}), "c1": frozenset({"r0"})},
            bad_sets=(("b0", frozenset({"c0"})),),
        )),
        ("threshold_k0", TrustSystemModel(
            name="threshold_k0", components=("c0",), roots=("r0", "r1"),
            dependencies_by_component={"c0": frozenset({"r0", "r1"})},
            bad_sets=(("b0", frozenset({"c0"})),),
            top_event_override=ThresholdGate(0, (VarGate("r0"), VarGate("r1"))),
        )),
        ("threshold_k_gt_n", TrustSystemModel(
            name="threshold_k_gt_n", components=("c0",), roots=("r0", "r1"),
            dependencies_by_component={"c0": frozenset({"r0", "r1"})},
            bad_sets=(("b0", frozenset({"c0"})),),
            top_event_override=ThresholdGate(3, (VarGate("r0"), VarGate("r1"))),
        )),
    ]

    solvers = [
        StrictAILEEHypergraphSolver(),
        OptimizedHittingSetSolver(),
        MultiOrderingBDDSolver(),
        SMTZ3Solver(),
        MILPOptimizerSolver(),
    ]

    case_results: List[Dict[str, Any]] = []
    for cname, m in cases:
        try:
            oracle_res = IndependentExhaustiveOracle.analyze(m)
            oracle_kappa = oracle_res["kappa"]
        except Exception as exc:
            oracle_res = {"supported": False, "kappa": None, "error": f"{type(exc).__name__}: {exc}"}
            oracle_kappa = None
        s_out: Dict[str, Any] = {}
        for s in solvers:
            try:
                r = s.solve_min_cut(m, timeout_s=3.0)
                s_out[s.name] = {
                    "crashed": False,
                    "supported": r.supported,
                    "kappa": r.kappa,
                    "matches_oracle": (r.kappa == oracle_kappa) if (r.supported and oracle_res.get("supported", True)) else None,
                    "cert_valid": r.certificate.certificate_valid if r.certificate else None,
                    "independently_verified": r.certificate.independently_verified if r.certificate else None,
                }
            except Exception as exc:
                s_out[s.name] = {"crashed": True, "error": f"{type(exc).__name__}: {exc}"}
        case_results.append({
            "case": cname,
            "oracle_kappa": oracle_kappa,
            "semantic_valid_hitting_set": validate_hitting_set_semantics(m).is_valid_hitting_set,
            "solvers": s_out,
        })

    # Explicitly test certificate anti-circularity on a forged suboptimal witness (k=2 when true k=1)
    m_test = TrustSystemModel(
        name="forged_cert_probe",
        components=("c0", "c1"),
        roots=("r_shared", "r1"),
        dependencies_by_component={"c0": frozenset({"r_shared"}), "c1": frozenset({"r_shared", "r1"})},
        bad_sets=(("b", frozenset({"c0", "c1"})),),
    )
    forged_cert = OptimalityCertificate(
        model_name="forged_cert_probe",
        solver_name="buggy_solver",
        kappa=2,
        witness_assignment=("r_shared", "r1"),
        witness_satisfies_top_event=True,
        lower_bound_verified=True,  # lied!
        lower_bound_method="self_reported",
    )
    # Without verify_lb_independently, self-reported LB passes; WITH verify_lb_independently, caught!
    forged_accepted_shallow = verify_certificate(m_test, forged_cert, verify_lb_independently=False)
    forged_rejected_independent = not verify_certificate(m_test, forged_cert, verify_lb_independently=True)

    # Bad root witness (non-existent root)
    bogus_root_cert = OptimalityCertificate(
        model_name="forged_cert_probe",
        solver_name="buggy_solver",
        kappa=1,
        witness_assignment=("r_nonexistent",),
        witness_satisfies_top_event=True,
        lower_bound_verified=True,
        lower_bound_method="self_reported",
    )
    bogus_root_rejected = not verify_certificate(m_test, bogus_root_cert, verify_lb_independently=True)

    return {
        "edge_cases": case_results,
        "certificate_audit": {
            "forged_suboptimal_accepted_without_independent_lb": forged_accepted_shallow,
            "forged_suboptimal_rejected_with_independent_lb": forged_rejected_independent,
            "bogus_root_rejected": bogus_root_rejected,
        },
    }


# ---------------------------------------------------------------------------
# 3. Original Manuscript & Equation (10) Audit
# ---------------------------------------------------------------------------

def audit_manuscript_and_eq10() -> Dict[str, Any]:
    """Audit v10.6.1/v10.7.0 topologies, timings, cut enumeration, and Equation (10)."""
    from scripts import phase6_hypergraph_cut

    # 3a. Audit all 10 topologies: Definition 1 validity, min-cuts vs all inclusion-minimal cuts, and 50-repeat timings
    specs = list(phase6_hypergraph_cut.build_reference_topologies()) + list(
        phase6_hypergraph_cut.build_deployment_gate_topologies()
    )
    topo_audits: List[Dict[str, Any]] = []
    for spec in specs:
        m = _from_phase6_spec(spec)
        val = validate_hitting_set_semantics(m)
        oracle = IndependentExhaustiveOracle.analyze(m, max_n=18)
        orig_out = phase6_hypergraph_cut.solve_topology_cut(spec)

        # Repeated timings of original solver (50 iterations)
        times_ms: List[float] = []
        for _ in range(50):
            t0 = time.perf_counter()
            phase6_hypergraph_cut.solve_topology_cut(spec)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        times_ms.sort()

        topo_audits.append({
            "name": spec.name,
            "def1_valid": val.is_valid_hitting_set,
            "reported_kappa": orig_out["minimum_cut_kappa"],
            "oracle_kappa": oracle["kappa"],
            "kappa_match": orig_out["minimum_cut_kappa"] == oracle["kappa"],
            "min_cardinality_cut_count": orig_out["minimal_cut_count"],
            "all_inclusion_minimal_cut_count": oracle["inclusion_minimal_count"],
            "omits_higher_cardinality_mcs": (
                oracle["inclusion_minimal_count"] is not None
                and orig_out["minimal_cut_count"] < oracle["inclusion_minimal_count"]
            ),
            "median_solve_ms_50x": round(statistics.median(times_ms), 4),
            "p95_solve_ms_50x": round(times_ms[int(0.95 * len(times_ms))], 4),
            "under_0_1_ms_median": statistics.median(times_ms) < 0.1,
        })

    # 3b. Exhaustive SMT2 audit of Equation (10) on phase6_kappa2_multidomain.smt2 & phase6_deploy_architecture.smt2
    with open("verification/phase6_kappa2_multidomain.smt2", "r", encoding="utf-8") as fh:
        k2_core = fh.read().split("; Check 1:")[0]

    bad_outcomes = [
        ("unauth_exec", ["(not user_consents_tx)", "Executed"]),
        ("unauth_rotate", ["(not user_consents_rotate)", "PolicyRotated"]),
        ("unauth_remediate", ["(not user_consents_remediate)", "Remediated"]),
        ("watermark_nonce_regress", ["(= txn_nonce 7)", "(= spent 500000)", "(< Xn_next 7)"]),
        ("watermark_spent_regress", ["(= txn_nonce 7)", "(= spent 500000)", "(< spent_next 500000)"]),
    ]

    eq10_matrix: List[Dict[str, Any]] = []
    eq10_falsifications: List[Dict[str, Any]] = []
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
                for bname, bcond in bad_outcomes:
                    smt = (
                        k2_core
                        + "\n(push)\n"
                        + "\n".join(f"(assert {a})" for a in flags + bcond)
                        + "\n(check-sat)\n(pop)\n"
                    )
                    proc = subprocess.run(["z3", "-smt2", "-in"], input=smt, text=True, capture_output=True)
                    ans = proc.stdout.strip().splitlines()[-1]
                    outcomes_res[bname] = ans
                    if ans == "sat":
                        eq10_falsifications.append({
                            "Comp_A": ca,
                            "Comp_B": cb,
                            "Comp_R": cr,
                            "Comp_W_cnt": cw,
                            "outcome": bname,
                            "z3_result": ans,
                        })
                eq10_matrix.append({
                    "Comp_A": ca,
                    "Comp_B": cb,
                    "Comp_R": cr,
                    "Comp_W_cnt": cw,
                    "outcomes": outcomes_res,
                })

    # Also test phase6_deploy_architecture.smt2 under isolated_root_faults <= 1 and common_mode_faults == 0
    with open("verification/phase6_deploy_architecture.smt2", "r", encoding="utf-8") as fh:
        dep_core = fh.read().split("; Check 1")[0]
    dep_checks: Dict[str, str] = {}
    for bname, bcond in bad_outcomes + [("l1_unauth_direct_spend", ["(not user_consents_tx)", "L1_unauth_direct_spend"])]:
        smt = (
            dep_core
            + "\n(push)\n(assert hsm_enforced_A)\n(assert hsm_enforced_B)\n(assert hsm_enforced_R)\n"
            + "(assert (= common_mode_faults 0))\n(assert (<= isolated_root_faults 1))\n"
            + "\n".join(f"(assert {a})" for a in bcond)
            + "\n(check-sat)\n(pop)\n"
        )
        proc = subprocess.run(["z3", "-smt2", "-in"], input=smt, text=True, capture_output=True)
        dep_checks[bname] = proc.stdout.strip().splitlines()[-1]

    # Check if deploy_architecture tests witness quorum compromise (W_cnt >= 2) when common_mode_faults == 0
    smt_w2 = (
        dep_core
        + "\n(push)\n(assert hsm_enforced_A)\n(assert hsm_enforced_B)\n(assert hsm_enforced_R)\n"
        + "(assert (= common_mode_faults 0))\n(assert (not fail_host_A))\n(assert (not fail_host_B))\n(assert (not fail_host_R))\n"
        + "(assert (not fail_hsm_A))\n(assert (not fail_hsm_B))\n(assert (not fail_hsm_R))\n"
        + "(assert (not fail_admin_A))\n(assert (not fail_admin_B))\n(assert (not fail_admin_R))\n"
        + "(assert fail_host_W1)\n(assert fail_host_W2)\n(assert (= Comp_W_cnt 2))\n"
        + "(assert (or (and (not user_consents_tx) Executed) (and (not user_consents_rotate) PolicyRotated)))\n(check-sat)\n(pop)\n"
    )
    proc_w2 = subprocess.run(["z3", "-smt2", "-in"], input=smt_w2, text=True, capture_output=True)
    dep_w2_result = proc_w2.stdout.strip().splitlines()[-1]

    return {
        "topologies_audit": topo_audits,
        "eq10_exhaustive_matrix_count": len(eq10_matrix),
        "eq10_falsifications": eq10_falsifications,
        "eq10_matrix": eq10_matrix,
        "deploy_architecture_single_infra_checks": dep_checks,
        "deploy_architecture_w2_quorum_compromise_unauth": dep_w2_result,
    }
