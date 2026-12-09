"""Phase II reproducible benchmark runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics
from typing import Any, Dict, FrozenSet, List, Sequence, Tuple

from .canonical import validate_hitting_set_semantics
from .models import AndGate, GateExpr, NotGate, OrGate, ThresholdGate, TrustSystemModel, VarGate
from .runner import collect_environment_metadata
from .scenarios import (
    make_nested_dag,
    make_scaling_architecture,
    make_seeded_random_monotone,
)
from .solvers_phase2 import (
    MILPOptimizerSolver,
    MultiOrderingBDDSolver,
    OptimizedHittingSetSolver,
    Phase2SolverResult,
    SMTZ3Solver,
    StrictAILEEHypergraphSolver,
)
from .uncertainty_and_crypto import (
    build_external_benchmark_models,
    build_provenanced_deployment_model,
    evaluate_crypto_failure_conditioning,
    evaluate_provenance_uncertainty,
)


def _stats(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(statistics.mean(vals), 4),
        "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
        "median": round(statistics.median(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def _from_phase6_spec(spec) -> TrustSystemModel:
    from scripts import phase6_hypergraph_cut

    pruned = {
        c: frozenset(spec.dependencies_by_component[c] - spec.prune_dependencies)
        for c in phase6_hypergraph_cut.COMPONENTS
    }
    roots = tuple(sorted({d for ds in pruned.values() for d in ds}))
    return TrustSystemModel(
        name=spec.name,
        components=phase6_hypergraph_cut.COMPONENTS,
        roots=roots,
        dependencies_by_component=pruned,
        bad_sets=spec.bad_sets,
    )


def _make_general_gate_model(seed: int, n_roots: int = 14) -> TrustSystemModel:
    """Seeded general Boolean model with AndGate, ThresholdGate, and NotGate."""
    rng = random.Random(seed)
    roots = tuple(f"r_{i}" for i in range(n_roots))
    c0 = AndGate((VarGate(roots[0]), VarGate(roots[1])))
    c1 = ThresholdGate(2, tuple(VarGate(r) for r in roots[2:5]))
    c2 = OrGate((VarGate(roots[5]), AndGate((VarGate(roots[6]), NotGate(VarGate(roots[7]))))))
    c3 = ThresholdGate(2, tuple(VarGate(r) for r in rng.sample(roots[8:], min(3, n_roots - 8))))
    top = OrGate((AndGate((c0, c1)), AndGate((c2, c3))))
    return TrustSystemModel(
        name=f"general_gate_r{n_roots}_s{seed}",
        components=("c_0", "c_1", "c_2", "c_3"),
        roots=roots,
        dependencies_by_component={
            "c_0": frozenset(roots[0:2]),
            "c_1": frozenset(roots[2:5]),
            "c_2": frozenset(roots[5:8]),
            "c_3": frozenset(roots[8:]),
        },
        bad_sets=(("top_01", frozenset({"c_0", "c_1"})), ("top_23", frozenset({"c_2", "c_3"}))),
        top_event_override=top,
        assumptions_satisfied=False,
        assumption_notes="Mixed AND, k-of-n Threshold, and NOT gates.",
    )


def _record_p2(r: Phase2SolverResult) -> Dict[str, Any]:
    return {
        "kappa": r.kappa,
        "construction_ms": r.construction_ms,
        "optimization_ms": r.optimization_ms,
        "witness_extraction_ms": r.witness_extraction_ms,
        "end_to_end_ms": r.end_to_end_ms,
        "peak_memory_kb": r.peak_memory_kb,
        "representation_size": r.representation_size,
        "timed_out": r.timed_out,
        "supported": r.supported,
        "certificate_valid": r.certificate.certificate_valid if r.certificate else False,
        "notes": r.notes,
    }


def run_phase2_benchmark(timeout_s: float = 3.0) -> Dict[str, Any]:
    env = collect_environment_metadata()
    ailee_strict = StrictAILEEHypergraphSolver()
    opt_hs = OptimizedHittingSetSolver()
    bdd = MultiOrderingBDDSolver()
    smt = SMTZ3Solver()
    milp_s = MILPOptimizerSolver()

    # 1. All 10 original AILEE reference + deployment-gate topologies
    from scripts import phase6_hypergraph_cut
    specs = list(phase6_hypergraph_cut.build_reference_topologies()) + list(
        phase6_hypergraph_cut.build_deployment_gate_topologies()
    )
    ailee_10_results: List[Dict[str, Any]] = []
    for spec in specs:
        m = _from_phase6_spec(spec)
        val = validate_hitting_set_semantics(m)
        row = {
            "topology": spec.name,
            "semantic_valid": val.is_valid_hitting_set,
            "solvers": {
                "ailee_hypergraph_strict": _record_p2(ailee_strict.solve_min_cut(m, timeout_s=timeout_s)),
                "optimized_hitting_set": _record_p2(opt_hs.solve_min_cut(m, timeout_s=timeout_s)),
                "bdd_frequency_desc": _record_p2(bdd.solve_min_cut(m, ordering="frequency_desc", timeout_s=timeout_s)),
                "smt_z3": _record_p2(smt.solve_min_cut(m, timeout_s=timeout_s)),
                "milp_highs": _record_p2(milp_s.solve_min_cut(m, timeout_s=timeout_s)),
            },
        }
        ailee_10_results.append(row)

    # 2. Scaling sweep (varying |R| and kappa)
    scaling_configs = [(4, 3, 2), (6, 3, 3), (8, 3, 4), (10, 3, 5), (12, 3, 5)]
    scaling_rows: List[Dict[str, Any]] = []
    for n_c, r_per_c, k_t in scaling_configs:
        m = make_scaling_architecture(n_c, r_per_c, k_t)
        scaling_rows.append(
            {
                "scenario": m.name,
                "n_roots": len(m.roots),
                "true_kappa": k_t,
                "solvers": {
                    "ailee_hypergraph_strict": _record_p2(ailee_strict.solve_min_cut(m, timeout_s=timeout_s)),
                    "optimized_hitting_set": _record_p2(opt_hs.solve_min_cut(m, timeout_s=timeout_s)),
                    "bdd_frequency_desc": _record_p2(bdd.solve_min_cut(m, ordering="frequency_desc", timeout_s=timeout_s)),
                    "smt_z3": _record_p2(smt.solve_min_cut(m, timeout_s=timeout_s)),
                    "milp_highs": _record_p2(milp_s.solve_min_cut(m, timeout_s=timeout_s)),
                },
            }
        )

    # 3. Density sweep (p in {0.15, 0.35, 0.60}, 10 seeds each) + BDD variable orderings
    density_summaries: List[Dict[str, Any]] = []
    for p in (0.15, 0.35, 0.60):
        per_solver: Dict[str, List[Phase2SolverResult]] = {
            "ailee_hypergraph_strict": [],
            "optimized_hitting_set": [],
            "smt_z3": [],
            "milp_highs": [],
            **{f"bdd_{o}": [] for o in MultiOrderingBDDSolver.ORDERINGS},
        }
        for s in range(10):
            m = make_seeded_random_monotone(seed=s, n_components=8, n_roots=16, edge_prob=p, label=f"dens_{p}")
            per_solver["ailee_hypergraph_strict"].append(ailee_strict.solve_min_cut(m, timeout_s=timeout_s))
            per_solver["optimized_hitting_set"].append(opt_hs.solve_min_cut(m, timeout_s=timeout_s))
            per_solver["smt_z3"].append(smt.solve_min_cut(m, timeout_s=timeout_s))
            per_solver["milp_highs"].append(milp_s.solve_min_cut(m, timeout_s=timeout_s))
            for o in MultiOrderingBDDSolver.ORDERINGS:
                per_solver[f"bdd_{o}"].append(bdd.solve_min_cut(m, ordering=o, timeout_s=timeout_s))

        density_summaries.append(
            {
                "edge_prob": p,
                "seed_count": 10,
                "solvers": {
                    sname: {
                        "end_to_end_ms": _stats([r.end_to_end_ms for r in rs]),
                        "construction_ms": _stats([r.construction_ms for r in rs]),
                        "optimization_ms": _stats([r.optimization_ms for r in rs]),
                        "representation_size": _stats([float(r.representation_size) for r in rs]),
                        "peak_memory_kb": _stats([r.peak_memory_kb for r in rs]),
                        "timeout_rate": round(sum(1 for r in rs if r.timed_out) / len(rs), 4),
                        "cert_valid_rate": round(
                            sum(1 for r in rs if r.certificate and r.certificate.certificate_valid) / len(rs), 4
                        ),
                    }
                    for sname, rs in per_solver.items()
                },
            }
        )

    # 4. General gate complexity (10 seeds): strict hitting-set rejects, BDD/Z3/MILP solve
    general_gate_rows: List[Dict[str, Any]] = []
    for s in range(10):
        m = _make_general_gate_model(seed=s, n_roots=14)
        general_gate_rows.append(
            {
                "scenario": m.name,
                "ailee_hypergraph_strict": _record_p2(ailee_strict.solve_min_cut(m, timeout_s=timeout_s)),
                "optimized_hitting_set": _record_p2(opt_hs.solve_min_cut(m, timeout_s=timeout_s)),
                "bdd_frequency_desc": _record_p2(bdd.solve_min_cut(m, ordering="frequency_desc", timeout_s=timeout_s)),
                "smt_z3": _record_p2(smt.solve_min_cut(m, timeout_s=timeout_s)),
                "milp_highs": _record_p2(milp_s.solve_min_cut(m, timeout_s=timeout_s)),
            }
        )

    # 5. Dependency depth sweep (depth in {1, 2, 3, 4}, 10 seeds each)
    depth_summaries: List[Dict[str, Any]] = []
    for depth in (1, 2, 3, 4):
        kappas: List[float] = []
        bdd_ms: List[float] = []
        smt_ms: List[float] = []
        for s in range(10):
            m = make_nested_dag(seed=s, depth=depth, width=4)
            rb = bdd.solve_min_cut(m, ordering="frequency_desc", timeout_s=timeout_s)
            rs = smt.solve_min_cut(m, timeout_s=timeout_s)
            if rb.kappa is not None:
                kappas.append(float(rb.kappa))
            bdd_ms.append(rb.end_to_end_ms)
            smt_ms.append(rs.end_to_end_ms)
        depth_summaries.append(
            {
                "depth": depth,
                "seed_count": 10,
                "kappa_stats": _stats(kappas),
                "bdd_end_to_end_ms": _stats(bdd_ms),
                "smt_end_to_end_ms": _stats(smt_ms),
            }
        )

    # 6. External literature benchmark models
    external_rows: List[Dict[str, Any]] = []
    for m in build_external_benchmark_models():
        external_rows.append(
            {
                "scenario": m.name,
                "notes": m.assumption_notes,
                "solvers": {
                    "ailee_hypergraph_strict": _record_p2(ailee_strict.solve_min_cut(m, timeout_s=timeout_s)),
                    "bdd_frequency_desc": _record_p2(bdd.solve_min_cut(m, ordering="frequency_desc", timeout_s=timeout_s)),
                    "smt_z3": _record_p2(smt.solve_min_cut(m, timeout_s=timeout_s)),
                    "milp_highs": _record_p2(milp_s.solve_min_cut(m, timeout_s=timeout_s)),
                },
            }
        )

    # 7. Provenance & dependency uncertainty bounds
    uncertainty_rows: List[Dict[str, Any]] = []
    for u_frac in (0.0, 0.15, 0.35, 0.60):
        m, edges = build_provenanced_deployment_model(unresolved_fraction=u_frac, seed=42)
        uncertainty_rows.append(evaluate_provenance_uncertainty(m, edges))

    # 8. Cryptographic failure conditioning
    crypto_rows = evaluate_crypto_failure_conditioning()

    return {
        "protocol": "comparative-trust-domain-phase2/v1",
        "environment": env,
        "timeout_s": timeout_s,
        "ailee_10_topologies": ailee_10_results,
        "scaling_sweep": scaling_rows,
        "density_and_bdd_orderings": density_summaries,
        "general_gate_complexity": general_gate_rows,
        "dependency_depth_sweep": depth_summaries,
        "external_benchmark_models": external_rows,
        "provenance_uncertainty_bounds": uncertainty_rows,
        "cryptographic_failure_conditioning": crypto_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase II comparative trust-domain benchmark.")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("benchmarks/comparative_trust_domain_phase2_results.json"),
    )
    parser.add_argument("--timeout-s", type=float, default=3.0)
    args = parser.parse_args()
    report = run_phase2_benchmark(timeout_s=args.timeout_s)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Phase II benchmark results to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
