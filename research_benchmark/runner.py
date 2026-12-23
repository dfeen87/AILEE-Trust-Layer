"""Phase 4 reproducible benchmarking harness for comparative trust-domain analysis."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

from .models import TrustSystemModel
from .scenarios import (
    make_conjunctive_and_threshold_counterexample,
    make_hidden_common_mode_dag,
    make_independent_domains,
    make_nested_dag,
    make_non_transitive_overlap,
    make_recovery_admin_bypass_counterexample,
    make_scaling_architecture,
    make_seeded_random_monotone,
    make_universal_shared_dependency,
)
from .solvers import (
    AILEEHypergraphSolver,
    BDDFTASolver,
    CommonModeFailureSolver,
    DependencyGraphReachabilitySolver,
    ExhaustiveOracleSolver,
    FaultTreeMCSSolver,
    SolverResult,
)

SEEDS: Tuple[int, ...] = tuple(range(20))


def collect_environment_metadata() -> Dict[str, Any]:
    pkgs: Dict[str, str] = {}
    for pkg in ("numpy", "scipy", "matplotlib", "networkx", "pytest", "sympy"):
        try:
            m = __import__(pkg)
            pkgs[pkg] = getattr(m, "__version__", "installed")
        except ImportError:
            pkgs[pkg] = "not_installed"
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": sys.version.split()[0],
        "packages": pkgs,
    }


def _jaccard(a: Sequence[Tuple[str, ...]], b: Sequence[Tuple[str, ...]]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _summarize_metrics(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(statistics.mean(values), 4),
        "std": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def _drop_dependencies(model: TrustSystemModel, drop_prob: float, seed: int) -> TrustSystemModel:
    """Perturb model by dropping `drop_prob` fraction of non-singleton dependency edges."""
    rng = random.Random(seed)
    perturbed: Dict[str, FrozenSet[str]] = {}
    for c in model.components:
        ds = sorted(model.dependencies_by_component[c])
        kept = [d for d in ds if rng.random() >= drop_prob]
        if not kept:
            kept = [rng.choice(ds)]
        perturbed[c] = frozenset(kept)
    return TrustSystemModel(
        name=f"{model.name}_drop{int(drop_prob * 100)}",
        components=model.components,
        roots=model.roots,
        dependencies_by_component=perturbed,
        bad_sets=model.bad_sets,
        assumptions_satisfied=model.assumptions_satisfied,
        assumption_notes=f"Perturbed missing-dependency model (drop_prob={drop_prob})",
    )


def evaluate_model_min_cut(
    model: TrustSystemModel,
    timeout_s: float = 5.0,
    flatten_for_solvers: bool = True,
) -> Dict[str, Any]:
    """Compare all solvers on equivalent min-cut task against ExhaustiveOracleSolver."""
    oracle = ExhaustiveOracleSolver()
    mocus = FaultTreeMCSSolver()
    bdd = BDDFTASolver()
    cmf = CommonModeFailureSolver()
    ailee = AILEEHypergraphSolver()
    graph = DependencyGraphReachabilitySolver()

    # Ground truth evaluates true flattened / GateExpr semantics
    gt_model = model
    if model.direct_dependencies is not None:
        # Ground truth always evaluates transitively flattened root dependencies!
        gt_model = TrustSystemModel(
            name=model.name,
            components=model.components,
            roots=model.roots,
            dependencies_by_component=model.flattened_dependencies(),
            direct_dependencies=model.direct_dependencies,
            bad_sets=model.bad_sets,
            component_exprs=model.component_exprs,
            top_event_override=model.top_event_override,
            assumptions_satisfied=model.assumptions_satisfied,
        )

    gt = oracle.solve_min_cut(gt_model, timeout_s=timeout_s)
    results: List[SolverResult] = [
        gt,
        mocus.solve_min_cut(gt_model if flatten_for_solvers else model, timeout_s=timeout_s),
        bdd.solve_min_cut(gt_model if flatten_for_solvers else model, timeout_s=timeout_s),
        cmf.solve_min_cut(model, flatten=flatten_for_solvers, timeout_s=timeout_s),
        ailee.solve_min_cut(model, flatten=flatten_for_solvers, timeout_s=timeout_s),
        graph.solve(model, use_transitive_reachability=flatten_for_solvers, ground_truth_kappa=gt.kappa),
    ]

    records: Dict[str, Any] = {}
    for r in results:
        kappa_match = (r.kappa == gt.kappa) if (r.supported and not r.timed_out and r.kappa is not None) else False
        min_cut_jaccard = _jaccard(r.min_cuts, gt.min_cuts) if r.min_cuts and gt.min_cuts else (1.0 if r.min_cuts == gt.min_cuts else 0.0)
        false_independence = (gt.kappa == 1) and (r.single_root_collapse is False)
        false_collapse = (gt.kappa is not None and gt.kappa >= 2) and (
            r.kappa == 1 or bool(r.pairwise_false_collapse)
        )
        records[r.solver_name] = {
            "task": r.task,
            "kappa": r.kappa,
            "min_cut_count": len(r.min_cuts),
            "kappa_match_gt": kappa_match,
            "min_cut_exact_match": set(r.min_cuts) == set(gt.min_cuts) if r.kappa == gt.kappa else False,
            "min_cut_jaccard": round(min_cut_jaccard, 4),
            "false_independence": false_independence,
            "false_collapse": false_collapse,
            "representation_size": r.representation_size,
            "runtime_ms": r.runtime_ms,
            "peak_memory_kb": r.peak_memory_kb,
            "timed_out": r.timed_out,
            "supported": r.supported,
            "notes": r.notes,
        }

    return {
        "scenario": model.name,
        "assumptions_satisfied": model.assumptions_satisfied,
        "n_components": len(model.components),
        "n_roots": len(model.roots),
        "gt_kappa": gt.kappa,
        "gt_min_cut_count": len(gt.min_cuts),
        "solvers": records,
    }


def evaluate_model_all_mcs(model: TrustSystemModel, timeout_s: float = 5.0) -> Dict[str, Any]:
    """Compare full MCS enumeration workload (Exhaustive vs MOCUS vs BDD)."""
    oracle = ExhaustiveOracleSolver()
    mocus = FaultTreeMCSSolver()
    bdd = BDDFTASolver()

    gt = oracle.solve_all_mcs(model, timeout_s=timeout_s)
    r_mocus = mocus.solve_all_mcs(model, timeout_s=timeout_s)
    r_bdd = bdd.solve_all_mcs(model, timeout_s=timeout_s)

    out: Dict[str, Any] = {
        "scenario": model.name,
        "n_roots": len(model.roots),
        "gt_mcs_count": len(gt.all_mcs) if gt.all_mcs is not None else None,
        "solvers": {},
    }
    for r in (gt, r_mocus, r_bdd):
        mcs_match = (
            gt.all_mcs is not None
            and r.all_mcs is not None
            and set(r.all_mcs) == set(gt.all_mcs)
        )
        out["solvers"][r.solver_name] = {
            "kappa": r.kappa,
            "mcs_count": len(r.all_mcs) if r.all_mcs is not None else None,
            "mcs_exact_match_gt": mcs_match,
            "representation_size": r.representation_size,
            "runtime_ms": r.runtime_ms,
            "peak_memory_kb": r.peak_memory_kb,
            "timed_out": r.timed_out,
            "supported": r.supported,
        }
    return out


def aggregate_seeded_runs(runs: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    """Aggregate 20-seed results per solver with mean, std, median, min, max, and rates."""
    solver_names = list(runs[0]["solvers"].keys())
    summary: Dict[str, Any] = {
        "family": label,
        "seed_count": len(runs),
        "solvers": {},
    }
    for s in solver_names:
        s_rows = [r["solvers"][s] for r in runs]
        n = len(s_rows)
        summary["solvers"][s] = {
            "kappa_match_rate": round(sum(1 for x in s_rows if x["kappa_match_gt"]) / n, 4),
            "min_cut_exact_rate": round(sum(1 for x in s_rows if x["min_cut_exact_match"]) / n, 4),
            "false_independence_rate": round(sum(1 for x in s_rows if x["false_independence"]) / n, 4),
            "false_collapse_rate": round(sum(1 for x in s_rows if x["false_collapse"]) / n, 4),
            "timeout_rate": round(sum(1 for x in s_rows if x["timed_out"]) / n, 4),
            "runtime_ms": _summarize_metrics([x["runtime_ms"] for x in s_rows]),
            "peak_memory_kb": _summarize_metrics([x["peak_memory_kb"] for x in s_rows]),
            "representation_size": _summarize_metrics([float(x["representation_size"]) for x in s_rows]),
        }
    return summary


def run_full_benchmark(timeout_s: float = 3.0) -> Dict[str, Any]:
    """Execute the complete Phase 4 benchmark suite."""
    env = collect_environment_metadata()

    # 1. Deterministic structural & counterexample scenarios
    deterministic_models = [
        make_independent_domains(6, 2, 3),
        make_universal_shared_dependency(6, 3),
        make_non_transitive_overlap(4),
        make_recovery_admin_bypass_counterexample(),
        make_conjunctive_and_threshold_counterexample(),
    ]
    deterministic_min_cut = [evaluate_model_min_cut(m, timeout_s=timeout_s) for m in deterministic_models]

    # Full MCS workload comparison on in-assumption monotone models
    mcs_models = [
        make_independent_domains(6, 2, 3),
        make_universal_shared_dependency(6, 3),
        make_non_transitive_overlap(4),
    ] + [make_seeded_random_monotone(seed=s, n_components=7, n_roots=12, edge_prob=0.25, label="mcs_sparse") for s in range(5)]
    all_mcs_results = [evaluate_model_all_mcs(m, timeout_s=timeout_s) for m in mcs_models]

    # 2. Seeded scenario families (20 seeds each)
    sparse_runs = [
        evaluate_model_min_cut(
            make_seeded_random_monotone(seed=s, n_components=8, n_roots=14, edge_prob=0.20, label="sparse"),
            timeout_s=timeout_s,
        )
        for s in SEEDS
    ]
    dense_runs = [
        evaluate_model_min_cut(
            make_seeded_random_monotone(seed=s, n_components=8, n_roots=14, edge_prob=0.55, label="dense"),
            timeout_s=timeout_s,
        )
        for s in SEEDS
    ]
    hidden_cm_unflattened_runs = [
        evaluate_model_min_cut(
            make_hidden_common_mode_dag(seed=s, n_components=6, inject_hidden_root=True),
            timeout_s=timeout_s,
            flatten_for_solvers=False,
        )
        for s in SEEDS
    ]
    hidden_cm_flattened_runs = [
        evaluate_model_min_cut(
            make_hidden_common_mode_dag(seed=s, n_components=6, inject_hidden_root=True),
            timeout_s=timeout_s,
            flatten_for_solvers=True,
        )
        for s in SEEDS
    ]
    nested_dag_runs = [
        evaluate_model_min_cut(
            make_nested_dag(seed=s, depth=3, width=4),
            timeout_s=timeout_s,
            flatten_for_solvers=True,
        )
        for s in SEEDS
    ]

    seeded_summaries = [
        aggregate_seeded_runs(sparse_runs, "sparse_random_monotone_20seeds"),
        aggregate_seeded_runs(dense_runs, "dense_random_monotone_20seeds"),
        aggregate_seeded_runs(hidden_cm_unflattened_runs, "hidden_common_mode_unflattened_20seeds"),
        aggregate_seeded_runs(hidden_cm_flattened_runs, "hidden_common_mode_flattened_20seeds"),
        aggregate_seeded_runs(nested_dag_runs, "nested_dag_flattened_20seeds"),
    ]

    # 3. Sensitivity to missing dependencies (10%, 25%, and 50% edge drops over 20 seeds)
    sensitivity_results: List[Dict[str, Any]] = []
    for drop_prob in (0.10, 0.25, 0.50):
        overestimates = 0
        missed_k1 = 0
        k1_total = 0
        for s in SEEDS:
            base = make_seeded_random_monotone(seed=s, n_components=8, n_roots=14, edge_prob=0.30, label="sens")
            pert = _drop_dependencies(base, drop_prob=drop_prob, seed=1000 + s)
            gt_base = ExhaustiveOracleSolver().solve_min_cut(base, timeout_s=timeout_s).kappa
            res_pert = AILEEHypergraphSolver().solve_min_cut(pert, timeout_s=timeout_s).kappa
            if gt_base is not None and res_pert is not None and res_pert > gt_base:
                overestimates += 1
            if gt_base == 1:
                k1_total += 1
                if res_pert is None or res_pert > 1:
                    missed_k1 += 1
        sensitivity_results.append(
            {
                "drop_prob": drop_prob,
                "seed_count": len(SEEDS),
                "kappa_overestimate_count": overestimates,
                "kappa_overestimate_rate": round(overestimates / len(SEEDS), 4),
                "k1_total": k1_total,
                "k1_missed_count": missed_k1,
                "k1_missed_rate": round(missed_k1 / k1_total, 4) if k1_total > 0 else 0.0,
            }
        )

    # 4. Scaling benchmark (min-cut only: AILEE combinations vs BDD DP vs CMF vs Bounded MOCUS)
    scaling_configs = [
        (4, 3, 2),   # |R|=12, kappa=2
        (6, 3, 3),   # |R|=18, kappa=3
        (8, 3, 4),   # |R|=24, kappa=4
        (9, 3, 5),   # |R|=27, kappa=5
        (10, 3, 5),  # |R|=30, kappa=5
    ]
    scaling_results: List[Dict[str, Any]] = []
    for n_c, r_per_c, k_target in scaling_configs:
        m = make_scaling_architecture(n_components=n_c, roots_per_comp=r_per_c, bad_set_size=k_target)
        row: Dict[str, Any] = {
            "scenario": m.name,
            "n_components": n_c,
            "n_roots": len(m.roots),
            "true_kappa": k_target,
            "solvers": {},
        }
        for solver in (BDDFTASolver(), CommonModeFailureSolver(), FaultTreeMCSSolver(), AILEEHypergraphSolver()):
            res = solver.solve_min_cut(m, timeout_s=timeout_s)
            row["solvers"][solver.name] = {
                "kappa": res.kappa,
                "runtime_ms": res.runtime_ms,
                "peak_memory_kb": res.peak_memory_kb,
                "representation_size": res.representation_size,
                "timed_out": res.timed_out,
            }
        scaling_results.append(row)

    return {
        "protocol": "comparative-trust-domain-benchmark/v1",
        "environment": env,
        "timeout_s": timeout_s,
        "deterministic_scenarios": deterministic_min_cut,
        "all_mcs_workload": all_mcs_results,
        "seeded_summaries": seeded_summaries,
        "sensitivity_missing_deps": sensitivity_results,
        "scaling_min_cut": scaling_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run comparative trust-domain benchmark.")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("benchmarks/comparative_trust_domain_results.json"),
    )
    parser.add_argument("--timeout-s", type=float, default=3.0)
    args = parser.parse_args()

    report = run_full_benchmark(timeout_s=args.timeout_s)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote benchmark results to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
