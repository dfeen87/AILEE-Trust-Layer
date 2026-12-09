"""Reproducible tests for the comparative structural trust-domain benchmark."""

from __future__ import annotations

from research_benchmark.models import TrustSystemModel
from research_benchmark.runner import evaluate_model_all_mcs, evaluate_model_min_cut
from research_benchmark.scenarios import (
    make_conjunctive_and_threshold_counterexample,
    make_hidden_common_mode_dag,
    make_independent_domains,
    make_nested_dag,
    make_non_transitive_overlap,
    make_recovery_admin_bypass_counterexample,
    make_seeded_random_monotone,
    make_universal_shared_dependency,
)
from research_benchmark.solvers import (
    AILEEHypergraphSolver,
    BDDFTASolver,
    CommonModeFailureSolver,
    DependencyGraphReachabilitySolver,
    ExhaustiveOracleSolver,
    FaultTreeMCSSolver,
)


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


def test_parity_with_existing_ailee_phase6_topologies():
    """Verify exact kappa & min-cut parity across all reference & deployment-gate topologies."""
    from scripts import phase6_hypergraph_cut

    specs = list(phase6_hypergraph_cut.build_reference_topologies()) + list(
        phase6_hypergraph_cut.build_deployment_gate_topologies()
    )
    ailee = AILEEHypergraphSolver()
    bdd = BDDFTASolver()
    cmf = CommonModeFailureSolver()
    mocus = FaultTreeMCSSolver()

    for spec in specs:
        orig = phase6_hypergraph_cut.solve_topology_cut(spec)
        model = _from_phase6_spec(spec)
        expected_k = orig["minimum_cut_kappa"]
        expected_cuts = {tuple(c["root_cut"]) for c in orig["minimal_cuts"]}

        for solver in (ailee, bdd, cmf, mocus):
            res = solver.solve_min_cut(model, timeout_s=5.0)
            assert res.kappa == expected_k, f"{solver.name} kappa mismatch on {spec.name}"
            assert set(res.min_cuts) == expected_cuts, f"{solver.name} min-cuts mismatch on {spec.name}"


def test_phase1_mathematical_equivalence_across_monotone_instances():
    """Verify exact equivalence of min-hitting-set, MOCUS, BDD, CMF, and Exhaustive under monotone OR-of-roots."""
    models = [
        make_independent_domains(6, 2, 3),
        make_universal_shared_dependency(6, 3),
        make_non_transitive_overlap(4),
    ] + [
        make_seeded_random_monotone(seed=s, n_components=7, n_roots=12, edge_prob=0.30, label="equiv")
        for s in range(20)
    ]

    for m in models:
        res = evaluate_model_min_cut(m, timeout_s=5.0)
        for sname in ("fault_tree_mcs", "bdd_fta", "cmf_model", "ailee_hypergraph"):
            assert res["solvers"][sname]["kappa_match_gt"], f"{sname} failed kappa on {m.name}"
            assert res["solvers"][sname]["min_cut_exact_match"], f"{sname} failed min_cuts on {m.name}"

        # Also verify full MCS workload equivalence for Exhaustive, MOCUS, and BDD
        if len(m.roots) <= 12:
            mcs_res = evaluate_model_all_mcs(m, timeout_s=5.0)
            assert mcs_res["solvers"]["fault_tree_mcs"]["mcs_exact_match_gt"]
            assert mcs_res["solvers"]["bdd_fta"]["mcs_exact_match_gt"]


def test_counterexample_nonmonotone_bypass_outside_hitting_set():
    """Non-monotone inhibitor/bypass gate violates hitting-set and classical MOCUS assumptions."""
    m = make_recovery_admin_bypass_counterexample()
    gt = ExhaustiveOracleSolver().solve_min_cut(m)
    bdd = BDDFTASolver().solve_min_cut(m)
    mocus = FaultTreeMCSSolver().solve_min_cut(m)
    ailee = AILEEHypergraphSolver().solve_min_cut(m)

    assert gt.kappa == 1
    assert bdd.kappa == 1
    assert set(bdd.min_cuts) == set(gt.min_cuts)
    assert not mocus.supported
    # Hitting-set solver silently ignores NotGate and falsely reports kappa=2!
    assert ailee.kappa == 2


def test_counterexample_conjunctive_and_threshold_outside_hitting_set():
    """Conjunctive AND-of-roots + 2-of-3 threshold gate violates OR-of-roots hitting-set assumptions."""
    m = make_conjunctive_and_threshold_counterexample()
    gt = ExhaustiveOracleSolver().solve_min_cut(m)
    bdd = BDDFTASolver().solve_min_cut(m)
    mocus = FaultTreeMCSSolver().solve_min_cut(m)
    ailee = AILEEHypergraphSolver().solve_min_cut(m)

    assert gt.kappa == 4
    assert bdd.kappa == 4
    assert mocus.kappa == 4
    # Hitting-set solver treats S(c) as OR-of-roots and falsely reports kappa=2!
    assert ailee.kappa == 2


def test_hidden_common_mode_flattening_and_non_transitive_collapse():
    """Verify unflattened DAG causes false independence and pairwise closure causes false collapse."""
    dag = make_hidden_common_mode_dag(seed=0, n_components=6, inject_hidden_root=True)
    unflat = evaluate_model_min_cut(dag, flatten_for_solvers=False)
    assert unflat["gt_kappa"] == 1
    assert unflat["solvers"]["ailee_hypergraph"]["false_independence"] is True

    flat = evaluate_model_min_cut(dag, flatten_for_solvers=True)
    assert flat["solvers"]["ailee_hypergraph"]["kappa"] == 1
    assert flat["solvers"]["ailee_hypergraph"]["false_independence"] is False

    chain = make_non_transitive_overlap(4)
    g_res = DependencyGraphReachabilitySolver().solve(chain)
    assert g_res.pairwise_false_collapse is True
    assert AILEEHypergraphSolver().solve_min_cut(chain).kappa == 2


def test_nested_dag_equivalence_when_flattened():
    """Verify nested multi-layer DAGs agree across exact solvers once flattened."""
    for s in range(5):
        m = make_nested_dag(seed=s, depth=3, width=4)
        res = evaluate_model_min_cut(m, flatten_for_solvers=True)
        for sname in ("fault_tree_mcs", "bdd_fta", "cmf_model", "ailee_hypergraph"):
            assert res["solvers"][sname]["kappa_match_gt"]
