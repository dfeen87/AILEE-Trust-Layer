"""Phase III adversarial verification & regression tests."""

from __future__ import annotations

from research_benchmark.phase3_audit import (
    IndependentExhaustiveOracle,
    audit_edge_cases_and_certificates,
    audit_manuscript_and_eq10,
)
from research_benchmark.phase3_hardened_bench import (
    audit_completeness_and_correlated_omissions,
    audit_expanded_crypto_conditioning,
    make_hard_bdd_interleaved_threshold,
    make_hard_symmetric_hitting_set,
)
from research_benchmark.solvers_phase2 import (
    MILPOptimizerSolver,
    MultiOrderingBDDSolver,
    OptimizedHittingSetSolver,
    SMTZ3Solver,
)


def test_edge_cases_zero_crashes_and_anti_circular_certificates():
    """All solvers must handle degenerate/malformed models without crashing, and independent
    certificate checks must reject forged suboptimal or bogus-root certificates."""
    res = audit_edge_cases_and_certificates()
    for c in res["edge_cases"]:
        for sname, sres in c["solvers"].items():
            assert not sres.get("crashed"), f"{sname} crashed on {c['case']}: {sres}"

    ca = res["certificate_audit"]
    assert ca["forged_suboptimal_accepted_without_independent_lb"] is True
    assert ca["forged_suboptimal_rejected_with_independent_lb"] is True
    assert ca["bogus_root_rejected"] is True


def test_manuscript_topologies_and_eq10_discrepancy():
    """Verify all 10 topologies match IndependentExhaustiveOracle, confirm min-cut-only
    enumeration omits higher-cardinality MCS, and verify exact Eq(10) falsifications."""
    audit = audit_manuscript_and_eq10()
    assert len(audit["topologies_audit"]) == 10
    for t in audit["topologies_audit"]:
        assert t["def1_valid"] is True
        assert t["kappa_match"] is True

    # v10_6_localhost_ipc_full has 1 min-cut (k=1) vs 7 inclusion-minimal cuts
    loc_full = next(t for t in audit["topologies_audit"] if t["name"] == "v10_6_localhost_ipc_full")
    assert loc_full["min_cardinality_cut_count"] == 1
    assert loc_full["all_inclusion_minimal_cut_count"] == 7
    assert loc_full["omits_higher_cardinality_mcs"] is True

    # Eq(10) exhaustive Z3 check finds exactly the 2 Comp_B + PolicyRotated falsifications
    assert audit["eq10_exhaustive_matrix_count"] == 10
    fals = audit["eq10_falsifications"]
    assert len(fals) == 2
    assert all(f["Comp_B"] is True and f["Comp_R"] is False and f["outcome"] == "unauth_rotate" for f in fals)

    # v10.7.0 deploy_architecture.smt2 closes the op=4 gap
    for v in audit["deploy_architecture_single_infra_checks"].values():
        assert v == "unsat"
    assert audit["deploy_architecture_w2_quorum_compromise_unauth"] == "unsat"


def test_hard_instances_exact_agreement():
    """Verify exact agreement across expressive/optimized solvers on hard benchmark instances."""
    hs = make_hard_symmetric_hitting_set(n_roots=18, subset_size=3)
    oracle_hs = IndependentExhaustiveOracle.analyze(hs, max_n=18)
    assert oracle_hs["exists_at_kappa"] and oracle_hs["none_below_kappa"]
    assert OptimizedHittingSetSolver().solve_min_cut(hs).kappa == oracle_hs["kappa"]
    assert MultiOrderingBDDSolver().solve_min_cut(hs).kappa == oracle_hs["kappa"]
    assert MILPOptimizerSolver().solve_min_cut(hs).kappa == oracle_hs["kappa"]

    bdd_hard = make_hard_bdd_interleaved_threshold(n_pairs=7)
    oracle_bdd = IndependentExhaustiveOracle.analyze(bdd_hard, max_n=14)
    assert MultiOrderingBDDSolver().solve_min_cut(bdd_hard).kappa == oracle_bdd["kappa"]
    assert MILPOptimizerSolver().solve_min_cut(bdd_hard).kappa == oracle_bdd["kappa"]
    assert SMTZ3Solver().solve_min_cut(bdd_hard).kappa == oracle_bdd["kappa"]


def test_expanded_crypto_conditioning_wallet_vs_l1():
    """Verify explicit divergence between wallet-side policy and Bitcoin L1 2-of-2 consensus."""
    rows = {r["regime"]: r for r in audit_expanded_crypto_conditioning()}
    assert rows["all_crypto_secure"]["wallet_side_kappa_op"] == 2
    assert rows["all_crypto_secure"]["l1_consensus_kappa_op"] == 2
    # Exposed ECDSA break collapses L1 to kappa_op=0 while wallet-side policy stays at 2
    assert rows["algo_wide_ecdsa_forgery_pubkeys_exposed"]["l1_consensus_kappa_op"] == 0
    assert rows["algo_wide_ecdsa_forgery_pubkeys_exposed"]["wallet_side_kappa_op"] == 2
    # Unrevealed pub_b keeps L1 at kappa_op=1
    assert rows["algo_wide_ecdsa_forgery_pub_B_hidden"]["l1_consensus_kappa_op"] == 1
    assert all(r["certificates_valid"] for r in rows.values())


def test_completeness_and_correlated_omissions_gate():
    """0 unresolved recorded edges must not grant deployment independence without completeness & physical audit."""
    comp = audit_completeness_and_correlated_omissions()
    assert comp["true_kappa_with_correlated_omission"] == 1
    assert comp["recorded_kappa_without_omitted_root"] == 2
    assert comp["phase2_guard_false_positive_on_incomplete_observed_model"] is True
    assert comp["phase3_strict_gate_allowed"] is False
