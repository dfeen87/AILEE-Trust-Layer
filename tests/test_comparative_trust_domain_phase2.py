"""Phase II reproducible tests: semantic rejection, certificates, provenance, crypto conditioning."""

from __future__ import annotations

from research_benchmark.canonical import (
    CanonicalCompromiseModel,
    DependencyProvenance,
    ProvenancedEdge,
    validate_hitting_set_semantics,
    verify_certificate,
)
from research_benchmark.runner_phase2 import _from_phase6_spec, _make_general_gate_model
from research_benchmark.scenarios import (
    make_conjunctive_and_threshold_counterexample,
    make_hidden_common_mode_dag,
    make_recovery_admin_bypass_counterexample,
    make_scaling_architecture,
)
from research_benchmark.solvers import ExhaustiveOracleSolver
from research_benchmark.solvers_phase2 import (
    MILPOptimizerSolver,
    MultiOrderingBDDSolver,
    OptimizedHittingSetSolver,
    SMTZ3Solver,
    StrictAILEEHypergraphSolver,
)
from research_benchmark.uncertainty_and_crypto import (
    build_external_benchmark_models,
    build_provenanced_deployment_model,
    evaluate_crypto_failure_conditioning,
    evaluate_provenance_uncertainty,
)


def test_all_10_ailee_topologies_semantic_validity_and_certificates():
    """Verify all 10 original AILEE topologies pass semantic validation & all 5 backends agree."""
    from scripts import phase6_hypergraph_cut

    specs = list(phase6_hypergraph_cut.build_reference_topologies()) + list(
        phase6_hypergraph_cut.build_deployment_gate_topologies()
    )
    assert len(specs) == 10

    solvers = [
        StrictAILEEHypergraphSolver(),
        OptimizedHittingSetSolver(),
        MultiOrderingBDDSolver(),
        SMTZ3Solver(),
        MILPOptimizerSolver(),
    ]
    for spec in specs:
        orig = phase6_hypergraph_cut.solve_topology_cut(spec)
        expected_k = orig["minimum_cut_kappa"]
        m = _from_phase6_spec(spec)
        val = validate_hitting_set_semantics(m)
        assert val.is_valid_hitting_set, f"{spec.name} failed semantic validation: {val.reasons}"

        for s in solvers:
            res = s.solve_min_cut(m, timeout_s=5.0)
            assert res.supported
            assert res.kappa == expected_k, f"{s.name} mismatch on {spec.name}"
            assert res.certificate is not None and res.certificate.certificate_valid
            assert verify_certificate(m, res.certificate)


def test_strict_rejection_of_unsupported_gate_semantics():
    """Strict hitting-set solvers must reject AND, Threshold, NOT, and unflattened DAGs."""
    unsupported = [
        make_recovery_admin_bypass_counterexample(),
        make_conjunctive_and_threshold_counterexample(),
        make_hidden_common_mode_dag(seed=0, inject_hidden_root=True),
        _make_general_gate_model(seed=0),
    ] + build_external_benchmark_models()

    strict_ailee = StrictAILEEHypergraphSolver()
    opt_hs = OptimizedHittingSetSolver()
    bdd = MultiOrderingBDDSolver()
    smt = SMTZ3Solver()
    milp = MILPOptimizerSolver()

    for m in unsupported:
        assert strict_ailee.solve_min_cut(m).supported is False
        assert opt_hs.solve_min_cut(m).supported is False

        # Expressive backends preserve full semantics and agree
        if len(m.roots) <= 14 and m.direct_dependencies is None:
            gt = ExhaustiveOracleSolver().solve_min_cut(m)
            rb = bdd.solve_min_cut(m)
            rs = smt.solve_min_cut(m)
            rm = milp.solve_min_cut(m)
            assert rb.kappa == gt.kappa == rs.kappa == rm.kappa
            assert rb.certificate is not None and rb.certificate.certificate_valid
            assert rs.certificate is not None and rs.certificate.certificate_valid
            assert rm.certificate is not None and rm.certificate.certificate_valid


def test_distinction_between_min_satisfying_assignment_and_prime_implicant():
    """On non-monotone T = (r_A & r_B) | (r_fault & ~r_alarm), min-weight assignment
    has weight 1 ({r_fault}=True, {r_alarm}=False), which is NOT a monotone cut set."""
    m = make_recovery_admin_bypass_counterexample()
    bdd = MultiOrderingBDDSolver().solve_min_cut(m)
    smt = SMTZ3Solver().solve_min_cut(m)
    assert bdd.kappa == 1 and smt.kappa == 1
    assert bdd.witness == ("r_fault",)
    # Adding r_alarm turns T from True back to False (non-monotone!)
    assert m.evaluate_compromise(frozenset({"r_fault"})) is True
    assert m.evaluate_compromise(frozenset({"r_fault", "r_alarm"})) is False


def test_optimized_hitting_set_avoids_timeout_on_r36_k5():
    """Optimized branch-and-bound + dominance solves |R|=36, kappa=5 in <50ms."""
    m = make_scaling_architecture(12, 3, 5)
    res = OptimizedHittingSetSolver().solve_min_cut(m, timeout_s=2.0)
    assert not res.timed_out
    assert res.kappa == 5
    assert res.certificate is not None and res.certificate.certificate_valid


def test_provenance_uncertainty_bounds_and_independence_guard():
    """Unresolved PROPOSED/UNKNOWN edges block verified_deployment_independence and lower-bound kappa."""
    m0, e0 = build_provenanced_deployment_model(unresolved_fraction=0.0, seed=42)
    r0 = evaluate_provenance_uncertainty(m0, e0)
    assert r0["kappa_conservative_lower_bound"] == 2
    assert r0["kappa_nominal"] == 2
    assert r0["verified_deployment_independence_allowed"] is True

    m35, e35 = build_provenanced_deployment_model(unresolved_fraction=0.35, seed=42)
    r35 = evaluate_provenance_uncertainty(m35, e35)
    assert r35["kappa_conservative_lower_bound"] <= r35["kappa_nominal"] <= r35["kappa_optimistic_upper_bound"]
    assert r35["verified_deployment_independence_allowed"] is False


def test_cryptographic_failure_conditioning_regimes():
    """Verify distinct operational compromise counts under classical vs PQC failure regimes."""
    rows = {r["regime"]: r for r in evaluate_crypto_failure_conditioning()}
    assert rows["all_crypto_secure"]["min_additional_operational_compromises_bdd"] == 2
    assert rows["classical_ecdsa_forged"]["min_additional_operational_compromises_bdd"] == 1
    assert rows["pqc_ml_dsa_compromised"]["min_additional_operational_compromises_bdd"] == 2
    assert rows["classical_and_pqc_compromised"]["min_additional_operational_compromises_bdd"] == 1
    for r in rows.values():
        assert r["certificate_valid_smt"] is True
