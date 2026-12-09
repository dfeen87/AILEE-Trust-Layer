"""Phase III hardened benchmarks (30+30 held-out seeds), hard instances, crypto & completeness audits."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any, Dict, FrozenSet, List, Sequence, Tuple

from .canonical import (
    CanonicalCompromiseModel,
    DependencyProvenance,
    ProvenancedEdge,
    verify_certificate,
)
from .models import AndGate, GateExpr, NotGate, OrGate, ThresholdGate, TrustSystemModel, VarGate
from .runner import collect_environment_metadata
from .runner_phase2 import _make_general_gate_model
from .scenarios import make_nested_dag, make_scaling_architecture, make_seeded_random_monotone
from .solvers_phase2 import (
    MILPOptimizerSolver,
    MultiOrderingBDDSolver,
    OptimizedHittingSetSolver,
    Phase2SolverResult,
    SMTZ3Solver,
    StrictAILEEHypergraphSolver,
)

DEV_SEEDS: Tuple[int, ...] = tuple(range(30))
HELDOUT_SEEDS: Tuple[int, ...] = tuple(range(1000, 1030))


def _dist_stats(values: List[float]) -> Dict[str, float]:
    """Return median, IQR, p95, mean, min, max."""
    if not values:
        return {"median": 0.0, "iqr": 0.0, "p95": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}
    s = sorted(values)
    n = len(s)
    q25 = s[int(0.25 * (n - 1))]
    q75 = s[int(0.75 * (n - 1))]
    p95 = s[int(0.95 * (n - 1))]
    return {
        "median": round(statistics.median(s), 4),
        "iqr": round(q75 - q25, 4),
        "p95": round(p95, 4),
        "mean": round(statistics.mean(s), 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
    }


def _time_solver_repeated(solver, model: TrustSystemModel, repeats: int = 3, timeout_s: float = 3.0) -> Dict[str, Any]:
    """Run solver `repeats` times, recording phase-separated stats + certificate verify time."""
    c_times, o_times, v_times, e_times, mems = [], [], [], [], []
    last_res: Phase2SolverResult = solver.solve_min_cut(model, timeout_s=timeout_s)
    for idx in range(repeats):
        r = last_res if idx == 0 else solver.solve_min_cut(model, timeout_s=timeout_s)
        last_res = r
        t_v0 = time.perf_counter()
        if r.certificate is not None:
            verify_certificate(model, r.certificate, verify_lb_independently=False)
        v_ms = (time.perf_counter() - t_v0) * 1000.0
        c_times.append(r.construction_ms)
        o_times.append(r.optimization_ms)
        v_times.append(round(v_ms, 4))
        e_times.append(r.end_to_end_ms)
        mems.append(r.peak_memory_kb)
    return {
        "kappa": last_res.kappa,
        "supported": last_res.supported,
        "timed_out": last_res.timed_out,
        "representation_size": last_res.representation_size,
        "construction_ms": statistics.median(c_times),
        "optimization_ms": statistics.median(o_times),
        "verification_ms": statistics.median(v_times),
        "end_to_end_ms": statistics.median(e_times),
        "peak_memory_kb": statistics.median(mems),
    }


# ---------------------------------------------------------------------------
# Hard Instances & Controlled Factor Sweeps
# ---------------------------------------------------------------------------

def make_hard_symmetric_hitting_set(n_roots: int = 15, subset_size: int = 3) -> TrustSystemModel:
    """Symmetric non-dominated instance: every root hits equal number of components,
    defeating dominance pruning and degree-greedy heuristics in OptimizedHittingSetSolver.
    Components correspond to edges of a cycle/matching plus overlapping 3-sets.
    """
    roots = tuple(f"r_{i:02d}" for i in range(n_roots))
    # Build cyclic 3-blocks over roots so every root has identical blast degree!
    comps = tuple(f"c_{i:02d}" for i in range(n_roots))
    deps = {
        comps[i]: frozenset(roots[(i + j) % n_roots] for j in range(subset_size))
        for i in range(n_roots)
    }
    # Bad set requires hitting ALL components (Vertex Cover / Hitting Set over full cycle)
    bad_sets = (("all_comps", frozenset(comps)),)
    return TrustSystemModel(
        name=f"hard_symmetric_hs_n{n_roots}_s{subset_size}",
        components=comps,
        roots=roots,
        dependencies_by_component=deps,
        bad_sets=bad_sets,
    )


def make_hard_bdd_interleaved_threshold(n_pairs: int = 7) -> TrustSystemModel:
    """Cross-cutting interleaved clauses + threshold gate designed to inflate ROBDD size
    under poor/static ordering while MILP/Z3 remain compact.
    """
    n_roots = 2 * n_pairs
    roots = tuple(f"r_{i:02d}" for i in range(n_roots))
    # Pairwise cross-cutting OR gates (r_i | r_{i+n_pairs}) combined in a global k-of-n threshold
    pair_clauses = tuple(OrGate((VarGate(roots[i]), VarGate(roots[i + n_pairs]))) for i in range(n_pairs))
    # Also add opposite-order threshold condition
    cross_pairs = tuple(
        AndGate((VarGate(roots[i]), VarGate(roots[(2 * n_pairs - 1 - i)]))) for i in range(n_pairs)
    )
    top = AndGate((
        ThresholdGate(max(2, n_pairs - 1), pair_clauses),
        ThresholdGate(2, cross_pairs),
    ))
    return TrustSystemModel(
        name=f"hard_bdd_interleaved_p{n_pairs}",
        components=("c_main",),
        roots=roots,
        dependencies_by_component={"c_main": frozenset(roots)},
        bad_sets=(("main", frozenset({"c_main"})),),
        top_event_override=top,
        assumptions_satisfied=False,
        assumption_notes="Interleaved cross-variable thresholds (hard for static ROBDD ordering).",
    )


def make_common_mode_freq_model(seed: int, cm_freq: float, n_components: int = 8) -> TrustSystemModel:
    """Vary common-mode shared dependency frequency f_cm in {0.0, 0.25, 0.50}."""
    rng = random.Random(seed)
    comps = tuple(f"c_{i}" for i in range(n_components))
    local_roots = [f"r_loc_{i}" for i in range(n_components)]
    cm_roots = [f"r_cm_{j}" for j in range(4)]
    deps: Dict[str, FrozenSet[str]] = {}
    used_cm: set[str] = set()
    for i, c in enumerate(comps):
        s = {local_roots[i]}
        for cm in cm_roots:
            if rng.random() < cm_freq:
                s.add(cm)
                used_cm.add(cm)
        deps[c] = frozenset(s)
    bad_sets = (
        ("b0", frozenset(comps[:3])),
        ("b1", frozenset(comps[3:6])),
    )
    return TrustSystemModel(
        name=f"cm_freq_{cm_freq}_s{seed}",
        components=comps,
        roots=tuple(local_roots + sorted(used_cm)),
        dependencies_by_component=deps,
        bad_sets=bad_sets,
    )


def run_factor_sweeps(timeout_s: float = 3.0) -> Dict[str, Any]:
    """Run controlled sweeps across dev (30 seeds) and held-out (30 seeds) sets."""
    solvers = [
        StrictAILEEHypergraphSolver(),
        OptimizedHittingSetSolver(),
        MultiOrderingBDDSolver(),
        SMTZ3Solver(),
        MILPOptimizerSolver(),
    ]

    def eval_seed_family(models: Sequence[TrustSystemModel], label: str) -> Dict[str, Any]:
        by_solver: Dict[str, List[Dict[str, Any]]] = {s.name: [] for s in solvers}
        for m in models:
            for s in solvers:
                by_solver[s.name].append(_time_solver_repeated(s, m, repeats=2, timeout_s=timeout_s))
        summary: Dict[str, Any] = {"family": label, "instance_count": len(models), "solvers": {}}
        for sname, rows in by_solver.items():
            sup_rows = [r for r in rows if r["supported"] and not r["timed_out"]]
            summary["solvers"][sname] = {
                "supported_rate": round(sum(1 for r in rows if r["supported"]) / len(rows), 4),
                "timeout_rate": round(sum(1 for r in rows if r["timed_out"]) / len(rows), 4),
                "end_to_end_ms": _dist_stats([r["end_to_end_ms"] for r in sup_rows]),
                "construction_ms": _dist_stats([r["construction_ms"] for r in sup_rows]),
                "optimization_ms": _dist_stats([r["optimization_ms"] for r in sup_rows]),
                "verification_ms": _dist_stats([r["verification_ms"] for r in sup_rows]),
                "peak_memory_kb": _dist_stats([r["peak_memory_kb"] for r in sup_rows]),
                "representation_size": _dist_stats([float(r["representation_size"]) for r in sup_rows]),
            }
        return summary

    # 1. Dev vs Held-out 30+30 seed comparison across densities (p=0.15, 0.35, 0.60)
    dev_vs_heldout: List[Dict[str, Any]] = []
    for p in (0.15, 0.35, 0.60):
        dev_models = [make_seeded_random_monotone(s, n_components=8, n_roots=16, edge_prob=p, label=f"dev_p{p}") for s in DEV_SEEDS]
        held_models = [make_seeded_random_monotone(s, n_components=8, n_roots=16, edge_prob=p, label=f"held_p{p}") for s in HELDOUT_SEEDS]
        dev_vs_heldout.append(eval_seed_family(dev_models, f"dev_30seeds_p{p}"))
        dev_vs_heldout.append(eval_seed_family(held_models, f"heldout_30seeds_p{p}"))

    # 2. Component count sweep (|C| in {4, 8, 12, 16}, 30 seeds each)
    comp_sweep: List[Dict[str, Any]] = []
    for nc in (4, 8, 12, 16):
        models = [make_seeded_random_monotone(s, n_components=nc, n_roots=18, edge_prob=0.25, label=f"nc{nc}") for s in DEV_SEEDS]
        comp_sweep.append(eval_seed_family(models, f"components_n{nc}_30seeds"))

    # 3. Common-mode frequency sweep (f_cm in {0.0, 0.25, 0.50}, 30 seeds each)
    cm_sweep: List[Dict[str, Any]] = []
    for fcm in (0.0, 0.25, 0.50):
        models = [make_common_mode_freq_model(s, cm_freq=fcm, n_components=8) for s in DEV_SEEDS]
        cm_sweep.append(eval_seed_family(models, f"cm_freq_{fcm}_30seeds"))

    # 4. Dependency depth sweep (depth in {1, 2, 3, 4}, 30 seeds each)
    depth_sweep: List[Dict[str, Any]] = []
    for d in (1, 2, 3, 4):
        models = [make_nested_dag(s, depth=d, width=4) for s in DEV_SEEDS]
        depth_sweep.append(eval_seed_family(models, f"depth_{d}_30seeds"))

    # 5. Hard instances challenging OptimizedHittingSet and ROBDD
    hard_instances = [
        make_hard_symmetric_hitting_set(n_roots=18, subset_size=3),
        make_hard_symmetric_hitting_set(n_roots=24, subset_size=3),
        make_hard_bdd_interleaved_threshold(n_pairs=7),
        make_hard_bdd_interleaved_threshold(n_pairs=9),
        _make_general_gate_model(seed=0, n_roots=14),
    ]
    hard_results: List[Dict[str, Any]] = []
    for hm in hard_instances:
        row = {"scenario": hm.name, "n_roots": len(hm.roots), "solvers": {}}
        for s in solvers:
            row["solvers"][s.name] = _time_solver_repeated(s, hm, repeats=2, timeout_s=timeout_s)
        hard_results.append(row)

    return {
        "dev_vs_heldout_30seeds": dev_vs_heldout,
        "component_count_sweep": comp_sweep,
        "common_mode_freq_sweep": cm_sweep,
        "depth_sweep": depth_sweep,
        "hard_instances": hard_results,
    }


# ---------------------------------------------------------------------------
# Section 5: Expanded Cryptographic Failure Conditioning (Wallet vs L1)
# ---------------------------------------------------------------------------

def audit_expanded_crypto_conditioning() -> List[Dict[str, Any]]:
    """Separately evaluate wallet-side authorization vs Bitcoin L1 consensus spend
    under 7 distinct classical, PQ, and operational failure regimes.
    """
    # Operational roots for Domain A, Domain B, Domain R
    op_deps: Dict[str, FrozenSet[str]] = {
        "c_sign_A": frozenset({"d_host_A", "d_hsm_A", "d_admin_A"}),
        "c_pq": frozenset({"d_host_A", "d_hsm_A", "d_admin_A"}),
        "c_gov": frozenset({"d_host_A", "d_admin_A"}),
        "c_led_A": frozenset({"d_host_A", "d_admin_A"}),
        "c_I": frozenset({"d_host_B", "d_hsm_B", "d_admin_B"}),
        "c_sign_B_l1": frozenset({"d_host_B", "d_hsm_B", "d_admin_B"}),
        "c_R": frozenset({"d_host_R", "d_hsm_R", "d_admin_R"}),
    }

    # Two separate compromise targets:
    # 1. Wallet-side governed spend: {c_gov, c_pq, c_sign_A, c_I} OR {c_R, c_I}
    #    (Note: in v10.6+, governed spend needs Domain A governor + PQ + Domain B;
    #     L1 2-of-2 P2WSH spend needs ONLY {c_sign_A, c_sign_B_l1} regardless of governor/PQ!)
    wallet_bad = (
        ("wallet_governed_spend", frozenset({"c_gov", "c_pq", "c_sign_A", "c_I"})),
        ("wallet_policy_takeover", frozenset({"c_R", "c_I"})),
    )
    l1_bad = (
        ("l1_2of2_p2wsh_consensus_spend", frozenset({"c_sign_A", "c_sign_B_l1"})),
    )

    regimes = [
        ("all_crypto_secure", set(), False, "All classical ECDSA and PQC algorithms unforgeable."),
        ("single_classical_key_compromise_A", {"c_sign_A"}, False, "Single classical key priv_a stolen."),
        ("selected_classical_key_forgery_A", {"c_sign_A"}, False, "Selective forgery of pub_a only."),
        ("multiple_classical_key_compromise_AB", {"c_sign_A", "c_sign_B_l1"}, False, "Both classical keys priv_a & priv_b compromised."),
        ("algo_wide_ecdsa_forgery_pubkeys_exposed", {"c_sign_A", "c_sign_B_l1"}, False, "ECDSA broken globally and both pub_a, pub_b available on-chain/xpub."),
        ("algo_wide_ecdsa_forgery_pub_B_hidden", {"c_sign_A"}, False, "ECDSA broken globally, pub_a exposed, pub_b hidden behind unspent P2WSH hash (requires operational access to B to learn pub_b)."),
        ("individual_pqc_failure", {"c_pq"}, False, "ML-DSA/PQ component c_pq fails; classical ECDSA & Domain B intact."),
        ("combined_classical_pqc_and_shared_admin", {"c_sign_A", "c_sign_B_l1", "c_pq"}, True, "Classical + PQ fail AND Domain A/B share admin."),
    ]

    bdd = MultiOrderingBDDSolver()
    smt = SMTZ3Solver()
    out: List[Dict[str, Any]] = []

    for rname, free_comps, shared_admin, desc in regimes:
        cur_deps = dict(op_deps)
        if shared_admin:
            cur_deps = {
                c: ((ds - frozenset({"d_admin_A", "d_admin_B"})) | frozenset({"d_admin_shared"}))
                if c != "c_R"
                else ds
                for c, ds in cur_deps.items()
            }
        roots = tuple(sorted({d for ds in cur_deps.values() for d in ds}))

        def solve_target(target_bad, suffix: str) -> Tuple[int, Tuple[str, ...], bool]:
            rem_bad = []
            for lbl, mset in target_bad:
                rem = mset - free_comps
                if not rem:
                    # Target already completely satisfied by cryptographic capability alone -> kappa_op = 0!
                    return 0, (), True
                rem_bad.append((lbl, rem))
            m = TrustSystemModel(
                name=f"{rname}_{suffix}",
                components=tuple(sorted(cur_deps.keys())),
                roots=roots,
                dependencies_by_component=cur_deps,
                bad_sets=tuple(rem_bad),
            )
            rb = bdd.solve_min_cut(m)
            rs = smt.solve_min_cut(m)
            assert rb.kappa == rs.kappa
            return rb.kappa, rb.witness, bool(rs.certificate and rs.certificate.certificate_valid)

        w_k, w_wit, w_cert = solve_target(wallet_bad, "wallet")
        l1_k, l1_wit, l1_cert = solve_target(l1_bad, "l1")
        out.append({
            "regime": rname,
            "description": desc,
            "crypto_bypassed_components": sorted(free_comps),
            "wallet_side_kappa_op": w_k,
            "wallet_side_witness": list(w_wit),
            "l1_consensus_kappa_op": l1_k,
            "l1_consensus_witness": list(l1_wit),
            "certificates_valid": w_cert and l1_cert,
        })

    return out


# ---------------------------------------------------------------------------
# Section 6: Provenance, Completeness & Correlated Omission Audit
# ---------------------------------------------------------------------------

def audit_completeness_and_correlated_omissions() -> Dict[str, Any]:
    """Demonstrate that 0 unresolved recorded edges != verified deployment independence
    when model completeness or physical deployment verification is absent, and test
    correlated unrecorded omissions (hidden shared admin / supply chain / nested root).
    """
    # True underlying architecture has a hidden shared supply chain root across A, B, W1..3
    comps = ("c_gov", "c_I", "c_R")
    true_deps = {
        "c_gov": frozenset({"d_host_A", "d_hidden_supply_chain"}),
        "c_I": frozenset({"d_host_B", "d_hidden_supply_chain"}),
        "c_R": frozenset({"d_host_R"}),
    }
    bad_sets = (("spend", frozenset({"c_gov", "c_I"})), ("rot", frozenset({"c_R", "c_I"})))

    true_model = TrustSystemModel(
        name="true_with_hidden_supply_chain",
        components=comps,
        roots=("d_host_A", "d_host_B", "d_host_R", "d_hidden_supply_chain"),
        dependencies_by_component=true_deps,
        bad_sets=bad_sets,
    )

    # Incomplete inventory: omits `d_hidden_supply_chain` completely, yet marks all *recorded* edges OBSERVED!
    recorded_deps = {
        "c_gov": frozenset({"d_host_A"}),
        "c_I": frozenset({"d_host_B"}),
        "c_R": frozenset({"d_host_R"}),
    }
    recorded_edges = (
        ProvenancedEdge("c_gov", "d_host_A", DependencyProvenance.OBSERVED),
        ProvenancedEdge("c_I", "d_host_B", DependencyProvenance.OBSERVED),
        ProvenancedEdge("c_R", "d_host_R", DependencyProvenance.OBSERVED),
    )
    incomplete_model = TrustSystemModel(
        name="incomplete_all_recorded_observed",
        components=comps,
        roots=("d_host_A", "d_host_B", "d_host_R"),
        dependencies_by_component=recorded_deps,
        bad_sets=bad_sets,
    )

    bdd = MultiOrderingBDDSolver()
    true_kappa = bdd.solve_min_cut(true_model).kappa
    recorded_kappa = bdd.solve_min_cut(incomplete_model).kappa

    canon = CanonicalCompromiseModel.from_trust_model(incomplete_model, provenance_edges=recorded_edges)
    # Phase II guard returned True solely on recorded_edges!
    phase2_guard_allows, phase2_reason = canon.can_claim_verified_deployment_independence(recorded_kappa)

    # Phase III strict assurance gate requires BOTH 0 unresolved edges AND external completeness + physical audit:
    def strict_deployment_assurance_gate(
        canon_model: CanonicalCompromiseModel,
        kappa: int,
        model_completeness_verified: bool,
        physical_deployment_verified: bool,
    ) -> Tuple[bool, str]:
        ok, msg = canon_model.can_claim_verified_deployment_independence(kappa)
        if not ok:
            return False, msg
        if not model_completeness_verified:
            return False, "Blocked: model completeness against external infrastructure inventory is unverified."
        if not physical_deployment_verified:
            return False, "Blocked: physical/organizational deployment separation not independently verified."
        return True, "Verified deployment independence."

    p3_allowed, p3_reason = strict_deployment_assurance_gate(
        canon, recorded_kappa, model_completeness_verified=False, physical_deployment_verified=False
    )

    return {
        "true_kappa_with_correlated_omission": true_kappa,
        "recorded_kappa_without_omitted_root": recorded_kappa,
        "phase2_guard_false_positive_on_incomplete_observed_model": phase2_guard_allows,
        "phase2_reason": phase2_reason,
        "phase3_strict_gate_allowed": p3_allowed,
        "phase3_reason": p3_reason,
    }
