"""Phase II modules: Dependency uncertainty/provenance, cryptographic conditioning, and external FTA benchmarks."""

from __future__ import annotations

import random
from typing import Any, Dict, FrozenSet, List, Sequence, Tuple

from .canonical import (
    CanonicalCompromiseModel,
    DependencyProvenance,
    ProvenancedEdge,
)
from .models import AndGate, GateExpr, NotGate, OrGate, ThresholdGate, TrustSystemModel, VarGate
from .solvers_phase2 import MultiOrderingBDDSolver, OptimizedHittingSetSolver, SMTZ3Solver


# ---------------------------------------------------------------------------
# 4. Dependency Uncertainty and Provenance
# ---------------------------------------------------------------------------

def build_provenanced_deployment_model(
    unresolved_fraction: float = 0.0,
    seed: int = 0,
) -> Tuple[TrustSystemModel, Tuple[ProvenancedEdge, ...]]:
    """Build AILEE target-separated deployment with explicit edge provenance tags."""
    rng = random.Random(seed)
    base_deps: Dict[str, FrozenSet[str]] = {
        "c_sign_A": frozenset({"d_host_A", "d_hsm_A", "d_admin_A"}),
        "c_pq": frozenset({"d_host_A", "d_hsm_A", "d_admin_A"}),
        "c_gov": frozenset({"d_host_A", "d_admin_A"}),
        "c_led_A": frozenset({"d_host_A", "d_admin_A"}),
        "c_I": frozenset({"d_host_B", "d_hsm_B", "d_admin_B"}),
        "c_parser_B": frozenset({"d_host_B", "d_admin_B"}),
        "c_led_B": frozenset({"d_host_B", "d_admin_B"}),
        "c_W1": frozenset({"d_host_W1", "d_hmac_1"}),
        "c_W2": frozenset({"d_host_W2", "d_hmac_2"}),
        "c_W3": frozenset({"d_host_W3", "d_hmac_3"}),
        "c_R": frozenset({"d_host_R", "d_hsm_R", "d_admin_R"}),
    }
    bad_sets = (
        ("dual_domain_governed_spend", frozenset({"c_gov", "c_I"})),
        ("dual_domain_policy_takeover", frozenset({"c_R", "c_I"})),
        ("dual_domain_watermark_reset", frozenset({"c_led_A", "c_led_B"})),
        ("l1_dual_key_extraction", frozenset({"c_sign_A", "c_I"})),
    )

    edges: List[ProvenancedEdge] = []
    for comp, ds in sorted(base_deps.items()):
        for d in sorted(ds):
            # Mark a controlled fraction as PROPOSED or UNKNOWN to test uncertainty bounds
            r = rng.random()
            if r < unresolved_fraction * 0.5:
                prov = DependencyProvenance.UNKNOWN
            elif r < unresolved_fraction:
                prov = DependencyProvenance.PROPOSED
            else:
                prov = DependencyProvenance.OBSERVED
            edges.append(ProvenancedEdge(source=comp, target=d, provenance=prov))

    roots = tuple(sorted({d for ds in base_deps.values() for d in ds}))
    model = TrustSystemModel(
        name=f"provenanced_deploy_u{int(unresolved_fraction * 100)}_s{seed}",
        components=tuple(sorted(base_deps.keys())),
        roots=roots,
        dependencies_by_component=base_deps,
        bad_sets=bad_sets,
    )
    return model, tuple(edges)


def evaluate_provenance_uncertainty(
    model: TrustSystemModel,
    edges: Sequence[ProvenancedEdge],
) -> Dict[str, Any]:
    """Compute optimistic vs conservative-completion kappa bounds and independence guard."""
    solver = MultiOrderingBDDSolver()
    canon = CanonicalCompromiseModel.from_trust_model(model, provenance_edges=edges)

    # Nominal (all stated edges)
    nom_res = solver.solve_min_cut(model, ordering="frequency_desc")
    kappa_nominal = nom_res.kappa

    # Optimistic: only OBSERVED + INFERRED edges (if a component loses all edges, keep 1 placeholder)
    obs_deps: Dict[str, FrozenSet[str]] = {}
    for c in model.components:
        kept = {
            e.target
            for e in edges
            if e.source == c and e.provenance in (DependencyProvenance.OBSERVED, DependencyProvenance.INFERRED)
        }
        if not kept:
            kept = {f"d_isolated_{c}"}
        obs_deps[c] = frozenset(kept)
    obs_roots = tuple(sorted({d for ds in obs_deps.values() for d in ds}))
    obs_model = TrustSystemModel(
        name=f"{model.name}_optimistic",
        components=model.components,
        roots=obs_roots,
        dependencies_by_component=obs_deps,
        bad_sets=model.bad_sets,
    )
    kappa_optimistic = solver.solve_min_cut(obs_model, ordering="frequency_desc").kappa

    # Conservative completion: any component with PROPOSED or UNKNOWN edge(s) could share
    # a common-mode root `d_unresolved_cm`.
    unresolved_comps = {
        e.source
        for e in edges
        if e.provenance in (DependencyProvenance.PROPOSED, DependencyProvenance.UNKNOWN)
    }
    cons_deps: Dict[str, FrozenSet[str]] = {
        c: (model.dependencies_by_component[c] | frozenset({"d_unresolved_cm"}))
        if c in unresolved_comps
        else model.dependencies_by_component[c]
        for c in model.components
    }
    cons_roots = tuple(sorted(set(model.roots) | ({"d_unresolved_cm"} if unresolved_comps else set())))
    cons_model = TrustSystemModel(
        name=f"{model.name}_conservative",
        components=model.components,
        roots=cons_roots,
        dependencies_by_component=cons_deps,
        bad_sets=model.bad_sets,
    )
    kappa_conservative = solver.solve_min_cut(cons_model, ordering="frequency_desc").kappa

    verified_indep, guard_reason = canon.can_claim_verified_deployment_independence(kappa_nominal)
    return {
        "model": model.name,
        "unresolved_component_count": len(unresolved_comps),
        "kappa_conservative_lower_bound": kappa_conservative,
        "kappa_nominal": kappa_nominal,
        "kappa_optimistic_upper_bound": kappa_optimistic,
        "verified_deployment_independence_allowed": verified_indep,
        "guard_reason": guard_reason,
    }


# ---------------------------------------------------------------------------
# 5. Cryptographic Failure Conditioning
# ---------------------------------------------------------------------------

def evaluate_crypto_failure_conditioning() -> List[Dict[str, Any]]:
    """Evaluate minimum additional operational compromises under distinct crypto regimes.

    Explicitly separates cryptographic capability assumptions (ECDSA forged, ML-DSA/SLH-DSA
    compromised) from operational/infrastructure compromises (hosts, HSMs, admins).
    """
    # Operational roots per component (excluding cryptographic algorithms)
    op_deps: Dict[str, FrozenSet[str]] = {
        "c_sign_A": frozenset({"d_host_A", "d_hsm_A", "d_admin_A"}),
        "c_pq": frozenset({"d_host_A", "d_hsm_A", "d_admin_A"}),
        "c_gov": frozenset({"d_host_A", "d_admin_A"}),
        "c_led_A": frozenset({"d_host_A", "d_admin_A"}),
        "c_I": frozenset({"d_host_B", "d_hsm_B", "d_admin_B"}),
        "c_parser_B": frozenset({"d_host_B", "d_admin_B"}),
        "c_led_B": frozenset({"d_host_B", "d_admin_B"}),
        "c_R": frozenset({"d_host_R", "d_hsm_R", "d_admin_R"}),
    }

    regimes = [
        {
            "regime": "all_crypto_secure",
            "classical_ecdsa_forged": False,
            "pqc_ml_dsa_compromised": False,
            "shared_admin": False,
            "description": "Classical ECDSA and post-quantum ML-DSA/SLH-DSA remain unforgeable.",
        },
        {
            "regime": "classical_ecdsa_forged",
            "classical_ecdsa_forged": True,
            "pqc_ml_dsa_compromised": False,
            "shared_admin": False,
            "description": "Adversary can forge classical ECDSA (c_sign_A bypassed); PQC & Domain B intact.",
        },
        {
            "regime": "pqc_ml_dsa_compromised",
            "classical_ecdsa_forged": False,
            "pqc_ml_dsa_compromised": True,
            "shared_admin": False,
            "description": "Individual PQ component c_pq compromised; classical ECDSA & Domain B intact.",
        },
        {
            "regime": "classical_and_pqc_compromised",
            "classical_ecdsa_forged": True,
            "pqc_ml_dsa_compromised": True,
            "shared_admin": False,
            "description": "Both c_sign_A and c_pq cryptographic assumptions fail; operational separation intact.",
        },
        {
            "regime": "classical_forged_plus_shared_admin",
            "classical_ecdsa_forged": True,
            "pqc_ml_dsa_compromised": False,
            "shared_admin": True,
            "description": "Classical ECDSA forged AND Domain A/B share organizational admin d_admin_shared.",
        },
    ]

    bdd = MultiOrderingBDDSolver()
    smt = SMTZ3Solver()
    results: List[Dict[str, Any]] = []

    for reg in regimes:
        cur_deps = dict(op_deps)
        if reg["shared_admin"]:
            cur_deps = {
                c: ((ds - frozenset({"d_admin_A", "d_admin_B"})) | frozenset({"d_admin_shared"}))
                if c in ("c_sign_A", "c_pq", "c_gov", "c_led_A", "c_I", "c_parser_B", "c_led_B")
                else ds
                for c, ds in cur_deps.items()
            }

        op_roots = tuple(sorted({d for ds in cur_deps.values() for d in ds}))

        def comp_gate(c: str) -> GateExpr:
            if c == "c_sign_A" and reg["classical_ecdsa_forged"]:
                # Cryptographic capability already compromises c_sign_A without operational cost
                # Represented by empty OR? Instead, evaluate M_bad with c_sign_A already satisfied!
                raise RuntimeError("Handled at bad_set projection")
            ds = sorted(cur_deps[c])
            return VarGate(ds[0]) if len(ds) == 1 else OrGate(tuple(VarGate(d) for d in ds))

        # Effective bad_sets after conditioning on cryptographic capabilities:
        # Note: L1 spend requires (c_sign_A AND c_I); governed spend requires (c_gov AND c_I);
        # policy takeover requires (c_R AND c_I); watermark reset requires (c_led_A AND c_led_B);
        # hybrid PQ+classical spend requires (c_sign_A AND c_pq AND c_I).
        raw_bad = [
            ("l1_dual_key_extraction", frozenset({"c_sign_A", "c_I"})),
            ("hybrid_crypto_spend", frozenset({"c_sign_A", "c_pq", "c_I"})),
            ("dual_domain_governed_spend", frozenset({"c_gov", "c_I"})),
            ("dual_domain_policy_takeover", frozenset({"c_R", "c_I"})),
            ("dual_domain_watermark_reset", frozenset({"c_led_A", "c_led_B"})),
        ]
        crypto_compromised = set()
        if reg["classical_ecdsa_forged"]:
            crypto_compromised.add("c_sign_A")
        if reg["pqc_ml_dsa_compromised"]:
            crypto_compromised.add("c_pq")

        conditioned_bad: List[Tuple[str, FrozenSet[str]]] = []
        for lbl, mset in raw_bad:
            rem = mset - crypto_compromised
            if rem:
                conditioned_bad.append((lbl, rem))

        model = TrustSystemModel(
            name=f"crypto_regime_{reg['regime']}",
            components=tuple(sorted(cur_deps.keys())),
            roots=op_roots,
            dependencies_by_component=cur_deps,
            bad_sets=tuple(conditioned_bad),
        )
        r_bdd = bdd.solve_min_cut(model, ordering="frequency_desc")
        r_smt = smt.solve_min_cut(model)
        results.append(
            {
                "regime": reg["regime"],
                "description": reg["description"],
                "crypto_compromised_components": sorted(crypto_compromised),
                "min_additional_operational_compromises_bdd": r_bdd.kappa,
                "min_additional_operational_compromises_smt": r_smt.kappa,
                "witness_operational_roots": list(r_bdd.witness),
                "certificate_valid_smt": r_smt.certificate.certificate_valid if r_smt.certificate else False,
            }
        )

    return results


# ---------------------------------------------------------------------------
# 6. Externally Sourced Benchmark Models (Literature Reliability Models)
# ---------------------------------------------------------------------------

def build_external_benchmark_models() -> List[TrustSystemModel]:
    """Standard fault-tree benchmark models adapted from reliability literature:
    1. Vesely et al. (1981), NUREG-0492 Fault Tree Handbook: Dual-Train Auxiliary Feedwater
       & Power System (redundant trains A/B, shared AC bus, DC control, 2-of-3 sensor trip).
    2. Rauzy (1993) style Non-Coherent Guarded Safety Interlock (with NotGate inhibitor).
    """
    # Model 1: NUREG-0492 inspired Dual-Train Redundant Pump + 2-of-3 Sensor Trip
    # Top Event: Both Train A and Train B fail OR 2-of-3 Sensor Trip fails
    # Train A fails if (Pump_A OR Valve_A OR AC_Bus_Shared)
    # Train B fails if (Pump_B OR Valve_B OR AC_Bus_Shared)
    # Note: Pump_A requires (Motor_A AND Seal_A) -> conjunctive!
    nureg_roots = (
        "r_motor_A", "r_seal_A", "r_valve_A",
        "r_motor_B", "r_seal_B", "r_valve_B",
        "r_ac_bus_shared",
        "r_sensor_1", "r_sensor_2", "r_sensor_3",
    )
    train_a = OrGate((
        AndGate((VarGate("r_motor_A"), VarGate("r_seal_A"))),
        VarGate("r_valve_A"),
        VarGate("r_ac_bus_shared"),
    ))
    train_b = OrGate((
        AndGate((VarGate("r_motor_B"), VarGate("r_seal_B"))),
        VarGate("r_valve_B"),
        VarGate("r_ac_bus_shared"),
    ))
    sensor_trip = ThresholdGate(2, (VarGate("r_sensor_1"), VarGate("r_sensor_2"), VarGate("r_sensor_3")))
    nureg_top = OrGate((AndGate((train_a, train_b)), sensor_trip))

    nureg_model = TrustSystemModel(
        name="external_nureg0492_dual_train_and_sensor",
        components=("c_train_A", "c_train_B", "c_sensor_trip"),
        roots=nureg_roots,
        dependencies_by_component={
            "c_train_A": frozenset({"r_motor_A", "r_seal_A", "r_valve_A", "r_ac_bus_shared"}),
            "c_train_B": frozenset({"r_motor_B", "r_seal_B", "r_valve_B", "r_ac_bus_shared"}),
            "c_sensor_trip": frozenset({"r_sensor_1", "r_sensor_2", "r_sensor_3"}),
        },
        bad_sets=(
            ("dual_train_loss", frozenset({"c_train_A", "c_train_B"})),
            ("sensor_trip_loss", frozenset({"c_sensor_trip"})),
        ),
        top_event_override=nureg_top,
        assumptions_satisfied=False,
        assumption_notes="External NUREG-0492 style dual-train + 2-of-3 threshold gate (true kappa=1 via r_ac_bus_shared).",
    )

    # Model 2: Non-coherent guarded interlock (Rauzy 1993 style)
    # Top = (Primary_1 & Primary_2) | (Interlock_Fault & ~Backup_Guard)
    rauzy_roots = ("r_p1", "r_p2", "r_interlock", "r_guard")
    rauzy_top = OrGate((
        AndGate((VarGate("r_p1"), VarGate("r_p2"))),
        AndGate((VarGate("r_interlock"), NotGate(VarGate("r_guard")))),
    ))
    rauzy_model = TrustSystemModel(
        name="external_rauzy1993_noncoherent_interlock",
        components=("c_p1", "c_p2", "c_interlock", "c_guard"),
        roots=rauzy_roots,
        dependencies_by_component={
            "c_p1": frozenset({"r_p1"}),
            "c_p2": frozenset({"r_p2"}),
            "c_interlock": frozenset({"r_interlock"}),
            "c_guard": frozenset({"r_guard"}),
        },
        bad_sets=(("primary_dual", frozenset({"c_p1", "c_p2"})),),
        top_event_override=rauzy_top,
        assumptions_satisfied=False,
        assumption_notes="External non-coherent fault tree with inhibitor gate ~r_guard (true min assignment weight=1).",
    )

    return [nureg_model, rauzy_model]
