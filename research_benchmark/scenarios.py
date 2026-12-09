"""Phase 3 synthetic and reference architectures for comparative trust-domain benchmarking.

Covers:
1. Fully independent trust domains
2. Universal shared dependencies
3. Non-transitive dependency overlaps
4. Dense and sparse dependency structures (seeded)
5. Hidden common-mode roots (multi-hop DAG, seeded)
6. Nested dependencies (multi-layer DAG, seeded)
7. Recovery and administrative bypasses (non-monotone, outside hitting-set assumptions)
8. Conjunctive and threshold authorization (AND / k-of-n, outside OR-of-roots assumptions)
9. Increasing architectural complexity (scaling |R| and kappa)
"""

from __future__ import annotations

import random
from typing import Dict, FrozenSet, List, Sequence, Tuple

from .models import (
    AndGate,
    GateExpr,
    NotGate,
    OrGate,
    ThresholdGate,
    TrustSystemModel,
    VarGate,
)


def make_independent_domains(n_components: int = 6, roots_per_comp: int = 2, quorum_k: int = 3) -> TrustSystemModel:
    """Fully independent trust domains: disjoint S(c) -> kappa = quorum_k."""
    comps = tuple(f"c_{i}" for i in range(n_components))
    deps: Dict[str, FrozenSet[str]] = {}
    roots: List[str] = []
    for i, c in enumerate(comps):
        rs = [f"r_{i}_{j}" for j in range(roots_per_comp)]
        roots.extend(rs)
        deps[c] = frozenset(rs)
    # Minimal compromise set: any quorum_k components (or single fixed M of size quorum_k)
    bad_sets = (("quorum_breach", frozenset(comps[:quorum_k])),)
    return TrustSystemModel(
        name=f"independent_n{n_components}_k{quorum_k}",
        components=comps,
        roots=tuple(roots),
        dependencies_by_component=deps,
        bad_sets=bad_sets,
        assumptions_satisfied=True,
        assumption_notes="Disjoint trust domains; satisfies monotone OR-of-roots assumptions.",
    )


def make_universal_shared_dependency(n_components: int = 6, quorum_k: int = 3) -> TrustSystemModel:
    """Universal shared dependency r_univ across all components -> kappa = 1."""
    comps = tuple(f"c_{i}" for i in range(n_components))
    roots = ["r_univ"] + [f"r_{i}" for i in range(n_components)]
    deps = {c: frozenset({"r_univ", f"r_{i}"}) for i, c in enumerate(comps)}
    bad_sets = (("quorum_breach", frozenset(comps[:quorum_k])),)
    return TrustSystemModel(
        name=f"universal_shared_n{n_components}_k{quorum_k}",
        components=comps,
        roots=tuple(roots),
        dependencies_by_component=deps,
        bad_sets=bad_sets,
        assumptions_satisfied=True,
        assumption_notes="Universal shared root r_univ; satisfies monotone OR-of-roots assumptions.",
    )


def make_non_transitive_overlap(chain_len: int = 4) -> TrustSystemModel:
    """Chain u ~ v ~ w where adjacent components share a root, but endpoints do not.

    With M_bad = {{c_0, c_{chain_len-1}}}, pairwise transitive closure groups all components
    into one connected component (falsely predicting collapse), whereas true kappa = 2.
    """
    comps = tuple(f"c_{i}" for i in range(chain_len))
    roots = tuple(f"r_shared_{i}" for i in range(chain_len - 1)) + tuple(f"r_loc_{i}" for i in range(chain_len))
    deps: Dict[str, FrozenSet[str]] = {}
    for i, c in enumerate(comps):
        s = {f"r_loc_{i}"}
        if i > 0:
            s.add(f"r_shared_{i - 1}")
        if i < chain_len - 1:
            s.add(f"r_shared_{i}")
        deps[c] = frozenset(s)
    bad_sets = (("endpoint_collusion", frozenset({comps[0], comps[-1]})),)
    return TrustSystemModel(
        name=f"non_transitive_chain_{chain_len}",
        components=comps,
        roots=roots,
        dependencies_by_component=deps,
        bad_sets=bad_sets,
        assumptions_satisfied=True,
        assumption_notes="Non-transitive overlap chain; transitive closure over-collapses.",
    )


def make_seeded_random_monotone(
    seed: int,
    n_components: int = 8,
    n_roots: int = 14,
    edge_prob: float = 0.25,
    n_bad_sets: int = 3,
    bad_set_size: int = 3,
    label: str = "random",
) -> TrustSystemModel:
    """Seeded random monotone OR-of-roots architecture (dense or sparse)."""
    rng = random.Random(seed)
    comps = tuple(f"c_{i}" for i in range(n_components))
    roots = tuple(f"r_{j}" for j in range(n_roots))
    deps: Dict[str, FrozenSet[str]] = {}
    for c in comps:
        chosen = {r for r in roots if rng.random() < edge_prob}
        if not chosen:
            chosen.add(rng.choice(roots))
        deps[c] = frozenset(chosen)

    bad_sets_list: List[Tuple[str, FrozenSet[str]]] = []
    seen: set[FrozenSet[str]] = set()
    attempts = 0
    while len(bad_sets_list) < n_bad_sets and attempts < 50:
        attempts += 1
        m = frozenset(rng.sample(comps, min(bad_set_size, n_components)))
        if m not in seen:
            seen.add(m)
            bad_sets_list.append((f"bad_{len(bad_sets_list)}", m))

    return TrustSystemModel(
        name=f"{label}_n{n_components}_r{n_roots}_p{edge_prob}_s{seed}",
        components=comps,
        roots=roots,
        dependencies_by_component=deps,
        bad_sets=tuple(bad_sets_list),
        assumptions_satisfied=True,
        assumption_notes=f"Seeded random monotone ({label}, p={edge_prob}, seed={seed}).",
    )


def make_hidden_common_mode_dag(seed: int, n_components: int = 6, inject_hidden_root: bool = True) -> TrustSystemModel:
    """Multi-hop DAG where components depend on distinct intermediate services,
    which secretly converge on a hidden common-mode root `r_hidden_cm` if `inject_hidden_root=True`.
    """
    rng = random.Random(seed)
    comps = tuple(f"c_{i}" for i in range(n_components))
    mids = tuple(f"mid_{i}" for i in range(n_components))
    local_roots = tuple(f"r_loc_{i}" for i in range(n_components))
    roots = local_roots + (("r_hidden_cm",) if inject_hidden_root else ())

    direct: Dict[str, FrozenSet[str]] = {}
    for i, c in enumerate(comps):
        direct[c] = frozenset({mids[i]})
        mid_deps = {local_roots[i]}
        if inject_hidden_root:
            mid_deps.add("r_hidden_cm")
        # Add an extra deterministic/random intermediate hop
        if i > 0 and rng.random() < 0.3:
            mid_deps.add(local_roots[i - 1])
        direct[mids[i]] = frozenset(mid_deps)

    # Note: dependencies_by_component stores *direct* unflattened deps to test
    # whether solvers that fail to flatten DAGs miss `r_hidden_cm`!
    unflattened = {c: direct[c] for c in comps}
    bad_sets = (("dual_domain_breach", frozenset({comps[0], comps[1], comps[2]})),)
    return TrustSystemModel(
        name=f"hidden_cm_{'injected' if inject_hidden_root else 'clean'}_s{seed}",
        components=comps,
        roots=roots,
        dependencies_by_component=unflattened,
        direct_dependencies=direct,
        bad_sets=bad_sets,
        assumptions_satisfied=False,
        assumption_notes=(
            "Multi-hop DAG: requires transitive root flattening before hitting-set analysis; "
            "unflattened S(c) misses hidden common-mode root."
        ),
    )


def make_nested_dag(seed: int, depth: int = 3, width: int = 4) -> TrustSystemModel:
    """Seeded multi-layer nested DAG (depth layers of intermediate nodes -> roots)."""
    rng = random.Random(seed)
    comps = tuple(f"c_{i}" for i in range(width))
    roots = tuple(f"r_{i}" for i in range(width * 2))
    direct: Dict[str, FrozenSet[str]] = {}

    prev_layer = list(roots)
    for lvl in range(depth - 1, 0, -1):
        curr_layer = [f"L{lvl}_{i}" for i in range(width)]
        for node in curr_layer:
            k = rng.randint(1, min(3, len(prev_layer)))
            direct[node] = frozenset(rng.sample(prev_layer, k))
        prev_layer = curr_layer

    for i, c in enumerate(comps):
        k = rng.randint(1, min(2, len(prev_layer)))
        chosen = set(rng.sample(prev_layer, k))
        chosen.add(prev_layer[i % len(prev_layer)])
        direct[c] = frozenset(chosen)

    bad_sets = (
        ("pair_01", frozenset({comps[0], comps[1]})),
        ("pair_23", frozenset({comps[2], comps[3]})),
    )
    model = TrustSystemModel(
        name=f"nested_dag_d{depth}_w{width}_s{seed}",
        components=comps,
        roots=roots,
        dependencies_by_component={c: direct[c] for c in comps},
        direct_dependencies=direct,
        bad_sets=bad_sets,
        assumptions_satisfied=False,
        assumption_notes="Nested DAG; requires transitive flattening to roots.",
    )
    # Provide flattened version for ground-truth Top Event evaluation
    flat = model.flattened_dependencies()
    return TrustSystemModel(
        name=model.name,
        components=comps,
        roots=roots,
        dependencies_by_component=flat,
        direct_dependencies=direct,
        bad_sets=bad_sets,
        assumptions_satisfied=True,
        assumption_notes="Nested DAG (flattened S(c) provided alongside direct_dependencies).",
    )


def make_recovery_admin_bypass_counterexample() -> TrustSystemModel:
    """Counterexample C2: Non-monotone recovery/admin bypass (inhibitor gate).

    System compromises if:
      - (c_gov AND c_I) both fail, OR
      - c_R fails AND containment guard `r_guard` is NOT active (bypassed via `r_bypass` or ~r_guard).
    Specifically: T = (r_gov & r_I) | (r_R & ~r_guard).
    Here r_R alone triggers compromise when r_guard=0 (normal state: guard not tripped),
    or wait: if compromised_roots means attacker actions, suppose `r_guard` is an active
    integrity lock (`NotGate(VarGate("r_guard"))` = guard not bypassed).
    Even simpler non-monotone gate:
      T = (r_A & r_B) | (r_fault & NotGate(VarGate("r_tamper_alarm")))
    A hitting-set model cannot represent NotGate!
    """
    comps = ("c_A", "c_B", "c_fault", "c_alarm")
    roots = ("r_A", "r_B", "r_fault", "r_alarm")
    deps = {
        "c_A": frozenset({"r_A"}),
        "c_B": frozenset({"r_B"}),
        "c_fault": frozenset({"r_fault"}),
        "c_alarm": frozenset({"r_alarm"}),
    }
    bad_sets = (
        ("dual_AB", frozenset({"c_A", "c_B"})),
        ("fault_without_alarm", frozenset({"c_fault", "c_alarm"})),
    )
    top_override = OrGate(
        (
            AndGate((VarGate("r_A"), VarGate("r_B"))),
            AndGate((VarGate("r_fault"), NotGate(VarGate("r_alarm")))),
        )
    )
    return TrustSystemModel(
        name="counterexample_nonmonotone_bypass",
        components=comps,
        roots=roots,
        dependencies_by_component=deps,
        bad_sets=bad_sets,
        top_event_override=top_override,
        assumptions_satisfied=False,
        assumption_notes="Non-monotone inhibitor/bypass gate (NotGate); outside hitting-set & MOCUS assumptions.",
    )


def make_conjunctive_and_threshold_counterexample() -> TrustSystemModel:
    """Counterexample C1: Conjunctive (AND-of-roots) inside a component + 2-of-3 threshold gate.

    Component `c_enclave` has roots {r_hw, r_fw} but requires BOTH (r_hw AND r_fw) to compromise.
    Component `c_quorum` is a 2-of-3 threshold over {r_w1, r_w2, r_w3}.
    Hitting-set formulation treats S(c_enclave)={r_hw, r_fw} as OR -> falsely predicts kappa=1!
    True fault tree has kappa = 4 (2 from enclave + 2 from 2-of-3 quorum).
    """
    comps = ("c_enclave", "c_quorum")
    roots = ("r_hw", "r_fw", "r_w1", "r_w2", "r_w3")
    deps = {
        "c_enclave": frozenset({"r_hw", "r_fw"}),
        "c_quorum": frozenset({"r_w1", "r_w2", "r_w3"}),
    }
    bad_sets = (("enclave_and_quorum", frozenset({"c_enclave", "c_quorum"})),)
    comp_exprs: Dict[str, GateExpr] = {
        "c_enclave": AndGate((VarGate("r_hw"), VarGate("r_fw"))),
        "c_quorum": ThresholdGate(2, (VarGate("r_w1"), VarGate("r_w2"), VarGate("r_w3"))),
    }
    return TrustSystemModel(
        name="counterexample_conjunctive_threshold",
        components=comps,
        roots=roots,
        dependencies_by_component=deps,
        bad_sets=bad_sets,
        component_exprs=comp_exprs,
        assumptions_satisfied=False,
        assumption_notes="Conjunctive AND-of-roots + 2-of-3 threshold gate; outside OR-of-roots hitting-set assumptions.",
    )


def make_scaling_architecture(n_components: int, roots_per_comp: int = 3, bad_set_size: int = 4) -> TrustSystemModel:
    """Structured scaling architecture where kappa = bad_set_size and |R| = n_components * roots_per_comp."""
    comps = tuple(f"c_{i:02d}" for i in range(n_components))
    roots: List[str] = []
    deps: Dict[str, FrozenSet[str]] = {}
    for i, c in enumerate(comps):
        rs = [f"r_{i:02d}_{j}" for j in range(roots_per_comp)]
        roots.extend(rs)
        deps[c] = frozenset(rs)
    bad_sets = (("target_k_breach", frozenset(comps[:bad_set_size])),)
    return TrustSystemModel(
        name=f"scaling_c{n_components}_r{len(roots)}_k{bad_set_size}",
        components=comps,
        roots=tuple(roots),
        dependencies_by_component=deps,
        bad_sets=bad_sets,
        assumptions_satisfied=True,
        assumption_notes="Scaling benchmark with controlled |R| and kappa.",
    )
