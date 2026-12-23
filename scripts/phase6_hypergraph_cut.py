"""Executable dependency-hypergraph cut solver for AILEE wallet governance (v10.6.1).

Directly implements Definition 1 of the JCEN manuscript:
  Phi(d) = { c in C : d in S(c) }
  kappa  = min { |D'| : D' <= R, exists M in M_bad with M <= union_{d in D'} Phi(d) }

Also demonstrates non-transitivity of pairwise dependency overlap (u ~ v and v ~ w
without u ~ w) and solves exact minimal covering cuts / hitting sets across:
  1. Baseline v10.5.0 shared-host architecture (kappa_host = 1)
  2. v10.6.0 offline localhost IPC prototype over all dependencies (kappa_host = 1)
  3. v10.6.0 localhost protocol graph with shared workstation root pruned (kappa_model = 2)
  4. Target separated multi-host/HSM deployment (kappa_deploy = 2)
  5. Diagnostic negative control injecting a shared cloud IAM dependency (collapses to 1)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import time
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

COMPONENTS: Tuple[str, ...] = (
    "c_sign_A",
    "c_pq",
    "c_gov",
    "c_led_A",
    "c_I",
    "c_parser_B",
    "c_led_B",
    "c_W1",
    "c_W2",
    "c_W3",
    "c_R",
)

BAD_SETS_V10_5: Tuple[Tuple[str, FrozenSet[str]], ...] = (
    ("unilateral_host_exec_bypass", frozenset({"c_gov"})),
    ("forged_spend_quorum", frozenset({"c_sign_A", "c_pq", "c_I"})),
    ("unilateral_recovery_rotation", frozenset({"c_R"})),
    ("ledger_and_witness_rollback", frozenset({"c_led_A", "c_W1", "c_W2"})),
)

BAD_SETS_V10_6: Tuple[Tuple[str, FrozenSet[str]], ...] = (
    ("dual_domain_governed_spend", frozenset({"c_gov", "c_I"})),
    ("dual_domain_policy_takeover", frozenset({"c_R", "c_I"})),
    ("dual_domain_watermark_reset", frozenset({"c_led_A", "c_led_B"})),
)

BAD_SETS_DEPLOY: Tuple[Tuple[str, FrozenSet[str]], ...] = BAD_SETS_V10_6 + (
    ("l1_dual_key_extraction", frozenset({"c_sign_A", "c_I"})),
)


@dataclass(frozen=True)
class TopologySpec:
    name: str
    dependencies_by_component: Mapping[str, FrozenSet[str]]
    bad_sets: Tuple[Tuple[str, FrozenSet[str]], ...]
    prune_dependencies: FrozenSet[str] = frozenset()


def check_pairwise_non_transitivity() -> Dict[str, object]:
    """Explicit counterexample proving u ~ v and v ~ w need not imply u ~ w."""
    dep_sets = {
        "u": frozenset({"d_1"}),
        "v": frozenset({"d_1", "d_2"}),
        "w": frozenset({"d_2"}),
    }

    def rel(a: str, b: str) -> bool:
        return bool(dep_sets[a] & dep_sets[b])

    uv = rel("u", "v")
    vw = rel("v", "w")
    uw = rel("u", "w")
    return {
        "counterexample": {k: sorted(v) for k, v in dep_sets.items()},
        "u_rel_v": uv,
        "v_rel_w": vw,
        "u_rel_w": uw,
        "is_transitive": not (uv and vw and not uw),
    }


def solve_topology_cut(spec: TopologySpec) -> Dict[str, object]:
    """Compute exact blast-radius hyperedges Phi(d) and minimum hitting/covering cut kappa."""
    t0 = time.perf_counter()
    active_deps_by_comp: Dict[str, FrozenSet[str]] = {}
    all_deps: Set[str] = set()
    for comp in COMPONENTS:
        filtered = frozenset(spec.dependencies_by_component[comp] - spec.prune_dependencies)
        if not filtered:
            raise ValueError(f"Component {comp} has empty dependency set in {spec.name}")
        active_deps_by_comp[comp] = filtered
        all_deps.update(filtered)

    sorted_deps = sorted(all_deps)
    phi: Dict[str, FrozenSet[str]] = {
        dep: frozenset(comp for comp, ds in active_deps_by_comp.items() if dep in ds)
        for dep in sorted_deps
    }

    min_k: Optional[int] = None
    minimal_cuts: List[Dict[str, object]] = []
    for k in range(1, len(sorted_deps) + 1):
        found_at_k: List[Dict[str, object]] = []
        for comb in itertools.combinations(sorted_deps, k):
            blast: Set[str] = set()
            for d in comb:
                blast.update(phi[d])
            covered = [label for label, mset in spec.bad_sets if mset.issubset(blast)]
            if covered:
                found_at_k.append(
                    {
                        "root_cut": list(comb),
                        "covered_compromise_sets": covered,
                        "blast_radius": sorted(blast),
                    }
                )
        if found_at_k:
            min_k = k
            minimal_cuts = found_at_k
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if min_k is None:
        raise RuntimeError(f"No covering cut found for {spec.name}")

    return {
        "name": spec.name,
        "component_count": len(COMPONENTS),
        "root_dependency_count": len(sorted_deps),
        "pruned_dependencies": sorted(spec.prune_dependencies),
        "minimum_cut_kappa": min_k,
        "minimal_cut_count": len(minimal_cuts),
        "minimal_cuts": minimal_cuts,
        "hyperedges_phi": {d: sorted(cs) for d, cs in phi.items()},
        "solve_ms": round(elapsed_ms, 4),
    }


def build_reference_topologies() -> Sequence[TopologySpec]:
    v10_5_map = {
        "c_sign_A": frozenset({"d_host", "d_py_lib", "d_key_A"}),
        "c_pq": frozenset({"d_host", "d_py_lib", "d_key_pq"}),
        "c_gov": frozenset({"d_host", "d_py_lib", "d_disk"}),
        "c_led_A": frozenset({"d_host", "d_py_lib", "d_disk"}),
        "c_I": frozenset({"d_host", "d_py_lib", "d_key_I"}),
        "c_parser_B": frozenset({"d_host", "d_py_lib", "d_disk"}),
        "c_led_B": frozenset({"d_host", "d_py_lib", "d_disk"}),
        "c_W1": frozenset({"d_host", "d_disk", "d_wit_key_1"}),
        "c_W2": frozenset({"d_host", "d_disk", "d_wit_key_2"}),
        "c_W3": frozenset({"d_host", "d_disk", "d_wit_key_3"}),
        "c_R": frozenset({"d_key_R", "d_admin_R"}),
    }

    v10_6_localhost_map = {
        "c_sign_A": frozenset({"d_ws", "d_ipc_sigA", "d_key_A"}),
        "c_pq": frozenset({"d_ws", "d_ipc_sigPQ", "d_key_pq"}),
        "c_gov": frozenset({"d_ws", "d_proc_A"}),
        "c_led_A": frozenset({"d_ws", "d_proc_A"}),
        "c_I": frozenset({"d_ws", "d_proc_B", "d_key_B"}),
        "c_parser_B": frozenset({"d_ws", "d_proc_B"}),
        "c_led_B": frozenset({"d_ws", "d_proc_B"}),
        "c_W1": frozenset({"d_ws", "d_proc_W1", "d_hmac_1"}),
        "c_W2": frozenset({"d_ws", "d_proc_W2", "d_hmac_2"}),
        "c_W3": frozenset({"d_ws", "d_proc_W3", "d_hmac_3"}),
        "c_R": frozenset({"d_key_R", "d_admin_R"}),
    }

    target_deploy_map = {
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
        "c_R": frozenset({"d_hsm_R", "d_admin_R"}),
    }

    shared_cloud_iam_map = {
        k: (v | frozenset({"d_cloud_IAM"})) if k in ("c_gov", "c_I", "c_led_A", "c_led_B") else v
        for k, v in target_deploy_map.items()
    }

    return (
        TopologySpec("v10_5_baseline_shared_host", v10_5_map, BAD_SETS_V10_5),
        TopologySpec("v10_6_localhost_ipc_full", v10_6_localhost_map, BAD_SETS_V10_6),
        TopologySpec(
            "v10_6_localhost_pruned_protocol",
            v10_6_localhost_map,
            BAD_SETS_V10_6,
            prune_dependencies=frozenset({"d_ws"}),
        ),
        TopologySpec("target_separated_deployment", target_deploy_map, BAD_SETS_V10_6),
        TopologySpec("diagnostic_shared_cloud_iam_collapse", shared_cloud_iam_map, BAD_SETS_V10_6),
    )


def build_deployment_gate_topologies() -> Sequence[TopologySpec]:
    """Model Section 6 target-deployment architectures and common-mode collapse controls."""
    separated = {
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

    shared_cloud_iam = {
        k: (v | frozenset({"d_cloud_IAM"})) if k in ("c_gov", "c_I", "c_led_A", "c_led_B") else v
        for k, v in separated.items()
    }

    software_runtime_components = {
        "c_sign_A",
        "c_pq",
        "c_gov",
        "c_led_A",
        "c_I",
        "c_parser_B",
        "c_led_B",
        "c_W1",
        "c_W2",
        "c_W3",
    }
    shared_supply_chain = {
        k: (v | frozenset({"d_supply_chain"})) if k in software_runtime_components else v
        for k, v in separated.items()
    }

    domain_ab_components = {
        "c_sign_A",
        "c_pq",
        "c_gov",
        "c_led_A",
        "c_I",
        "c_parser_B",
        "c_led_B",
    }
    shared_admin = {
        k: (
            (v - frozenset({"d_admin_A", "d_admin_B"})) | frozenset({"d_admin_shared"})
            if k in domain_ab_components
            else v
        )
        for k, v in separated.items()
    }

    hsm_components = {"c_sign_A", "c_pq", "c_I", "c_R"}
    shared_hsm_vendor = {
        k: (
            (v - frozenset({"d_hsm_A", "d_hsm_B", "d_hsm_R"})) | frozenset({"d_hsm_shared"})
            if k in hsm_components
            else v
        )
        for k, v in separated.items()
    }

    return (
        TopologySpec("deploy_separated_isolated", separated, BAD_SETS_DEPLOY),
        TopologySpec("deploy_diagnostic_shared_cloud_iam", shared_cloud_iam, BAD_SETS_DEPLOY),
        TopologySpec("deploy_diagnostic_shared_supply_chain", shared_supply_chain, BAD_SETS_DEPLOY),
        TopologySpec("deploy_diagnostic_shared_admin", shared_admin, BAD_SETS_DEPLOY),
        TopologySpec("deploy_diagnostic_shared_hsm_vendor", shared_hsm_vendor, BAD_SETS_DEPLOY),
    )


def run_deployment_analysis() -> Dict[str, object]:
    """Solve exact minimal cuts for Section 6 target-deployment architectures."""
    topologies = [solve_topology_cut(spec) for spec in build_deployment_gate_topologies()]
    summary = {t["name"]: t["minimum_cut_kappa"] for t in topologies}
    expected = {
        "deploy_separated_isolated": 2,
        "deploy_diagnostic_shared_cloud_iam": 1,
        "deploy_diagnostic_shared_supply_chain": 1,
        "deploy_diagnostic_shared_admin": 1,
        "deploy_diagnostic_shared_hsm_vendor": 1,
    }
    return {
        "protocol": "phase6-deployment-hypergraph-cut/v1",
        "scope": "modeled under stated physical/HSM/administrative separation axioms",
        "all_expected_cuts_matched": summary == expected,
        "summary_cuts": summary,
        "topologies": topologies,
    }


def run_analysis() -> Dict[str, object]:
    non_trans = check_pairwise_non_transitivity()
    topologies = [solve_topology_cut(spec) for spec in build_reference_topologies()]
    summary = {t["name"]: t["minimum_cut_kappa"] for t in topologies}
    expected_cuts = {
        "v10_5_baseline_shared_host": 1,
        "v10_6_localhost_ipc_full": 1,
        "v10_6_localhost_pruned_protocol": 2,
        "target_separated_deployment": 2,
        "diagnostic_shared_cloud_iam_collapse": 1,
    }
    return {
        "protocol": "phase6-dependency-hypergraph-cut/v1",
        "non_transitivity_check": non_trans,
        "all_expected_cuts_matched": summary == expected_cuts and not non_trans["is_transitive"],
        "summary_cuts": summary,
        "topologies": topologies,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute dependency-hypergraph minimum cuts.")
    parser.add_argument("--json-out", type=Path, help="Optional JSON output path.")
    args = parser.parse_args()
    report = run_analysis()
    rendered = json.dumps(report, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["all_expected_cuts_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
