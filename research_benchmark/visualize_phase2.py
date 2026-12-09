"""Generate Phase II comparative visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    data: Dict[str, Any] = json.loads(
        Path("benchmarks/comparative_trust_domain_phase2_results.json").read_text(encoding="utf-8")
    )
    out_dir = Path("benchmarks/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

    # 1. Phase II scaling sweep (5 backends)
    sc = data["scaling_sweep"]
    labels = [f"|R|={r['n_roots']}\n(k={r['true_kappa']})" for r in sc]
    x = np.arange(len(labels))
    solvers = [
        ("optimized_hitting_set", "Optimized Hitting Set (B&B)"),
        ("bdd_frequency_desc", "ROBDD (frequency_desc)"),
        ("milp_highs", "HiGHS 0-1 MILP"),
        ("smt_z3", "Z3 SMT + Unsat Cert"),
        ("ailee_hypergraph_strict", "AILEE Hypergraph (Combinations)"),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for key, label in solvers:
        ys = [max(r["solvers"][key]["end_to_end_ms"], 1e-3) for r in sc]
        ax.plot(x, ys, marker="o", linewidth=2, label=label)
    ax.axhline(3000.0, color="red", linestyle=":", linewidth=1.2, label="Timeout (3000 ms)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("End-to-End Latency (ms, log scale)")
    ax.set_title("Phase II Scaling: Optimized HS, ROBDD, HiGHS MILP, Z3 SMT vs. AILEE")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "phase2_scaling_comparison.png")
    plt.close(fig)

    # 2. BDD Variable Orderings across densities
    dens = data["density_and_bdd_orderings"]
    d_labels = [f"p={r['edge_prob']}" for r in dens]
    dx = np.arange(len(d_labels))
    ords = ["bdd_lexicographic", "bdd_frequency_desc", "bdd_min_clause_first", "bdd_top_down_dfs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    w = 0.18
    for idx, o in enumerate(ords):
        ms_vals = [r["solvers"][o]["end_to_end_ms"]["mean"] for r in dens]
        node_vals = [r["solvers"][o]["representation_size"]["mean"] for r in dens]
        ax1.bar(dx + (idx - 1.5) * w, ms_vals, width=w, label=o.replace("bdd_", ""))
        ax2.bar(dx + (idx - 1.5) * w, node_vals, width=w, label=o.replace("bdd_", ""))
    ax1.set_xticks(dx)
    ax1.set_xticklabels(d_labels)
    ax1.set_ylabel("Mean End-to-End Time (ms)")
    ax1.set_title("ROBDD Latency by Variable Ordering")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    ax2.set_xticks(dx)
    ax2.set_xticklabels(d_labels)
    ax2.set_ylabel("Mean BDD Node Count")
    ax2.set_title("ROBDD Size by Variable Ordering")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "phase2_bdd_orderings.png")
    plt.close(fig)

    # 3. Provenance uncertainty & Crypto conditioning
    unc = data["provenance_uncertainty_bounds"]
    ux = np.arange(len(unc))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    ax1.plot(ux, [r["kappa_conservative_lower_bound"] for r in unc], marker="v", linewidth=2, label="Conservative LB")
    ax1.plot(ux, [r["kappa_nominal"] for r in unc], marker="o", linewidth=2, label="Nominal")
    ax1.plot(ux, [r["kappa_optimistic_upper_bound"] for r in unc], marker="^", linestyle="--", linewidth=2, label="Optimistic UB")
    ax1.set_xticks(ux)
    ax1.set_xticklabels([f"{int(u * 100)}%" for u in (0.0, 0.15, 0.35, 0.60)])
    ax1.set_xlabel("Unresolved Dependency Fraction (PROPOSED / UNKNOWN)")
    ax1.set_ylabel("Compromise Cut Bound (kappa)")
    ax1.set_ylim(0, 3)
    ax1.set_title("Uncertainty Bounds vs. Unresolved Provenance")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    cry = data["cryptographic_failure_conditioning"]
    cx = np.arange(len(cry))
    c_labels = ["All\nSecure", "ECDSA\nForged", "PQ\nComp.", "ECDSA+PQ\nComp.", "ECDSA+\nSharedAdm"]
    ax2.bar(cx, [r["min_additional_operational_compromises_bdd"] for r in cry], color="#2b6cb0")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(c_labels, fontsize=8.5)
    ax2.set_ylabel("Min Additional Operational Compromises")
    ax2.set_ylim(0, 3)
    ax2.set_title("Operational Resilience Under Crypto Failure Regimes")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "phase2_uncertainty_and_crypto.png")
    plt.close(fig)

    print("Generated Phase II figures in benchmarks/figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
