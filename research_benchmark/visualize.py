"""Generate publication-grade visualizations from comparative benchmark JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_figures(json_path: Path, out_dir: Path) -> List[Path]:
    data: Dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
    })

    # 1. Runtime scaling (min-cut task)
    scaling = data["scaling_min_cut"]
    labels = [f"|R|={r['n_roots']}\n(k={r['true_kappa']})" for r in scaling]
    x = np.arange(len(labels))
    solvers = ["bdd_fta", "cmf_model", "fault_tree_mcs", "ailee_hypergraph"]
    names = {
        "bdd_fta": "BDD FTA (O(|BDD|) DP)",
        "cmf_model": "CMF (Equivalence-Reduced)",
        "fault_tree_mcs": "Fault-Tree MOCUS (Bounded)",
        "ailee_hypergraph": "AILEE Hypergraph (Combinations)",
    }

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for s in solvers:
        ys = [max(r["solvers"][s]["runtime_ms"], 1e-3) for r in scaling]
        ax.plot(x, ys, marker="o", linewidth=2, label=names[s])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Runtime (ms, log scale)")
    ax.set_title("Minimum-Cut Scaling: AILEE Combinations vs. BDD, CMF, and Bounded MOCUS")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    p1 = out_dir / "runtime_scaling_min_cut.png"
    fig.savefig(p1)
    plt.close(fig)
    generated.append(p1)

    # 2. Representation size comparison
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    width = 0.2
    for idx, s in enumerate(solvers):
        ys = [r["solvers"][s]["representation_size"] for r in scaling]
        ax.bar(x + (idx - 1.5) * width, ys, width=width, label=names[s])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Representation Size (nodes / cuts / classes, log)")
    ax.set_title("Representation Size Scaling Across Exact Solvers")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    p2 = out_dir / "representation_size_comparison.png"
    fig.savefig(p2)
    plt.close(fig)
    generated.append(p2)

    # 3. Accuracy & failure modes across seeded families
    fams = data["seeded_summaries"]
    fam_labels = [
        "Sparse\nMonotone",
        "Dense\nMonotone",
        "Hidden CM\n(Unflattened)",
        "Hidden CM\n(Flattened)",
        "Nested DAG\n(Flattened)",
    ]
    eval_solvers = ["ailee_hypergraph", "bdd_fta", "cmf_model", "fault_tree_mcs", "dep_graph_reachability"]
    eval_names = {
        "ailee_hypergraph": "AILEE Hypergraph",
        "bdd_fta": "BDD FTA",
        "cmf_model": "CMF Model",
        "fault_tree_mcs": "Fault-Tree MOCUS",
        "dep_graph_reachability": "Dep Graph Reachability",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    fx = np.arange(len(fam_labels))
    w = 0.15
    for idx, s in enumerate(eval_solvers):
        matches = [f["solvers"][s]["kappa_match_rate"] * 100.0 for f in fams]
        ax1.bar(fx + (idx - 2) * w, matches, width=w, label=eval_names[s])
    ax1.set_xticks(fx)
    ax1.set_xticklabels(fam_labels, fontsize=8.5)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Ground-Truth Kappa Agreement (%)")
    ax1.set_title("Exact Kappa Agreement (20 Seeds / Family)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    for idx, s in enumerate(eval_solvers):
        err = [
            (f["solvers"][s]["false_independence_rate"] + f["solvers"][s]["false_collapse_rate"]) * 100.0
            for f in fams
        ]
        ax2.bar(fx + (idx - 2) * w, err, width=w, label=eval_names[s])
    ax2.set_xticks(fx)
    ax2.set_xticklabels(fam_labels, fontsize=8.5)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("False Independence + False Collapse (%)")
    ax2.set_title("Structural Misclassification Rate")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p3 = out_dir / "accuracy_and_failure_modes.png"
    fig.savefig(p3)
    plt.close(fig)
    generated.append(p3)

    # 4. Sensitivity to missing dependencies
    sens = data["sensitivity_missing_deps"]
    drops = [f"{int(r['drop_prob'] * 100)}%" for r in sens]
    over_rates = [r["kappa_overestimate_rate"] * 100.0 for r in sens]
    missed_k1 = [r["k1_missed_rate"] * 100.0 for r in sens]
    sx = np.arange(len(drops))

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.bar(sx - 0.18, over_rates, width=0.35, label="Kappa Overestimate Rate (%)")
    ax.bar(sx + 0.18, missed_k1, width=0.35, label="Missed Kappa=1 Collapse Rate (%)")
    ax.set_xticks(sx)
    ax.set_xticklabels(drops)
    ax.set_xlabel("Randomly Omitted Dependency Edges")
    ax.set_ylabel("Error Rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Sensitivity to Incomplete Dependency Specification (20 Seeds)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    p4 = out_dir / "sensitivity_missing_deps.png"
    fig.savefig(p4)
    plt.close(fig)
    generated.append(p4)

    return generated


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate comparative trust-domain benchmark plots.")
    parser.add_argument("--json-in", type=Path, default=Path("benchmarks/comparative_trust_domain_results.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/figures"))
    args = parser.parse_args()
    paths = generate_figures(args.json_in, args.out_dir)
    for p in paths:
        print(f"Generated {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
