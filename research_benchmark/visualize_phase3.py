"""Generate Phase III comparative audit visualizations."""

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
        Path("benchmarks/comparative_trust_domain_phase3_results.json").read_text(encoding="utf-8")
    )
    out_dir = Path("benchmarks/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 150})

    # 1. Hard instances & Dev vs Held-out comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    dh = data["hardened_factor_sweeps"]["dev_vs_heldout_30seeds"]
    # Plot p=0.35 dev vs heldout median with error bars (IQR)
    dev35 = next(x for x in dh if x["family"] == "dev_30seeds_p0.35")
    held35 = next(x for x in dh if x["family"] == "heldout_30seeds_p0.35")
    s_keys = ["optimized_hitting_set", "ailee_hypergraph_strict", "bdd_fta_phase2", "milp_highs", "smt_z3"]
    s_labels = ["Opt. HS", "AILEE", "ROBDD", "HiGHS MILP", "Z3 SMT"]
    x = np.arange(len(s_keys))
    w = 0.35
    ax1.bar(x - w / 2, [dev35["solvers"][k]["end_to_end_ms"]["median"] for k in s_keys], width=w, label="Dev (30 seeds)")
    ax1.bar(x + w / 2, [held35["solvers"][k]["end_to_end_ms"]["median"] for k in s_keys], width=w, label="Held-out (30 seeds)")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(s_labels, rotation=15)
    ax1.set_ylabel("Median End-to-End Time (ms, log)")
    ax1.set_title("Dev vs. Held-Out Generalization (p=0.35, 30+30 Seeds)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend()

    hard = data["hardened_factor_sweeps"]["hard_instances"]
    h_pick = [
        next(h for h in hard if h["scenario"] == "hard_symmetric_hs_n24_s3"),
        next(h for h in hard if h["scenario"] == "hard_bdd_interleaved_p9"),
    ]
    hx = np.arange(len(h_pick))
    hw = 0.16
    for idx, (k, lbl) in enumerate(zip(s_keys, s_labels)):
        vals = []
        for h in h_pick:
            v = h["solvers"][k]
            vals.append(v["end_to_end_ms"] if v["supported"] else 0.05)
        ax2.bar(hx + (idx - 2) * hw, vals, width=hw, label=lbl)
    ax2.set_yscale("log")
    ax2.set_xticks(hx)
    ax2.set_xticklabels(["Symmetric 3-Uniform HS\n(|R|=24, k=8)", "Interleaved Threshold\n(|R|=18, k=8)"])
    ax2.set_ylabel("Median End-to-End Time (ms, log)")
    ax2.set_title("Hard Instances: Where Each Solver Family Degrades")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "phase3_dev_vs_heldout_and_hard.png")
    plt.close(fig)

    # 2. Wallet vs L1 Crypto Failure Conditioning
    crypto = data["expanded_crypto_conditioning"]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    cx = np.arange(len(crypto))
    c_labels = [
        "All\nSecure",
        "1 Key\nStolen",
        "Sel.\nECDSA",
        "2 Keys\nStolen",
        "ECDSA\n(Exposed)",
        "ECDSA\n(Hidden B)",
        "PQ\nFail",
        "ECDSA+PQ\n+Admin",
    ]
    w_vals = [r["wallet_side_kappa_op"] for r in crypto]
    l1_vals = [r["l1_consensus_kappa_op"] for r in crypto]
    ax.bar(cx - 0.18, w_vals, width=0.35, label="Wallet-Side Governed Path (kappa_op)")
    ax.bar(cx + 0.18, l1_vals, width=0.35, label="Bitcoin L1 2-of-2 P2WSH Consensus (kappa_op)")
    ax.set_xticks(cx)
    ax.set_xticklabels(c_labels, fontsize=8.5)
    ax.set_ylabel("Min Additional Operational Compromises (kappa_op)")
    ax.set_ylim(0, 2.6)
    ax.set_title("Wallet-Side Policy vs. Layer-1 Consensus Under Cryptographic Failure Regimes")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "phase3_wallet_vs_l1_crypto.png")
    plt.close(fig)

    print("Generated Phase III figures in benchmarks/figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
