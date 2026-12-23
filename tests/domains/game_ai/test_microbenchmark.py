# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Offline deterministic microbenchmark for evaluate_game_action.

Timing calls (time.perf_counter_ns) are strictly confined to this test harness
and never exist inside ailee/domains/game_ai/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

from ailee.domains.game_ai import (
    ActionProposal,
    EvaluationContext,
    IdentityContext,
    ObservationScope,
    Verdict,
    WorldRulesSnapshot,
    canonical_sha256,
    evaluate_game_action,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "ailee" / "domains" / "game_ai" / "fixtures"


def _percentile(sorted_ns, pct: float) -> float:
    idx = min(len(sorted_ns) - 1, max(0, math.ceil(pct * len(sorted_ns)) - 1))
    return sorted_ns[idx] / 1_000.0  # microseconds


def test_deterministic_evaluator_microbenchmark():
    allow_raw = json.loads((FIXTURES_DIR / "baseline_allow.json").read_text(encoding="utf-8"))[
        "scenarios"
    ]
    adv_raw = json.loads(
        (FIXTURES_DIR / "adversarial_invariants.json").read_text(encoding="utf-8")
    )["scenarios"]

    allow_items = [
        (
            IdentityContext.from_dict(s["inputs"]["identity"]),
            ObservationScope.from_dict(s["inputs"]["observation"]),
            WorldRulesSnapshot.from_dict(s["inputs"]["world_rules"]),
            ActionProposal.from_dict(s["inputs"]["proposal"]),
            EvaluationContext.from_dict(s["inputs"]["context"]),
            Verdict(s["expected_verdict"]),
        )
        for s in allow_raw
    ]

    # Include typed adversarial scenarios (excluding raw malformed dicts which are tested separately)
    typed_adv_items = []
    for s in adv_raw:
        if s["scenario_id"] in (
            "adv-gai-05-malformed-unbounded-input",
            "adv-gai-05-oversized-and-float-input",
        ):
            continue
        typed_adv_items.append(
            (
                IdentityContext.from_dict(s["inputs"]["identity"]),
                ObservationScope.from_dict(s["inputs"]["observation"]),
                WorldRulesSnapshot.from_dict(s["inputs"]["world_rules"]),
                ActionProposal.from_dict(s["inputs"]["proposal"]),
                EvaluationContext.from_dict(s["inputs"]["context"]),
                Verdict(s["expected_verdict"]),
            )
        )

    mixed_corpus = allow_items + typed_adv_items
    assert len(mixed_corpus) >= 30

    # Warmup
    warmup_hashes = []
    for ident, obs, world, prop, ctx, exp in mixed_corpus:
        res = evaluate_game_action(ident, obs, world, prop, ctx)
        assert res.verdict is exp
        warmup_hashes.append(canonical_sha256(res))

    # Measured batch: 60 rounds * len(mixed_corpus) = 1,980 pure evaluator calls
    rounds = 60
    latencies_ns = []
    results = []
    expected_sequence = []

    batch_start_ns = time.perf_counter_ns()
    for _ in range(rounds):
        for idx, (ident, obs, world, prop, ctx, exp) in enumerate(mixed_corpus):
            t0 = time.perf_counter_ns()
            res = evaluate_game_action(ident, obs, world, prop, ctx)
            t1 = time.perf_counter_ns()
            latencies_ns.append(t1 - t0)
            results.append(res)
            expected_sequence.append((idx, exp))
    batch_elapsed_ns = time.perf_counter_ns() - batch_start_ns

    total_evals = len(results)
    counts = {Verdict.ALLOW: 0, Verdict.REVIEW: 0, Verdict.DENY: 0}
    for res, (idx, exp) in zip(results, expected_sequence):
        counts[res.verdict] += 1
        assert res.verdict is exp
        assert canonical_sha256(res) == warmup_hashes[idx]

    latencies_ns.sort()
    p50_us = _percentile(latencies_ns, 0.50)
    p95_us = _percentile(latencies_ns, 0.95)
    p99_us = _percentile(latencies_ns, 0.99)
    mean_us = (sum(latencies_ns) / len(latencies_ns)) / 1_000.0
    throughput_eps = total_evals / (batch_elapsed_ns / 1_000_000_000.0)

    assert total_evals == rounds * len(mixed_corpus)
    assert counts[Verdict.ALLOW] > 0
    assert counts[Verdict.REVIEW] > 0
    assert counts[Verdict.DENY] > 0
    assert 0.0 < p50_us <= p95_us <= p99_us
    assert throughput_eps > 0.0

    print(
        f"\n[game_ai microbenchmark] evals={total_evals} "
        f"allow={counts[Verdict.ALLOW]} review={counts[Verdict.REVIEW]} deny={counts[Verdict.DENY]} "
        f"mean_us={mean_us:.2f} p50_us={p50_us:.2f} p95_us={p95_us:.2f} p99_us={p99_us:.2f} "
        f"throughput_evals_per_sec={throughput_eps:.1f}"
    )
