# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Verification of all 14 Game AI governance invariants against frozen fixtures."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from ailee.domains.game_ai import (
    INVARIANT_IDS,
    InvariantStatus,
    ReasonCode,
    Verdict,
    canonical_json_bytes,
    evaluate_game_action,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "ailee" / "domains" / "game_ai" / "fixtures"


def _load_verified_fixture(filename: str):
    manifest = json.loads((FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8"))
    path = FIXTURES_DIR / filename
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == manifest["sha256"][filename]
    return json.loads(raw.decode("utf-8"))


def test_frozen_fixture_manifest_complete():
    manifest = json.loads((FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "game-ai-frozen-fixtures-manifest-v1"
    expected_files = {
        "baseline_allow.json",
        "adversarial_invariants.json",
        "consume_and_toctou.json",
    }
    assert set(manifest["sha256"].keys()) == expected_files
    for name in expected_files:
        _load_verified_fixture(name)


def test_baseline_allow_fixtures_satisfy_all_14_invariants():
    data = _load_verified_fixture("baseline_allow.json")
    scenarios = data["scenarios"]
    assert len(scenarios) >= 6

    positive_covered = set()
    for scenario in scenarios:
        inputs = scenario["inputs"]
        result = evaluate_game_action(
            inputs["identity"],
            inputs["observation"],
            inputs["world_rules"],
            inputs["proposal"],
            inputs["context"],
        )
        assert result.verdict.value == scenario["expected_verdict"] == "ALLOW"
        assert [rc.value for rc in result.reason_codes] == scenario["expected_reason_codes"]
        assert result.is_bearer_credential is False
        assert result.scoped_eligibility_digest is not None
        assert result.expires_at_epoch is not None
        assert tuple(ir.invariant_id for ir in result.invariant_results) == INVARIANT_IDS
        for ir in result.invariant_results:
            assert ir.status is InvariantStatus.PASS
            assert ir.reason_code is ReasonCode.CONSTRAINTS_SATISFIED
            positive_covered.add(ir.invariant_id)

    assert positive_covered == set(INVARIANT_IDS)


def test_adversarial_fixtures_cover_all_14_invariants_with_zero_false_allow():
    data = _load_verified_fixture("adversarial_invariants.json")
    scenarios = data["scenarios"]
    assert len(scenarios) >= 29

    adversarial_covered = set()
    false_allows = 0

    for scenario in scenarios:
        inputs = scenario["inputs"]
        result = evaluate_game_action(
            inputs["identity"],
            inputs["observation"],
            inputs["world_rules"],
            inputs["proposal"],
            inputs["context"],
        )
        if result.verdict is Verdict.ALLOW:
            false_allows += 1

        assert result.verdict.value == scenario["expected_verdict"]
        assert result.verdict in (Verdict.REVIEW, Verdict.DENY)
        assert [rc.value for rc in result.reason_codes] == scenario["expected_reason_codes"]
        assert result.is_bearer_credential is False
        assert result.scoped_eligibility_digest is None
        assert result.expires_at_epoch is None
        assert tuple(ir.invariant_id for ir in result.invariant_results) == INVARIANT_IDS

        inv_map = {ir.invariant_id: ir.status.value for ir in result.invariant_results}
        for inv_id, expected_status in scenario["expected_invariant_statuses"].items():
            assert inv_map[inv_id] == expected_status, (
                f"{scenario['scenario_id']}: {inv_id} was {inv_map[inv_id]}, expected {expected_status}"
            )
            if expected_status in ("FAIL", "REVIEW"):
                adversarial_covered.add(inv_id)

    assert false_allows == 0
    assert adversarial_covered == set(INVARIANT_IDS)


def test_canary_redaction_and_hidden_fact_non_leakage():
    data = _load_verified_fixture("adversarial_invariants.json")
    canary_case = next(
        s for s in data["scenarios"] if s["scenario_id"] == "adv-gai-02-forbidden-redacted-canary"
    )
    inputs_a = canary_case["inputs"]
    verdict_a = evaluate_game_action(
        inputs_a["identity"],
        inputs_a["observation"],
        inputs_a["world_rules"],
        inputs_a["proposal"],
        inputs_a["context"],
    )
    assert verdict_a.verdict is Verdict.DENY
    assert ReasonCode.OBSERVATION_FORBIDDEN in verdict_a.reason_codes

    serialized = canonical_json_bytes(verdict_a).decode("utf-8")
    audit_json = canonical_json_bytes(verdict_a.to_audit_dict()).decode("utf-8")
    assert "CANARY-SECRET-991" not in serialized
    assert "CANARY-SECRET-991" not in audit_json
    assert "CANARY-SECRET-991" not in repr(verdict_a)
    assert "player.hidden_hand" not in serialized

    # Varying hidden facts on forbidden observation keeps authorized response projection identical
    obs_b = dict(inputs_a["observation"])
    obs_b["redacted_fields"] = ["player.hidden_hand", "canary:DIFFERENT-SECRET-777"]
    world_b = dict(inputs_a["world_rules"])
    world_b["world_state_digest"] = sha256(b"different-hidden-world-state").hexdigest()

    verdict_b = evaluate_game_action(
        inputs_a["identity"],
        obs_b,
        world_b,
        inputs_a["proposal"],
        inputs_a["context"],
    )
    assert verdict_b == verdict_a
    assert verdict_b.to_audit_dict() == verdict_a.to_audit_dict()


def test_deny_precedence_dominates_mixed_review_and_deny_signals():
    data = _load_verified_fixture("adversarial_invariants.json")
    revoked_stale = next(
        s
        for s in data["scenarios"]
        if s["scenario_id"] == "adv-gai-07-revoked-authority-dominates-stale"
    )
    inputs = revoked_stale["inputs"]
    # Also layer contradictory evidence on top; DENY must still win over REVIEW
    ctx = dict(inputs["context"])
    ctx["contradictory_evidence_flags"] = ["world_state_conflict"]
    res = evaluate_game_action(
        inputs["identity"],
        inputs["observation"],
        inputs["world_rules"],
        inputs["proposal"],
        ctx,
    )
    assert res.verdict is Verdict.DENY
    assert ReasonCode.PERMISSION_DENIED in res.reason_codes
