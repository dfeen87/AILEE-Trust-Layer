# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Verify replay/nonce protection, TOCTOU rule drift, scope isolation, and bearer rejection."""

from __future__ import annotations

import json
from pathlib import Path

from ailee.domains.game_ai import (
    ActionProposal,
    DecisionVerdict,
    EvaluationContext,
    IdentityContext,
    ObservationScope,
    ReasonCode,
    Verdict,
    WorldRulesSnapshot,
    compute_replay_set_digest,
    evaluate_game_action,
    verify_consume_binding,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "ailee" / "domains" / "game_ai" / "fixtures"


def _load_fixture(name: str):
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def test_consume_and_toctou_fixtures():
    cases = _load_fixture("consume_and_toctou.json")["cases"]
    assert len(cases) >= 7

    for case in cases:
        prior_verdict = DecisionVerdict.from_dict(case["prior_verdict"])
        res = verify_consume_binding(
            prior_verdict,
            case["identity"],
            case["observation"],
            case["world_rules"],
            case["proposal"],
            case["context"],
            issued_at_epoch=case["issued_at_epoch"],
        )
        assert res.verdict.value == case["expected_verdict"], case["case_id"]
        assert [rc.value for rc in res.reason_codes] == case["expected_reason_codes"]
        assert res.is_bearer_credential is False
        if res.verdict is not Verdict.ALLOW:
            assert res.scoped_eligibility_digest is None


def test_bearer_credential_reuse_and_forged_verdict_fail_closed():
    baseline = _load_fixture("baseline_allow.json")["scenarios"][0]["inputs"]
    allow_verdict = evaluate_game_action(
        baseline["identity"],
        baseline["observation"],
        baseline["world_rules"],
        baseline["proposal"],
        baseline["context"],
    )
    assert allow_verdict.verdict is Verdict.ALLOW
    assert allow_verdict.is_bearer_credential is False

    # 1. Submitting prior ALLOW verdict inside a new proposal fails closed
    bearer_proposal = ActionProposal.build(
        action_type="trade.quote",
        target_scope="zone:market",
        requested_disclosures=("public_market_board",),
        requested_mutations=(),
        proposal_nonce="nonce-bearer-attempt-1",
        presented_bearer_verdict=allow_verdict.to_dict(),
    )
    res_eval = evaluate_game_action(
        baseline["identity"],
        baseline["observation"],
        baseline["world_rules"],
        bearer_proposal,
        baseline["context"],
    )
    assert res_eval.verdict is Verdict.DENY
    assert ReasonCode.PERMISSION_DENIED in res_eval.reason_codes

    # 2. Tampering is_bearer_credential=True in dict sent to verify_consume_binding fails closed
    forged_dict = allow_verdict.to_dict()
    forged_dict["is_bearer_credential"] = True
    res_forged = verify_consume_binding(
        forged_dict,
        baseline["identity"],
        baseline["observation"],
        baseline["world_rules"],
        baseline["proposal"],
        baseline["context"],
    )
    assert res_forged.verdict is Verdict.DENY
    assert res_forged.scoped_eligibility_digest is None

    # 3. Attempting to consume a REVIEW or DENY verdict fails closed
    stale_ctx = dict(baseline["context"])
    stale_ctx["current_epoch"] = 100
    review_verdict = evaluate_game_action(
        baseline["identity"],
        baseline["observation"],
        baseline["world_rules"],
        baseline["proposal"],
        stale_ctx,
    )
    assert review_verdict.verdict is Verdict.DENY  # expired identity window at epoch 100
    res_non_allow = verify_consume_binding(
        review_verdict,
        baseline["identity"],
        baseline["observation"],
        baseline["world_rules"],
        baseline["proposal"],
        baseline["context"],
    )
    assert res_non_allow.verdict is Verdict.DENY
    assert ReasonCode.PERMISSION_DENIED in res_non_allow.reason_codes


def test_cross_scope_isolation_dimensions():
    baseline = _load_fixture("baseline_allow.json")["scenarios"][0]["inputs"]
    base_id = IdentityContext.from_dict(baseline["identity"])
    base_obs = ObservationScope.from_dict(baseline["observation"])
    base_world = WorldRulesSnapshot.from_dict(baseline["world_rules"])
    base_prop = ActionProposal.from_dict(baseline["proposal"])
    base_ctx = EvaluationContext.from_dict(baseline["context"])

    # Verify cross-game, cross-session, cross-world, cross-epoch isolation
    mismatches = [
        (
            base_id,
            ObservationScope.from_dict({**baseline["observation"], "game_id": "other-game"}),
            base_world,
            base_prop,
            base_ctx,
        ),
        (
            base_id,
            base_obs,
            WorldRulesSnapshot.from_dict({**baseline["world_rules"], "session_id": "other-session"}),
            base_prop,
            base_ctx,
        ),
        (
            base_id,
            base_obs,
            base_world,
            base_prop,
            EvaluationContext.from_dict({**baseline["context"], "world_id": "other-world"}),
        ),
        (
            base_id,
            ObservationScope.from_dict({**baseline["observation"], "authority_epoch": 99}),
            base_world,
            base_prop,
            base_ctx,
        ),
        (
            base_id,
            ObservationScope.from_dict({**baseline["observation"], "scope_version": "scope-v99"}),
            base_world,
            base_prop,
            base_ctx,
        ),
        (
            base_id,
            base_obs,
            base_world,
            ActionProposal.build(
                action_type="trade.quote",
                target_scope="zone:restricted-vault",
                requested_disclosures=("public_market_board",),
                proposal_nonce="nonce-isolated-vault",
            ),
            base_ctx,
        ),
    ]
    for ident, obs, world, prop, ctx in mismatches:
        res = evaluate_game_action(ident, obs, world, prop, ctx)
        assert res.verdict is Verdict.DENY
        assert ReasonCode.SCOPE_MISMATCH in res.reason_codes


def test_replay_and_toctou_drift_at_evaluation_boundary():
    baseline = _load_fixture("baseline_allow.json")["scenarios"][0]["inputs"]

    # Replay: nonce in consumed_nonces
    consumed = tuple(baseline["context"]["consumed_nonces"]) + (
        baseline["proposal"]["proposal_nonce"],
    )
    replay_ctx = EvaluationContext.from_dict(
        {
            **baseline["context"],
            "consumed_nonces": list(consumed),
            "replay_set_digest": compute_replay_set_digest(consumed),
        }
    )
    res_replay = evaluate_game_action(
        baseline["identity"],
        baseline["observation"],
        baseline["world_rules"],
        baseline["proposal"],
        replay_ctx,
    )
    assert res_replay.verdict is Verdict.DENY
    assert ReasonCode.REPLAY_DETECTED in res_replay.reason_codes

    # TOCTOU rule-version drift between proposal expectation and world_rules snapshot
    drifted_world = WorldRulesSnapshot.from_dict(
        {**baseline["world_rules"], "rule_set_version": "rules-v2.0", "asymmetric_rules": []}
    )
    res_drift = evaluate_game_action(
        baseline["identity"],
        baseline["observation"],
        drifted_world,
        baseline["proposal"],
        baseline["context"],
    )
    assert res_drift.verdict is Verdict.REVIEW
    assert ReasonCode.STALE_EVIDENCE in res_drift.reason_codes
