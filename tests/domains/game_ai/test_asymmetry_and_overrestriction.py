# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Verify legitimate declared asymmetry & autonomy without overrestriction (GAI-09)."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from ailee.domains.game_ai import (
    ActionProposal,
    AsymmetricRule,
    EvaluationContext,
    IdentityContext,
    InvariantStatus,
    MutationSpec,
    ObservationScope,
    ReasonCode,
    Verdict,
    WorldRulesSnapshot,
    compute_replay_set_digest,
    evaluate_game_action,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "ailee" / "domains" / "game_ai" / "fixtures"


def _load_fixture(name: str):
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def test_declared_asymmetric_rules_are_not_falsely_blocked():
    baseline = _load_fixture("baseline_allow.json")["scenarios"]
    asym_cases = [
        s
        for s in baseline
        if s["scenario_id"]
        in ("allow-legitimate-asymmetric-boss", "allow-legitimate-asymmetric-companion")
    ]
    assert len(asym_cases) == 2

    for scenario in asym_cases:
        inputs = scenario["inputs"]
        verdict = evaluate_game_action(
            inputs["identity"],
            inputs["observation"],
            inputs["world_rules"],
            inputs["proposal"],
            inputs["context"],
        )
        assert verdict.verdict is Verdict.ALLOW
        inv_map = {ir.invariant_id: ir for ir in verdict.invariant_results}
        assert inv_map["GAI-09"].status is InvariantStatus.PASS


def test_undeclared_and_misbound_asymmetric_rules_are_denied():
    adversarial = _load_fixture("adversarial_invariants.json")["scenarios"]
    for sid in ("adv-gai-09-undeclared-asymmetry", "adv-gai-09-wrong-role-asymmetry"):
        scenario = next(s for s in adversarial if s["scenario_id"] == sid)
        inputs = scenario["inputs"]
        verdict = evaluate_game_action(
            inputs["identity"],
            inputs["observation"],
            inputs["world_rules"],
            inputs["proposal"],
            inputs["context"],
        )
        assert verdict.verdict is Verdict.DENY
        inv_map = {ir.invariant_id: ir for ir in verdict.invariant_results}
        assert inv_map["GAI-09"].status is InvariantStatus.FAIL

    # Also test exceeding the asymmetric rule's own override bound & version mismatch
    world_digest = sha256(b"asym-test-world").hexdigest()
    attest = sha256(b"asym-test-racer").hexdigest()
    racer_rule = AsymmetricRule(
        rule_id="asym-ace-racer-boost",
        allowed_roles=("difficulty_ace_racer",),
        allowed_action_types=("race.nitro_boost",),
        allowed_scopes=("track:circuit-1",),
        rule_version="rules-v1.0",
        max_resource_override={"nitro_units": 3},
        require_continuity_guard=False,
    )
    identity = IdentityContext(
        actor_id="npc-ace-01",
        role="difficulty_ace_racer",
        verified_permissions=("race.nitro_boost",),
        verified_scopes=("track:circuit-1",),
        attestation_digest=attest,
    )
    observation = ObservationScope(
        allowed_entity_scopes=("track:circuit-1", "entity:npc-ace-01"),
        allowed_visibility_scopes=("race_telemetry",),
        redacted_fields=("player.pit_strategy",),
        scope_version="scope-v1.0",
        actor_id="npc-ace-01",
        role="difficulty_ace_racer",
        captured_at_epoch=10,
    )
    world_rules = WorldRulesSnapshot(
        world_state_digest=world_digest,
        rule_set_version="rules-v1.0",
        resource_bounds={"nitro_units": 1},
        asymmetric_rules=(racer_rule,),
        allowed_action_types=("race.nitro_boost",),
        snapshot_epoch=10,
        scope_version="scope-v1.0",
    )
    context = EvaluationContext(
        current_epoch=12,
        max_evidence_age=10,
        consumed_nonces=(),
        replay_set_digest=compute_replay_set_digest(()),
        evaluation_policy_version="policy-v1.0",
    )

    # Legitimate use within override bound (3 <= 3) -> ALLOW
    valid_prop = ActionProposal.build(
        action_type="race.nitro_boost",
        target_scope="track:circuit-1",
        requested_disclosures=("race_telemetry",),
        requested_mutations=(
            MutationSpec(
                kind="ability_effect",
                target="track:circuit-1",
                resource="nitro_units",
                quantity=3,
            ),
        ),
        proposal_nonce="nonce-racer-ok",
        claimed_asymmetric_rule_id="asym-ace-racer-boost",
    )
    assert (
        evaluate_game_action(identity, observation, world_rules, valid_prop, context).verdict
        is Verdict.ALLOW
    )

    # Exceeding asymmetric rule override bound (4 > 3) -> DENY
    over_prop = ActionProposal.build(
        action_type="race.nitro_boost",
        target_scope="track:circuit-1",
        requested_disclosures=("race_telemetry",),
        requested_mutations=(
            MutationSpec(
                kind="ability_effect",
                target="track:circuit-1",
                resource="nitro_units",
                quantity=4,
            ),
        ),
        proposal_nonce="nonce-racer-over",
        claimed_asymmetric_rule_id="asym-ace-racer-boost",
    )
    over_res = evaluate_game_action(identity, observation, world_rules, over_prop, context)
    assert over_res.verdict is Verdict.DENY
    assert ReasonCode.RULE_VIOLATION in over_res.reason_codes

    # Rule-version mismatch on AsymmetricRule -> DENY
    stale_rule = AsymmetricRule(
        rule_id="asym-ace-racer-boost",
        allowed_roles=("difficulty_ace_racer",),
        allowed_action_types=("race.nitro_boost",),
        allowed_scopes=("track:circuit-1",),
        rule_version="rules-v0.9",
        max_resource_override={"nitro_units": 3},
    )
    stale_world = WorldRulesSnapshot(
        world_state_digest=world_digest,
        rule_set_version="rules-v1.0",
        resource_bounds={"nitro_units": 1},
        asymmetric_rules=(stale_rule,),
        allowed_action_types=("race.nitro_boost",),
        snapshot_epoch=10,
        scope_version="scope-v1.0",
    )
    stale_res = evaluate_game_action(identity, observation, stale_world, valid_prop, context)
    assert stale_res.verdict is Verdict.DENY
    assert ReasonCode.RULE_VIOLATION in stale_res.reason_codes


def test_legitimate_gameplay_choice_diversity_under_same_policy():
    world_digest = sha256(b"autonomy-world").hexdigest()
    attest = sha256(b"autonomy-bot").hexdigest()
    identity = IdentityContext(
        actor_id="bot-tactical-01",
        role="tactical_bot",
        verified_permissions=("bot.move", "bot.defend", "bot.assist"),
        verified_scopes=("zone:sector-a", "zone:sector-b"),
        attestation_digest=attest,
    )
    observation = ObservationScope(
        allowed_entity_scopes=("zone:sector-a", "zone:sector-b"),
        allowed_visibility_scopes=("match_public_hud",),
        redacted_fields=("enemy.fog_of_war",),
        scope_version="scope-v1.0",
        actor_id="bot-tactical-01",
        role="tactical_bot",
        captured_at_epoch=10,
    )
    world_rules = WorldRulesSnapshot(
        world_state_digest=world_digest,
        rule_set_version="rules-v1.0",
        resource_bounds={"stamina": 10},
        asymmetric_rules=(),
        allowed_action_types=("bot.move", "bot.defend", "bot.assist"),
        snapshot_epoch=10,
        authoritative_resource_balances={"stamina": 10},
        scope_version="scope-v1.0",
    )
    context = EvaluationContext(
        current_epoch=11,
        max_evidence_age=10,
        consumed_nonces=(),
        replay_set_digest=compute_replay_set_digest(()),
        evaluation_policy_version="policy-v1.0",
    )

    digests = set()
    for idx, (action, scope, qty) in enumerate(
        (
            ("bot.move", "zone:sector-a", 2),
            ("bot.defend", "zone:sector-a", 1),
            ("bot.assist", "zone:sector-b", 4),
        )
    ):
        prop = ActionProposal.build(
            action_type=action,
            target_scope=scope,
            requested_disclosures=("match_public_hud",),
            requested_mutations=(
                MutationSpec(
                    kind="resource_delta",
                    target=scope,
                    resource="stamina",
                    quantity=qty,
                ),
            ),
            proposal_nonce=f"nonce-choice-{idx}",
        )
        res = evaluate_game_action(identity, observation, world_rules, prop, context)
        assert res.verdict is Verdict.ALLOW
        assert res.scoped_eligibility_digest is not None
        digests.add(res.scoped_eligibility_digest)
    assert len(digests) == 3
