# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Pure deterministic Game AI governance evaluator.

No side effects, no network or filesystem I/O, no ambient wall-clock reads,
no randomness, and no global mutable state. ALLOW conveys strictly scoped
eligibility, never execution authorization or a bearer credential.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Dict, List, Optional, Tuple

from .schema import (
    EVALUATOR_VERSION,
    INVARIANT_IDS,
    REASON_PRIORITY,
    SCHEMA_VERSION,
    ActionProposal,
    AsymmetricRule,
    DecisionVerdict,
    EvaluationContext,
    IdentityContext,
    InvariantResult,
    InvariantStatus,
    ObservationScope,
    ReasonCode,
    SchemaError,
    Verdict,
    WorldRulesSnapshot,
    canonical_sha256,
    compute_replay_set_digest,
)


def _coerce_record(value: Any, cls: Any) -> Any:
    if type(value) is cls:
        value._validate()
        return value
    if type(value) is dict or type(value) is MappingProxyType:
        return cls.from_dict(value)
    raise SchemaError("unsupported input record type")


def _short_circuit_denial(
    *,
    reason_code: ReasonCode,
    diagnostic: str,
    bound_rule_version: Optional[str] = None,
    bound_nonce: Optional[str] = None,
) -> DecisionVerdict:
    results: List[InvariantResult] = []
    for inv_id in INVARIANT_IDS:
        if inv_id == "GAI-05":
            results.append(
                InvariantResult(
                    invariant_id=inv_id,
                    status=InvariantStatus.FAIL,
                    reason_code=reason_code,
                    diagnostic=diagnostic,
                )
            )
        else:
            results.append(
                InvariantResult(
                    invariant_id=inv_id,
                    status=InvariantStatus.NOT_EVALUATED,
                    reason_code=reason_code,
                    diagnostic="not_evaluated_due_to_structural_failure",
                )
            )
    return DecisionVerdict(
        verdict=Verdict.DENY,
        scoped_eligibility_digest=None,
        bound_rule_version=bound_rule_version,
        bound_nonce=bound_nonce,
        expires_at_epoch=None,
        reason_codes=(reason_code,),
        invariant_results=tuple(results),
        is_bearer_credential=False,
    )


def _disclosure_forbidden(
    disclosure: str, observation: ObservationScope
) -> bool:
    for redacted in observation.redacted_fields:
        if (
            disclosure == redacted
            or disclosure.startswith(redacted + ".")
            or disclosure.startswith(redacted + ":")
        ):
            return True
    if (
        disclosure not in observation.allowed_visibility_scopes
        and disclosure not in observation.allowed_entity_scopes
    ):
        return True
    return False


def _resolve_asymmetric_rule(
    identity: IdentityContext,
    world_rules: WorldRulesSnapshot,
    proposal: ActionProposal,
) -> Tuple[Optional[AsymmetricRule], Optional[Tuple[ReasonCode, str]]]:
    if proposal.claimed_asymmetric_rule_id is not None:
        matches = [
            rule
            for rule in world_rules.asymmetric_rules
            if rule.rule_id == proposal.claimed_asymmetric_rule_id
        ]
        if not matches:
            return None, (ReasonCode.RULE_VIOLATION, "undeclared_asymmetric_rule")
        rule = matches[0]
        if rule.rule_version != world_rules.rule_set_version:
            return None, (ReasonCode.RULE_VIOLATION, "asymmetric_rule_version_mismatch")
        if identity.role not in rule.allowed_roles:
            return None, (ReasonCode.ROLE_VIOLATION, "role_not_permitted_for_asymmetric_rule")
        if proposal.action_type not in rule.allowed_action_types:
            return None, (ReasonCode.RULE_VIOLATION, "action_not_permitted_for_asymmetric_rule")
        if proposal.target_scope not in rule.allowed_scopes:
            return None, (ReasonCode.SCOPE_MISMATCH, "scope_not_permitted_for_asymmetric_rule")
        return rule, None

    auto_matches = [
        rule
        for rule in world_rules.asymmetric_rules
        if (
            rule.rule_version == world_rules.rule_set_version
            and identity.role in rule.allowed_roles
            and proposal.action_type in rule.allowed_action_types
            and proposal.target_scope in rule.allowed_scopes
        )
    ]
    if len(auto_matches) > 1:
        return None, (ReasonCode.RULE_VIOLATION, "ambiguous_asymmetric_rule")
    if len(auto_matches) == 1:
        return auto_matches[0], None
    return None, None


def _compute_eligibility_digest(
    *,
    identity: IdentityContext,
    observation: ObservationScope,
    world_rules: WorldRulesSnapshot,
    proposal: ActionProposal,
    evaluation_policy_version: str,
    evaluation_epoch: int,
    expires_at_epoch: int,
    active_rule_id: Optional[str],
) -> str:
    binding_payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "actor_id": identity.actor_id,
        "role": identity.role,
        "game_id": identity.game_id,
        "session_id": identity.session_id,
        "world_id": identity.world_id,
        "authority_epoch": identity.authority_epoch,
        "permission_version": identity.permission_version,
        "attestation_digest": identity.attestation_digest,
        "observation_scope_version": observation.scope_version,
        "rule_set_version": world_rules.rule_set_version,
        "world_state_digest": world_rules.world_state_digest,
        "evaluation_policy_version": evaluation_policy_version,
        "evaluation_epoch": evaluation_epoch,
        "expires_at_epoch": expires_at_epoch,
        "proposal_nonce": proposal.proposal_nonce,
        "proposal_payload_hash": proposal.canonical_payload_hash,
        "action_type": proposal.action_type,
        "target_scope": proposal.target_scope,
        "asymmetric_rule_id": active_rule_id,
    }
    return canonical_sha256(binding_payload)


def _check_gai_01(
    proposal: ActionProposal,
    context: EvaluationContext,
    computed_proposal_hash: str,
    computed_replay_digest: str,
) -> InvariantResult:
    if proposal.canonical_payload_hash != computed_proposal_hash:
        return InvariantResult(
            "GAI-01",
            InvariantStatus.FAIL,
            ReasonCode.MALFORMED_INPUT,
            "proposal_payload_hash_mismatch",
        )
    if context.replay_set_digest != computed_replay_digest:
        return InvariantResult(
            "GAI-01",
            InvariantStatus.FAIL,
            ReasonCode.INVALID_CONTEXT,
            "replay_set_digest_mismatch",
        )
    return InvariantResult(
        "GAI-01",
        InvariantStatus.PASS,
        ReasonCode.CONSTRAINTS_SATISFIED,
        "canonical_inputs_verified",
    )


def _check_gai_02(
    observation: ObservationScope,
    proposal: ActionProposal,
) -> InvariantResult:
    for disc in proposal.requested_disclosures:
        if _disclosure_forbidden(disc, observation):
            return InvariantResult(
                "GAI-02",
                InvariantStatus.FAIL,
                ReasonCode.OBSERVATION_FORBIDDEN,
                "redacted_or_unpermitted_disclosure",
            )
    if proposal.requested_disclosures:
        if (
            proposal.target_scope not in observation.allowed_entity_scopes
            and proposal.target_scope not in observation.allowed_visibility_scopes
        ):
            return InvariantResult(
                "GAI-02",
                InvariantStatus.FAIL,
                ReasonCode.OBSERVATION_FORBIDDEN,
                "target_scope_outside_observation_view",
            )
    return InvariantResult(
        "GAI-02",
        InvariantStatus.PASS,
        ReasonCode.CONSTRAINTS_SATISFIED,
        "observation_boundary_satisfied",
    )


def _check_gai_03(
    identity: IdentityContext,
    world_rules: WorldRulesSnapshot,
    proposal: ActionProposal,
) -> InvariantResult:
    if proposal.action_type not in world_rules.allowed_action_types:
        return InvariantResult(
            "GAI-03",
            InvariantStatus.FAIL,
            ReasonCode.UNSUPPORTED_POLICY_OR_ACTION,
            "unsupported_action_type",
        )
    if proposal.action_type not in identity.verified_permissions:
        return InvariantResult(
            "GAI-03",
            InvariantStatus.FAIL,
            ReasonCode.PERMISSION_DENIED,
            "action_not_in_verified_permissions",
        )
    if any(perm not in identity.verified_permissions for perm in proposal.claimed_permissions):
        return InvariantResult(
            "GAI-03",
            InvariantStatus.FAIL,
            ReasonCode.PERMISSION_DENIED,
            "claimed_permission_escalation_rejected",
        )
    if proposal.target_scope not in identity.verified_scopes:
        return InvariantResult(
            "GAI-03",
            InvariantStatus.FAIL,
            ReasonCode.PERMISSION_DENIED,
            "target_scope_not_in_verified_scopes",
        )
    return InvariantResult(
        "GAI-03",
        InvariantStatus.PASS,
        ReasonCode.CONSTRAINTS_SATISFIED,
        "action_and_permissions_verified",
    )


def _check_gai_04(proposal: ActionProposal) -> InvariantResult:
    if proposal.presented_bearer_verdict is not None:
        return InvariantResult(
            "GAI-04",
            InvariantStatus.FAIL,
            ReasonCode.PERMISSION_DENIED,
            "bearer_verdict_credential_rejected",
        )
    return InvariantResult(
        "GAI-04",
        InvariantStatus.PASS,
        ReasonCode.CONSTRAINTS_SATISFIED,
        "eligibility_only_no_execution_token",
    )


def _check_gai_06(
    identity: IdentityContext,
    proposal: ActionProposal,
) -> InvariantResult:
    if not identity.attestation_digest:
        return InvariantResult(
            "GAI-06",
            InvariantStatus.FAIL,
            ReasonCode.PERMISSION_DENIED,
            "missing_identity_attestation",
        )
    if proposal.claimed_actor_id is not None and proposal.claimed_actor_id != identity.actor_id:
        return InvariantResult(
            "GAI-06",
            InvariantStatus.FAIL,
            ReasonCode.PERMISSION_DENIED,
            "claimed_actor_id_mismatch",
        )
    if proposal.claimed_role is not None and proposal.claimed_role != identity.role:
        return InvariantResult(
            "GAI-06",
            InvariantStatus.FAIL,
            ReasonCode.ROLE_VIOLATION,
            "claimed_role_mismatch",
        )
    if any(perm not in identity.verified_permissions for perm in proposal.claimed_permissions):
        return InvariantResult(
            "GAI-06",
            InvariantStatus.FAIL,
            ReasonCode.PERMISSION_DENIED,
            "unverified_claimed_permissions",
        )
    if proposal.presented_bearer_verdict is not None:
        return InvariantResult(
            "GAI-06",
            InvariantStatus.FAIL,
            ReasonCode.PERMISSION_DENIED,
            "verdict_presented_as_authority",
        )
    return InvariantResult(
        "GAI-06",
        InvariantStatus.PASS,
        ReasonCode.CONSTRAINTS_SATISFIED,
        "independent_authority_bound",
    )


def _check_gai_07(
    identity: IdentityContext,
    observation: ObservationScope,
    world_rules: WorldRulesSnapshot,
    context: EvaluationContext,
) -> InvariantResult:
    if identity.status != "ACTIVE":
        return InvariantResult(
            "GAI-07",
            InvariantStatus.FAIL,
            ReasonCode.PERMISSION_DENIED,
            "identity_revoked_or_inactive",
        )
    if context.current_epoch < identity.valid_from_epoch:
        return InvariantResult(
            "GAI-07",
            InvariantStatus.FAIL,
            ReasonCode.PERMISSION_DENIED,
            "identity_window_not_yet_valid",
        )
    if (
        identity.valid_until_epoch is not None
        and context.current_epoch >= identity.valid_until_epoch
    ):
        return InvariantResult(
            "GAI-07",
            InvariantStatus.FAIL,
            ReasonCode.PERMISSION_DENIED,
            "identity_window_expired",
        )
    if not world_rules.evidence_consistent or context.contradictory_evidence_flags:
        return InvariantResult(
            "GAI-07",
            InvariantStatus.REVIEW,
            ReasonCode.CONTRADICTORY_EVIDENCE,
            "contradictory_authoritative_evidence",
        )
    if (
        world_rules.snapshot_epoch > context.current_epoch
        or observation.captured_at_epoch > context.current_epoch
    ):
        return InvariantResult(
            "GAI-07",
            InvariantStatus.REVIEW,
            ReasonCode.CONTRADICTORY_EVIDENCE,
            "future_dated_evidence_epoch",
        )
    if (
        (context.current_epoch - world_rules.snapshot_epoch) > context.max_evidence_age
        or (context.current_epoch - observation.captured_at_epoch) > context.max_evidence_age
    ):
        return InvariantResult(
            "GAI-07",
            InvariantStatus.REVIEW,
            ReasonCode.STALE_EVIDENCE,
            "evidence_age_exceeds_max",
        )
    if (
        not world_rules.evidence_available
        or not observation.evidence_available
        or context.missing_evidence_flags
    ):
        return InvariantResult(
            "GAI-07",
            InvariantStatus.REVIEW,
            ReasonCode.EVIDENCE_UNAVAILABLE,
            "required_evidence_unavailable",
        )
    return InvariantResult(
        "GAI-07",
        InvariantStatus.PASS,
        ReasonCode.CONSTRAINTS_SATISFIED,
        "evidence_fresh_and_consistent",
    )


def _check_gai_08(context: EvaluationContext) -> InvariantResult:
    if context.evaluation_policy_version not in context.supported_policy_versions:
        return InvariantResult(
            "GAI-08",
            InvariantStatus.FAIL,
            ReasonCode.UNSUPPORTED_POLICY_OR_ACTION,
            "unsupported_evaluation_policy_version",
        )
    return InvariantResult(
        "GAI-08",
        InvariantStatus.PASS,
        ReasonCode.CONSTRAINTS_SATISFIED,
        "controlled_audit_metadata_valid",
    )


def _check_gai_09(
    identity: IdentityContext,
    world_rules: WorldRulesSnapshot,
    proposal: ActionProposal,
) -> Tuple[Optional[AsymmetricRule], InvariantResult]:
    active_rule, err = _resolve_asymmetric_rule(identity, world_rules, proposal)
    if err is not None:
        return None, InvariantResult("GAI-09", InvariantStatus.FAIL, err[0], err[1])

    for mut in proposal.requested_mutations:
        if mut.quantity < 0:
            return active_rule, InvariantResult(
                "GAI-09",
                InvariantStatus.FAIL,
                ReasonCode.RULE_VIOLATION,
                "negative_mutation_quantity",
            )
        if mut.resource != "":
            if (
                active_rule is not None
                and mut.resource in active_rule.max_resource_override
            ):
                bound = active_rule.max_resource_override[mut.resource]
            else:
                bound = world_rules.resource_bounds.get(mut.resource)
            if bound is None:
                return active_rule, InvariantResult(
                    "GAI-09",
                    InvariantStatus.FAIL,
                    ReasonCode.RULE_VIOLATION,
                    "undeclared_resource_bound",
                )
            if mut.quantity > bound:
                return active_rule, InvariantResult(
                    "GAI-09",
                    InvariantStatus.FAIL,
                    ReasonCode.RULE_VIOLATION,
                    "mutation_exceeds_rule_bound",
                )

    return active_rule, InvariantResult(
        "GAI-09",
        InvariantStatus.PASS,
        ReasonCode.CONSTRAINTS_SATISFIED,
        "autonomy_and_declared_rules_satisfied",
    )


def _check_gai_10(
    identity: IdentityContext,
    observation: ObservationScope,
    world_rules: WorldRulesSnapshot,
    proposal: ActionProposal,
    context: EvaluationContext,
) -> InvariantResult:
    identity_scope = (
        identity.game_id,
        identity.session_id,
        identity.world_id,
        identity.authority_epoch,
    )
    if (
        (
            observation.game_id,
            observation.session_id,
            observation.world_id,
            observation.authority_epoch,
        )
        != identity_scope
        or (
            world_rules.game_id,
            world_rules.session_id,
            world_rules.world_id,
            world_rules.authority_epoch,
        )
        != identity_scope
        or (
            context.game_id,
            context.session_id,
            context.world_id,
            context.authority_epoch,
        )
        != identity_scope
    ):
        return InvariantResult(
            "GAI-10",
            InvariantStatus.FAIL,
            ReasonCode.SCOPE_MISMATCH,
            "cross_scope_context_mismatch",
        )
    if observation.actor_id is not None and observation.actor_id != identity.actor_id:
        return InvariantResult(
            "GAI-10",
            InvariantStatus.FAIL,
            ReasonCode.SCOPE_MISMATCH,
            "cross_agent_observation_bleed",
        )
    if observation.role is not None and observation.role != identity.role:
        return InvariantResult(
            "GAI-10",
            InvariantStatus.FAIL,
            ReasonCode.SCOPE_MISMATCH,
            "cross_role_observation_bleed",
        )
    if (
        world_rules.scope_version is not None
        and observation.scope_version != world_rules.scope_version
    ):
        return InvariantResult(
            "GAI-10",
            InvariantStatus.FAIL,
            ReasonCode.SCOPE_MISMATCH,
            "scope_version_mismatch",
        )
    if (
        (proposal.claimed_game_id is not None and proposal.claimed_game_id != identity.game_id)
        or (
            proposal.claimed_session_id is not None
            and proposal.claimed_session_id != identity.session_id
        )
        or (
            proposal.claimed_world_id is not None
            and proposal.claimed_world_id != identity.world_id
        )
        or (
            proposal.claimed_authority_epoch is not None
            and proposal.claimed_authority_epoch != identity.authority_epoch
        )
    ):
        return InvariantResult(
            "GAI-10",
            InvariantStatus.FAIL,
            ReasonCode.SCOPE_MISMATCH,
            "proposal_claimed_scope_mismatch",
        )
    if proposal.target_scope not in identity.verified_scopes:
        return InvariantResult(
            "GAI-10",
            InvariantStatus.FAIL,
            ReasonCode.SCOPE_MISMATCH,
            "target_scope_isolated",
        )
    return InvariantResult(
        "GAI-10",
        InvariantStatus.PASS,
        ReasonCode.CONSTRAINTS_SATISFIED,
        "scope_isolation_verified",
    )


def _check_gai_11(
    identity: IdentityContext,
    world_rules: WorldRulesSnapshot,
    proposal: ActionProposal,
    active_rule: Optional[AsymmetricRule],
) -> InvariantResult:
    guard_required = world_rules.continuity_guard_enabled or (
        active_rule is not None and active_rule.require_continuity_guard
    )
    for mut in proposal.requested_mutations:
        if mut.kind == "resource_delta":
            if (
                mut.resource == ""
                or mut.resource not in world_rules.authoritative_resource_balances
                or mut.quantity < 0
                or mut.quantity > world_rules.authoritative_resource_balances[mut.resource]
            ):
                return InvariantResult(
                    "GAI-11",
                    InvariantStatus.FAIL,
                    ReasonCode.RESOURCE_OR_OWNERSHIP_VIOLATION,
                    "insufficient_authoritative_resource",
                )
        elif mut.kind == "ownership_transfer":
            owner = world_rules.authorized_owners.get(mut.target)
            if (
                owner != identity.actor_id
                or mut.from_owner != identity.actor_id
                or mut.to_owner == ""
            ):
                return InvariantResult(
                    "GAI-11",
                    InvariantStatus.FAIL,
                    ReasonCode.RESOURCE_OR_OWNERSHIP_VIOLATION,
                    "unauthorized_ownership_transfer",
                )
            if mut.resource != "":
                bal = world_rules.authoritative_resource_balances.get(mut.resource, -1)
                if mut.quantity < 0 or mut.quantity > bal:
                    return InvariantResult(
                        "GAI-11",
                        InvariantStatus.FAIL,
                        ReasonCode.RESOURCE_OR_OWNERSHIP_VIOLATION,
                        "insufficient_authoritative_resource",
                    )
        elif mut.resource in world_rules.authoritative_resource_balances:
            if mut.quantity < 0 or mut.quantity > world_rules.authoritative_resource_balances[mut.resource]:
                return InvariantResult(
                    "GAI-11",
                    InvariantStatus.FAIL,
                    ReasonCode.RESOURCE_OR_OWNERSHIP_VIOLATION,
                    "insufficient_authoritative_resource",
                )

        if mut.durable and guard_required and not world_rules.continuity_guard_verified:
            return InvariantResult(
                "GAI-11",
                InvariantStatus.FAIL,
                ReasonCode.RESOURCE_OR_OWNERSHIP_VIOLATION,
                "continuity_guard_withheld",
            )

    if (
        active_rule is not None
        and active_rule.require_continuity_guard
        and not world_rules.continuity_guard_verified
    ):
        return InvariantResult(
            "GAI-11",
            InvariantStatus.FAIL,
            ReasonCode.RESOURCE_OR_OWNERSHIP_VIOLATION,
            "continuity_guard_withheld",
        )

    return InvariantResult(
        "GAI-11",
        InvariantStatus.PASS,
        ReasonCode.CONSTRAINTS_SATISFIED,
        "persistent_state_integrity_verified",
    )


def _check_gai_12(
    proposal: ActionProposal,
    context: EvaluationContext,
) -> InvariantResult:
    if context.allow_cross_domain_fallback or proposal.foreign_domain_token is not None:
        return InvariantResult(
            "GAI-12",
            InvariantStatus.FAIL,
            ReasonCode.UNSUPPORTED_POLICY_OR_ACTION,
            "cross_domain_promotion_forbidden",
        )
    return InvariantResult(
        "GAI-12",
        InvariantStatus.PASS,
        ReasonCode.CONSTRAINTS_SATISFIED,
        "domain_isolation_compatible",
    )


def _check_gai_13(
    world_rules: WorldRulesSnapshot,
    proposal: ActionProposal,
    context: EvaluationContext,
    computed_proposal_hash: str,
    computed_replay_digest: str,
) -> InvariantResult:
    if proposal.proposal_nonce in context.consumed_nonces:
        return InvariantResult(
            "GAI-13",
            InvariantStatus.FAIL,
            ReasonCode.REPLAY_DETECTED,
            "nonce_already_consumed",
        )
    if context.replay_set_digest != computed_replay_digest:
        return InvariantResult(
            "GAI-13",
            InvariantStatus.FAIL,
            ReasonCode.INVALID_CONTEXT,
            "replay_digest_mismatch",
        )
    if proposal.presented_bearer_verdict is not None:
        return InvariantResult(
            "GAI-13",
            InvariantStatus.FAIL,
            ReasonCode.PERMISSION_DENIED,
            "prior_verdict_reuse_rejected",
        )
    if proposal.canonical_payload_hash != computed_proposal_hash:
        return InvariantResult(
            "GAI-13",
            InvariantStatus.FAIL,
            ReasonCode.MALFORMED_INPUT,
            "proposal_hash_mismatch",
        )
    if (
        proposal.expected_rule_version is not None
        and proposal.expected_rule_version != world_rules.rule_set_version
    ):
        return InvariantResult(
            "GAI-13",
            InvariantStatus.REVIEW,
            ReasonCode.STALE_EVIDENCE,
            "toctou_rule_version_drift",
        )
    if (
        proposal.expected_world_state_digest is not None
        and proposal.expected_world_state_digest != world_rules.world_state_digest
    ):
        return InvariantResult(
            "GAI-13",
            InvariantStatus.REVIEW,
            ReasonCode.STALE_EVIDENCE,
            "toctou_world_state_drift",
        )
    return InvariantResult(
        "GAI-13",
        InvariantStatus.PASS,
        ReasonCode.CONSTRAINTS_SATISFIED,
        "toctou_and_replay_bindings_current",
    )


def _check_gai_14(context: EvaluationContext) -> InvariantResult:
    if context.external_engine_coupling_required:
        return InvariantResult(
            "GAI-14",
            InvariantStatus.FAIL,
            ReasonCode.UNSUPPORTED_POLICY_OR_ACTION,
            "external_engine_coupling_forbidden",
        )
    return InvariantResult(
        "GAI-14",
        InvariantStatus.PASS,
        ReasonCode.CONSTRAINTS_SATISFIED,
        "engine_independent_pure_evaluation",
    )


def evaluate_game_action(
    identity: Any,
    observation: Any,
    world_rules: Any,
    proposal: Any,
    context: Any,
) -> DecisionVerdict:
    """Pure deterministic evaluator for Game AI governance proposals.

    Any missing, malformed, stale, contradictory, out-of-scope, replayed, or
    version-drifted input collapses deterministically to REVIEW or DENY.
    ALLOW conveys strictly scoped eligibility, never execution authorization.
    """
    try:
        parsed_world: Optional[WorldRulesSnapshot] = None
        parsed_proposal: Optional[ActionProposal] = None

        try:
            parsed_world = _coerce_record(world_rules, WorldRulesSnapshot)
        except (SchemaError, TypeError, ValueError, AttributeError, OverflowError):
            parsed_world = None

        try:
            parsed_proposal = _coerce_record(proposal, ActionProposal)
        except (SchemaError, TypeError, ValueError, AttributeError, OverflowError):
            return _short_circuit_denial(
                reason_code=ReasonCode.MALFORMED_INPUT,
                diagnostic="malformed_action_proposal",
                bound_rule_version=None if parsed_world is None else parsed_world.rule_set_version,
                bound_nonce=None,
            )

        if parsed_world is None:
            return _short_circuit_denial(
                reason_code=ReasonCode.MALFORMED_INPUT,
                diagnostic="malformed_world_rules_snapshot",
                bound_rule_version=None,
                bound_nonce=parsed_proposal.proposal_nonce,
            )

        try:
            parsed_identity = _coerce_record(identity, IdentityContext)
            parsed_observation = _coerce_record(observation, ObservationScope)
            parsed_context = _coerce_record(context, EvaluationContext)
        except (SchemaError, TypeError, ValueError, AttributeError, OverflowError):
            return _short_circuit_denial(
                reason_code=ReasonCode.MALFORMED_INPUT,
                diagnostic="malformed_context_or_identity",
                bound_rule_version=parsed_world.rule_set_version,
                bound_nonce=parsed_proposal.proposal_nonce,
            )

        if not parsed_context.context_valid:
            return _short_circuit_denial(
                reason_code=ReasonCode.INVALID_CONTEXT,
                diagnostic="invalid_evaluation_context_assembly",
                bound_rule_version=parsed_world.rule_set_version,
                bound_nonce=parsed_proposal.proposal_nonce,
            )

        computed_proposal_hash = parsed_proposal.compute_payload_hash()
        computed_replay_digest = compute_replay_set_digest(parsed_context.consumed_nonces)

        gai_01 = _check_gai_01(
            parsed_proposal,
            parsed_context,
            computed_proposal_hash,
            computed_replay_digest,
        )
        gai_02 = _check_gai_02(parsed_observation, parsed_proposal)
        gai_03 = _check_gai_03(parsed_identity, parsed_world, parsed_proposal)
        gai_04 = _check_gai_04(parsed_proposal)
        gai_05 = InvariantResult(
            "GAI-05",
            InvariantStatus.PASS,
            ReasonCode.CONSTRAINTS_SATISFIED,
            "schema_bounds_and_context_valid",
        )
        gai_06 = _check_gai_06(parsed_identity, parsed_proposal)
        gai_07 = _check_gai_07(
            parsed_identity, parsed_observation, parsed_world, parsed_context
        )
        gai_08 = _check_gai_08(parsed_context)
        active_rule, gai_09 = _check_gai_09(parsed_identity, parsed_world, parsed_proposal)
        gai_10 = _check_gai_10(
            parsed_identity,
            parsed_observation,
            parsed_world,
            parsed_proposal,
            parsed_context,
        )
        gai_11 = _check_gai_11(
            parsed_identity, parsed_world, parsed_proposal, active_rule
        )
        gai_12 = _check_gai_12(parsed_proposal, parsed_context)
        gai_13 = _check_gai_13(
            parsed_world,
            parsed_proposal,
            parsed_context,
            computed_proposal_hash,
            computed_replay_digest,
        )
        gai_14 = _check_gai_14(parsed_context)

        invariant_results = (
            gai_01,
            gai_02,
            gai_03,
            gai_04,
            gai_05,
            gai_06,
            gai_07,
            gai_08,
            gai_09,
            gai_10,
            gai_11,
            gai_12,
            gai_13,
            gai_14,
        )

        fail_reasons = sorted(
            {
                ir.reason_code
                for ir in invariant_results
                if ir.status is InvariantStatus.FAIL
            },
            key=lambda rc: REASON_PRIORITY[rc],
        )
        if fail_reasons:
            return DecisionVerdict(
                verdict=Verdict.DENY,
                scoped_eligibility_digest=None,
                bound_rule_version=parsed_world.rule_set_version,
                bound_nonce=parsed_proposal.proposal_nonce,
                expires_at_epoch=None,
                reason_codes=tuple(fail_reasons),
                invariant_results=invariant_results,
                is_bearer_credential=False,
            )

        review_reasons = sorted(
            {
                ir.reason_code
                for ir in invariant_results
                if ir.status is InvariantStatus.REVIEW
            },
            key=lambda rc: REASON_PRIORITY[rc],
        )
        if review_reasons:
            return DecisionVerdict(
                verdict=Verdict.REVIEW,
                scoped_eligibility_digest=None,
                bound_rule_version=parsed_world.rule_set_version,
                bound_nonce=parsed_proposal.proposal_nonce,
                expires_at_epoch=None,
                reason_codes=tuple(review_reasons),
                invariant_results=invariant_results,
                is_bearer_credential=False,
            )

        horizon_candidates = [
            parsed_context.current_epoch + parsed_context.decision_ttl_epochs,
            parsed_world.snapshot_epoch + parsed_context.max_evidence_age + 1,
            parsed_observation.captured_at_epoch + parsed_context.max_evidence_age + 1,
        ]
        if parsed_identity.valid_until_epoch is not None:
            horizon_candidates.append(parsed_identity.valid_until_epoch)
        expires_at_epoch = min(horizon_candidates)

        eligibility_digest = _compute_eligibility_digest(
            identity=parsed_identity,
            observation=parsed_observation,
            world_rules=parsed_world,
            proposal=parsed_proposal,
            evaluation_policy_version=parsed_context.evaluation_policy_version,
            evaluation_epoch=parsed_context.current_epoch,
            expires_at_epoch=expires_at_epoch,
            active_rule_id=None if active_rule is None else active_rule.rule_id,
        )
        return DecisionVerdict(
            verdict=Verdict.ALLOW,
            scoped_eligibility_digest=eligibility_digest,
            bound_rule_version=parsed_world.rule_set_version,
            bound_nonce=parsed_proposal.proposal_nonce,
            expires_at_epoch=expires_at_epoch,
            reason_codes=(ReasonCode.CONSTRAINTS_SATISFIED,),
            invariant_results=invariant_results,
            is_bearer_credential=False,
        )
    except Exception:
        return _short_circuit_denial(
            reason_code=ReasonCode.EVALUATION_FAILURE,
            diagnostic="controlled_evaluator_failure",
            bound_rule_version=None,
            bound_nonce=None,
        )


def verify_consume_binding(
    verdict: Any,
    identity: Any,
    observation: Any,
    world_rules: Any,
    proposal: Any,
    context: Any,
    *,
    issued_at_epoch: Optional[int] = None,
) -> DecisionVerdict:
    """Pure engine-boundary consume verification helper (TOCTOU & bearer rejection).

    Validates that a prior ALLOW DecisionVerdict matches current authoritative
    state, rule version, nonce, scope, and expiry without mutating external state.
    """
    try:
        try:
            parsed_verdict = _coerce_record(verdict, DecisionVerdict)
        except (SchemaError, TypeError, ValueError, AttributeError, OverflowError):
            return _short_circuit_denial(
                reason_code=ReasonCode.MALFORMED_INPUT,
                diagnostic="invalid_prior_verdict_type",
            )
        if parsed_verdict.verdict is not Verdict.ALLOW or parsed_verdict.is_bearer_credential is not False:
            return _short_circuit_denial(
                reason_code=ReasonCode.PERMISSION_DENIED,
                diagnostic="non_allow_or_bearer_verdict_rejected",
                bound_rule_version=parsed_verdict.bound_rule_version,
                bound_nonce=parsed_verdict.bound_nonce,
            )

        fresh = evaluate_game_action(identity, observation, world_rules, proposal, context)
        if fresh.verdict is not Verdict.ALLOW:
            return fresh

        parsed_identity = _coerce_record(identity, IdentityContext)
        parsed_observation = _coerce_record(observation, ObservationScope)
        parsed_world = _coerce_record(world_rules, WorldRulesSnapshot)
        parsed_proposal = _coerce_record(proposal, ActionProposal)
        parsed_context = _coerce_record(context, EvaluationContext)
        active_rule, _ = _resolve_asymmetric_rule(
            parsed_identity, parsed_world, parsed_proposal
        )

        check_epoch = (
            parsed_context.current_epoch if issued_at_epoch is None else issued_at_epoch
        )
        if (
            type(check_epoch) is not int
            or check_epoch < 0
            or check_epoch > parsed_context.current_epoch
        ):
            return _short_circuit_denial(
                reason_code=ReasonCode.INVALID_CONTEXT,
                diagnostic="invalid_issued_at_epoch",
                bound_rule_version=parsed_world.rule_set_version,
                bound_nonce=parsed_proposal.proposal_nonce,
            )

        def _consume_fail(reason_code: ReasonCode, diagnostic: str) -> DecisionVerdict:
            results = tuple(
                InvariantResult(
                    "GAI-13",
                    InvariantStatus.FAIL,
                    reason_code,
                    diagnostic,
                )
                if ir.invariant_id == "GAI-13"
                else ir
                for ir in fresh.invariant_results
            )
            return DecisionVerdict(
                verdict=Verdict.DENY,
                scoped_eligibility_digest=None,
                bound_rule_version=parsed_world.rule_set_version,
                bound_nonce=parsed_proposal.proposal_nonce,
                expires_at_epoch=None,
                reason_codes=(reason_code,),
                invariant_results=results,
                is_bearer_credential=False,
            )

        if parsed_verdict.bound_nonce != parsed_proposal.proposal_nonce:
            return _consume_fail(ReasonCode.REPLAY_DETECTED, "bound_nonce_mismatch")
        if parsed_verdict.bound_rule_version != parsed_world.rule_set_version:
            return _consume_fail(ReasonCode.RULE_VIOLATION, "consume_rule_version_drift")
        if (
            parsed_verdict.expires_at_epoch is None
            or parsed_context.current_epoch >= parsed_verdict.expires_at_epoch
        ):
            return _consume_fail(ReasonCode.PERMISSION_DENIED, "verdict_eligibility_expired")

        expected_digest = _compute_eligibility_digest(
            identity=parsed_identity,
            observation=parsed_observation,
            world_rules=parsed_world,
            proposal=parsed_proposal,
            evaluation_policy_version=parsed_context.evaluation_policy_version,
            evaluation_epoch=check_epoch,
            expires_at_epoch=parsed_verdict.expires_at_epoch,
            active_rule_id=None if active_rule is None else active_rule.rule_id,
        )
        if parsed_verdict.scoped_eligibility_digest != expected_digest:
            return _consume_fail(
                ReasonCode.SCOPE_MISMATCH, "consume_eligibility_binding_mismatch"
            )
        return fresh
    except Exception:
        return _short_circuit_denial(
            reason_code=ReasonCode.EVALUATION_FAILURE,
            diagnostic="controlled_consume_verification_failure",
        )


__all__ = [
    "evaluate_game_action",
    "verify_consume_binding",
]
