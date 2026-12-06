# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Quantum-Aware Migration Governance State Machine & Independent Containment (Phase 3).

Enforces:
  - M(s_i, s_j) = 1 <=> RequiredConstraints(s_i, s_j) = 1
  - Rollback blocking against restoring prohibited quantum-vulnerable configurations
  - Extended execution invariants (Section 21):
      A(x) = 0 => E(x,t) = 0
      K(x,t) = 1 => E(x,t) = 0
      ~V_C(x) => E(x,t) = 0
      RequiredPQ(x) & ~V_PQ(x) => E(x,t) = 0
      ~IntentVerified(x) => E(x,t) = 0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Tuple

from ..cybersecurity.geometric.zonotope_5d import CutAndProject5D, PrecisionMode
from .contracts import ScriptType, canonical_fingerprint
from .layers import ContainmentReleaseToken, IndependentContainmentGuard


class MigrationState(str, Enum):
    CLASSICAL_OPERATION = "CLASSICAL_OPERATION"
    EXPOSURE_ASSESSMENT = "EXPOSURE_ASSESSMENT"
    MIGRATION_PREPARATION = "MIGRATION_PREPARATION"
    HYBRID_AUTHORIZATION = "HYBRID_AUTHORIZATION"
    MIGRATION_VERIFICATION = "MIGRATION_VERIFICATION"
    QUANTUM_RESISTANT_CONFIGURATION = "QUANTUM_RESISTANT_CONFIGURATION"
    CONTAINMENT = "CONTAINMENT"


# Strictly permitted directed transitions (no unsafe rollback transitions!)
ALLOWED_TRANSITIONS: Dict[MigrationState, FrozenSet[MigrationState]] = {
    MigrationState.CLASSICAL_OPERATION: frozenset(
        {MigrationState.EXPOSURE_ASSESSMENT, MigrationState.CONTAINMENT}
    ),
    MigrationState.EXPOSURE_ASSESSMENT: frozenset(
        {MigrationState.MIGRATION_PREPARATION, MigrationState.CONTAINMENT}
    ),
    MigrationState.MIGRATION_PREPARATION: frozenset(
        {
            MigrationState.HYBRID_AUTHORIZATION,
            MigrationState.EXPOSURE_ASSESSMENT,  # Pre-commitment abort only
            MigrationState.CONTAINMENT,
        }
    ),
    MigrationState.HYBRID_AUTHORIZATION: frozenset(
        {MigrationState.MIGRATION_VERIFICATION, MigrationState.CONTAINMENT}
    ),
    MigrationState.MIGRATION_VERIFICATION: frozenset(
        {MigrationState.QUANTUM_RESISTANT_CONFIGURATION, MigrationState.CONTAINMENT}
    ),
    MigrationState.QUANTUM_RESISTANT_CONFIGURATION: frozenset(
        {MigrationState.CONTAINMENT}
    ),
    MigrationState.CONTAINMENT: frozenset({MigrationState.EXPOSURE_ASSESSMENT}),
}

QUANTUM_SAFE_MIGRATION_SCRIPTS = frozenset(
    {
        ScriptType.BIP360_P2MR_SIMULATED,
        ScriptType.HYBRID_PQ_MULTISIG_SIMULATED,
        ScriptType.P2TR_SCRIPT_ONLY,
        ScriptType.P2WSH,
    }
)


@dataclass(frozen=True)
class MigrationTransitionEvidence:
    target_state: MigrationState
    classical_sig_valid: bool
    pq_sig_valid: bool
    intent_verified: bool
    environment_clean: bool
    destination_script: ScriptType
    pq_keys_registered: bool
    exposed_utxos_remaining: int
    # Normalized 5D migration state vector (crypto_posture, exposure, intent, authority, integrity)
    operational_state_5d: Tuple[float, float, float, float, float]
    containment_release_token: Optional[ContainmentReleaseToken] = None
    explicit_authorization: bool = True
    acknowledge_integrity_fault: bool = False


@dataclass(frozen=True)
class MigrationTransitionDecision:
    executed: bool
    from_state: MigrationState
    to_state: MigrationState
    reason: str
    geometric_admissible: Optional[bool]
    containment_active: bool
    audit_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "audit_id",
            canonical_fingerprint(
                "migration-transition/v1",
                {
                    "executed": self.executed,
                    "from": self.from_state.value,
                    "to": self.to_state.value,
                    "reason": self.reason,
                    "geo": self.geometric_admissible,
                    "contained": self.containment_active,
                },
            ),
        )


@dataclass(frozen=True)
class ExecutionGateInputs:
    """Inputs to the formal Section 21 post-quantum execution invariant gate."""

    v_classical: bool
    v_pq: bool
    required_pq: bool
    intent_verified: bool
    permissions_valid: bool
    tx_integrity_valid: bool
    geometric_admissible: bool
    containment_active: bool


def evaluate_post_quantum_execution_gate(
    inputs: ExecutionGateInputs,
) -> Tuple[bool, str]:
    """Strict formal execution gate enforcing ALL Section 21 invariants:

    A(x)=0 => E=0
    K(x,t)=1 => E=0
    ~V_C(x) => E=0
    RequiredPQ(x) & ~V_PQ(x) => E=0
    ~IntentVerified(x) => E=0
    """
    if inputs.containment_active is not False:
        return False, "CONTAINMENT_ACTIVE"
    if inputs.v_classical is not True:
        return False, "CLASSICAL_SIGNATURE_INVALID"
    if inputs.required_pq is True and inputs.v_pq is not True:
        return False, "REQUIRED_PQ_SIGNATURE_INVALID"
    if inputs.intent_verified is not True:
        return False, "INTENT_NOT_VERIFIED"
    if inputs.permissions_valid is not True:
        return False, "PERMISSIONS_INVALID"
    if inputs.tx_integrity_valid is not True:
        return False, "TX_INTEGRITY_INVALID"
    if inputs.geometric_admissible is not True:
        return False, "GEOMETRIC_NOT_ADMISSIBLE"
    return True, "EXECUTION_AUTHORIZED_SIMULATED"


class QuantumMigrationStateMachine:
    """Controlled state machine governing classical-to-PQ wallet migration."""

    def __init__(
        self,
        containment: IndependentContainmentGuard,
        *,
        zonotope_scale: float = 0.85,
        enforce_geometric_constraint: bool = True,
    ) -> None:
        self.state: MigrationState = MigrationState.CLASSICAL_OPERATION
        self.containment = containment
        self.zonotope_scale = zonotope_scale
        self.enforce_geometric_constraint = enforce_geometric_constraint
        self._proj5 = CutAndProject5D.bi_injective(PrecisionMode.CONTROLLED_DECIMAL_80)
        self.history: List[MigrationTransitionDecision] = []
        self.prohibited_classical_locked: bool = False

    def transition(
        self, ev: MigrationTransitionEvidence
    ) -> MigrationTransitionDecision:
        from_state = self.state
        target = ev.target_state

        def _reject_and_maybe_contain(
            reason: str, *, latch: bool = False, geo_ok: Optional[bool] = None
        ) -> MigrationTransitionDecision:
            if latch:
                self.containment.trigger(f"migration_fault:{reason}")
                self.state = MigrationState.CONTAINMENT
            dec = MigrationTransitionDecision(
                executed=False,
                from_state=from_state,
                to_state=self.state,
                reason=reason,
                geometric_admissible=geo_ok,
                containment_active=self.containment.active,
            )
            self.history.append(dec)
            return dec

        # Explicit transition to CONTAINMENT always allowed
        if target is MigrationState.CONTAINMENT:
            self.containment.trigger("explicit_migration_containment")
            self.state = MigrationState.CONTAINMENT
            dec = MigrationTransitionDecision(
                executed=True,
                from_state=from_state,
                to_state=MigrationState.CONTAINMENT,
                reason="EXPLICIT_CONTAINMENT_ENTERED",
                geometric_admissible=None,
                containment_active=True,
            )
            self.history.append(dec)
            return dec

        # Recovery from CONTAINMENT requires independent authority token
        if from_state is MigrationState.CONTAINMENT or self.containment.active:
            if from_state is MigrationState.CONTAINMENT and not self.containment.active:
                # Inconsistent state: migration claims CONTAINMENT while guard is inactive.
                self.containment.trigger(
                    "inconsistent_migration_containment_state",
                    integrity_compromised=True,
                )
                return _reject_and_maybe_contain("CONTAINMENT_STATE_INCONSISTENT")
            if self.containment.active and self.state is not MigrationState.CONTAINMENT:
                self.state = MigrationState.CONTAINMENT
                return _reject_and_maybe_contain("CONTAINMENT_BLOCKS_TRANSITION")
            if (
                from_state is MigrationState.CONTAINMENT
                and target is MigrationState.EXPOSURE_ASSESSMENT
                and ev.containment_release_token is not None
                and ev.explicit_authorization
                and ev.environment_clean
                and self.containment.clear_with_authority(
                    ev.containment_release_token,
                    acknowledge_integrity_fault=ev.acknowledge_integrity_fault,
                )
            ):
                self.state = MigrationState.EXPOSURE_ASSESSMENT
                dec = MigrationTransitionDecision(
                    executed=True,
                    from_state=from_state,
                    to_state=self.state,
                    reason="CONTAINMENT_CLEARED_BY_INDEPENDENT_AUTHORITY",
                    geometric_admissible=None,
                    containment_active=False,
                )
                self.history.append(dec)
                return dec
            return _reject_and_maybe_contain("CONTAINMENT_BLOCKS_TRANSITION")

        # Anti-rollback & transition graph enforcement
        if target not in ALLOWED_TRANSITIONS[from_state]:
            is_rollback = target is MigrationState.CLASSICAL_OPERATION or (
                self.prohibited_classical_locked
                and target
                in (
                    MigrationState.EXPOSURE_ASSESSMENT,
                    MigrationState.MIGRATION_PREPARATION,
                )
            )
            return _reject_and_maybe_contain(
                (
                    "UNSAFE_ROLLBACK_ATTEMPT"
                    if is_rollback
                    else "INVALID_STATE_TRANSITION"
                ),
                latch=True,
            )

        if (
            self.prohibited_classical_locked
            and target is MigrationState.CLASSICAL_OPERATION
        ):
            return _reject_and_maybe_contain("PROHIBITED_VULNERABLE_STATE", latch=True)

        # Environment & intent prerequisites
        if not ev.environment_clean:
            return _reject_and_maybe_contain("ENVIRONMENT_COMPROMISED", latch=True)
        if not ev.intent_verified:
            return _reject_and_maybe_contain("INTENT_NOT_VERIFIED")

        # Evaluate experimental migration geometric window
        zono_eval = self._proj5.evaluate_zonotope(
            ev.operational_state_5d, scale=self.zonotope_scale
        )
        geo_ok = zono_eval.member

        # State-specific mandatory security invariants M(s_i, s_j)
        if target is MigrationState.MIGRATION_PREPARATION:
            if (
                ev.destination_script not in QUANTUM_SAFE_MIGRATION_SCRIPTS
                or not ev.pq_keys_registered
            ):
                return _reject_and_maybe_contain(
                    "INSECURE_MIGRATION_DESTINATION_OR_KEY", geo_ok=geo_ok
                )

        elif target is MigrationState.HYBRID_AUTHORIZATION:
            if not (ev.classical_sig_valid and ev.pq_sig_valid):
                return _reject_and_maybe_contain(
                    "HYBRID_DUAL_SIGNATURE_REQUIRED", latch=True, geo_ok=geo_ok
                )
            if self.enforce_geometric_constraint and not geo_ok:
                return _reject_and_maybe_contain(
                    "MIGRATION_GEOMETRIC_VETO", geo_ok=False
                )

        elif target is MigrationState.MIGRATION_VERIFICATION:
            if not (ev.classical_sig_valid and ev.pq_sig_valid):
                return _reject_and_maybe_contain(
                    "MIGRATION_VERIFICATION_SIG_FAILED", latch=True, geo_ok=geo_ok
                )
            if ev.exposed_utxos_remaining != 0:
                return _reject_and_maybe_contain(
                    "EXPOSED_LEGACY_UTXOS_REMAIN", geo_ok=geo_ok
                )
            self.prohibited_classical_locked = True

        elif target is MigrationState.QUANTUM_RESISTANT_CONFIGURATION:
            if (
                not ev.pq_sig_valid
                or ev.exposed_utxos_remaining != 0
                or ev.destination_script not in QUANTUM_SAFE_MIGRATION_SCRIPTS
            ):
                return _reject_and_maybe_contain(
                    "PQ_FINALIZATION_INCOMPLETE", latch=True, geo_ok=geo_ok
                )
            self.prohibited_classical_locked = True

        if self.enforce_geometric_constraint and not geo_ok:
            return _reject_and_maybe_contain("MIGRATION_GEOMETRIC_VETO", geo_ok=False)

        self.state = target
        dec = MigrationTransitionDecision(
            executed=True,
            from_state=from_state,
            to_state=target,
            reason="TRANSITION_VERIFIED",
            geometric_admissible=geo_ok,
            containment_active=self.containment.active,
        )
        self.history.append(dec)
        return dec

    def clone(
        self, containment: Optional[IndependentContainmentGuard] = None
    ) -> QuantumMigrationStateMachine:
        """Create a staged copy sharing the immutable zonotope projector."""
        copy_sm = object.__new__(QuantumMigrationStateMachine)
        copy_sm.state = self.state
        copy_sm.containment = (
            containment if containment is not None else self.containment
        )
        copy_sm.zonotope_scale = self.zonotope_scale
        copy_sm.enforce_geometric_constraint = self.enforce_geometric_constraint
        copy_sm._proj5 = self._proj5
        copy_sm.history = list(self.history)
        copy_sm.prohibited_classical_locked = self.prohibited_classical_locked
        return copy_sm

    def restore_from(self, other: QuantumMigrationStateMachine) -> None:
        """Commit staged migration state machine fields."""
        self.state = other.state
        self.history = list(other.history)
        self.prohibited_classical_locked = other.prohibited_classical_locked

    def restore_persisted_state(
        self, *, state: MigrationState, prohibited_classical_locked: bool
    ) -> None:
        """Restore validated persisted migration state."""
        self.state = state
        self.prohibited_classical_locked = prohibited_classical_locked
        self.history = []
