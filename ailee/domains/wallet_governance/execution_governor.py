# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 5A Independent Wallet Execution Governor (Experimental).

Implements and enforces the Phase 5 execution invariant on top of the existing
PersistentWalletSimulator:

    E(x, t) = C(x, t) & I(x, t) & P(x, t) & F(x, t) & (~K(x, t))

Where:
  - C(x, t): Cryptographic verification (regtest/testnet, value conservation, V_C / V_PQ)
  - I(x, t): Independently authenticated intent bound via isolated IntentAuthority
  - P(x, t): Verified operational permissions (spend, velocity, fee, anti-downgrade, reuse)
  - F(x, t): Freshness and durable state continuity (replay, nonce, expiry, store integrity)
  - K(x, t): Independent containment guard (K = 1 => E = 0 unconditionally)
  - E(x, t): Simulated execution permission

Geometric and statistical telemetry (5D zonotope, 8D sqrt(2), temporal shadow
observers) remains STRICTLY ADVISORY and can never satisfy or veto E(x, t).

Simulated regtest/testnet experimental governance only. Protects the governed
wallet execution path; cannot stop an external adversary from broadcasting a
consensus-valid transaction directly if raw private keys leave the wallet.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import (
    Any,
    Dict,
    FrozenSet,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Union,
    runtime_checkable,
)

from .contracts import (
    MAX_SATOSHIS,
    QUANTUM_EXPOSED_SCRIPTS,
    IntentRecord,
    NetworkMode,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    WalletDenialReason,
    WalletGovernanceDecision,
    WalletPolicyConfig,
    WalletStateVector,
    canonical_fingerprint,
    compute_inputs_commitment_hex,
    compute_outputs_commitment_hex,
    is_simulated_test_address,
)
from .layers import (
    ClassicalVerifier,
    GeometricWalletObserver,
    HmacTestFixtureVerifier,
    PQVerifierProtocol,
    check_enrolled_signing_keys,
    validate_cryptographic_layer,
    validate_operational_layer,
)
from .migration import MigrationState
from .persistence import (
    GENESIS_PREV_DIGEST,
    ContinuityWitnessProtocol,
    FileContinuityWitness,
    PersistentWalletSimulator,
    QuorumContinuityWitness,
    RecoveryDecision,
    normalize_governance_state,
    policy_from_snapshot,
    policy_to_snapshot,
)
from .pqc_hybrid import HybridBindingContext, PQSignatureAlgorithm
from .temporal_shadow import TemporalShadowMonitor, TemporalShadowObservation
from .temporal_shadow_phase4c import (
    ClippedTemporalShadowMonitor,
    ClippedTemporalShadowObservation,
)

PHASE5_GOVERNOR_POLICY_ID = "ailee/wallet-execution-governor/phase5a/experimental/v1"
MIN_INTENT_SECRET_BYTES = 16


class Phase5DenialReason(str, Enum):
    NONE = "NONE"
    CONTAINMENT_ACTIVE = "CONTAINMENT_ACTIVE"
    STATE_CONTINUITY_FAILED = "STATE_CONTINUITY_FAILED"
    MAINNET_FORBIDDEN = "MAINNET_FORBIDDEN"
    MALFORMED_CANDIDATE = "MALFORMED_CANDIDATE"
    INVALID_AMOUNT_OR_FEE = "INVALID_AMOUNT_OR_FEE"
    VALUE_CONSERVATION_VIOLATION = "VALUE_CONSERVATION_VIOLATION"
    INVALID_CLASSICAL_SIGNATURE = "INVALID_CLASSICAL_SIGNATURE"
    INVALID_PQ_SIGNATURE = "INVALID_PQ_SIGNATURE"
    UNENROLLED_SIGNING_KEY = "UNENROLLED_SIGNING_KEY"
    PQ_APPROVER_REQUIRED = "PQ_APPROVER_REQUIRED"
    INPUT_COMMITMENT_REQUIRED = "INPUT_COMMITMENT_REQUIRED"
    EXPLICIT_EVAL_TIME_REQUIRED = "EXPLICIT_EVAL_TIME_REQUIRED"
    MISSING_AUTHENTICATED_INTENT = "MISSING_AUTHENTICATED_INTENT"
    INVALID_INTENT_AUTH = "INVALID_INTENT_AUTH"
    INTENT_WALLET_OR_CONTEXT_MISMATCH = "INTENT_WALLET_OR_CONTEXT_MISMATCH"
    INTENT_TX_MISMATCH = "INTENT_TX_MISMATCH"
    INTENT_QUORUM_INSUFFICIENT = "INTENT_QUORUM_INSUFFICIENT"
    INTENT_SIGNER_NOT_INDEPENDENT = "INTENT_SIGNER_NOT_INDEPENDENT"
    INTENT_APPROVER_REVOKED = "INTENT_APPROVER_REVOKED"
    INTENT_POLICY_EPOCH_STALE = "INTENT_POLICY_EPOCH_STALE"
    INTENT_EXPIRED = "INTENT_EXPIRED"
    INTENT_REPLAYED = "INTENT_REPLAYED"
    ENVIRONMENT_COMPROMISED = "ENVIRONMENT_COMPROMISED"
    DOWNGRADE_ATTEMPT = "DOWNGRADE_ATTEMPT"
    PROHIBITED_CLASSICAL_LOCKED = "PROHIBITED_CLASSICAL_LOCKED"
    PERMISSION_LIMIT_EXCEEDED = "PERMISSION_LIMIT_EXCEEDED"
    UNSAFE_ADDRESS_REUSE = "UNSAFE_ADDRESS_REUSE"
    QUANTUM_EXPOSED_SCRIPT_FORBIDDEN = "QUANTUM_EXPOSED_SCRIPT_FORBIDDEN"
    TX_REPLAY_OR_STALE = "TX_REPLAY_OR_STALE"
    POLICY_TRANSITION_DENIED = "POLICY_TRANSITION_DENIED"
    POLICY_ROLLBACK_OR_STALE = "POLICY_ROLLBACK_OR_STALE"
    UNAUTHORIZED_THRESHOLD_REDUCTION = "UNAUTHORIZED_THRESHOLD_REDUCTION"
    REVOKED_CREDENTIAL_OR_KEY = "REVOKED_CREDENTIAL_OR_KEY"
    RECOVERY_DENIED = "RECOVERY_DENIED"


_CRYPTO_REASON_MAP = {
    WalletDenialReason.MAINNET_FORBIDDEN: Phase5DenialReason.MAINNET_FORBIDDEN,
    WalletDenialReason.MALFORMED_CANDIDATE: Phase5DenialReason.MALFORMED_CANDIDATE,
    WalletDenialReason.INVALID_AMOUNT_OR_FEE: Phase5DenialReason.INVALID_AMOUNT_OR_FEE,
    WalletDenialReason.VALUE_CONSERVATION_VIOLATION: (
        Phase5DenialReason.VALUE_CONSERVATION_VIOLATION
    ),
    WalletDenialReason.INVALID_CLASSICAL_SIGNATURE: (
        Phase5DenialReason.INVALID_CLASSICAL_SIGNATURE
    ),
    WalletDenialReason.INVALID_PQ_SIGNATURE: Phase5DenialReason.INVALID_PQ_SIGNATURE,
    WalletDenialReason.UNENROLLED_SIGNING_KEY: (
        Phase5DenialReason.UNENROLLED_SIGNING_KEY
    ),
}

_PHASE5_TO_WALLET_DENIAL = {
    Phase5DenialReason.CONTAINMENT_ACTIVE: WalletDenialReason.CONTAINMENT_ACTIVE,
    Phase5DenialReason.STATE_CONTINUITY_FAILED: WalletDenialReason.CONTAINMENT_ACTIVE,
    Phase5DenialReason.MAINNET_FORBIDDEN: WalletDenialReason.MAINNET_FORBIDDEN,
    Phase5DenialReason.MALFORMED_CANDIDATE: WalletDenialReason.MALFORMED_CANDIDATE,
    Phase5DenialReason.INVALID_AMOUNT_OR_FEE: WalletDenialReason.INVALID_AMOUNT_OR_FEE,
    Phase5DenialReason.VALUE_CONSERVATION_VIOLATION: (
        WalletDenialReason.VALUE_CONSERVATION_VIOLATION
    ),
    Phase5DenialReason.INVALID_CLASSICAL_SIGNATURE: (
        WalletDenialReason.INVALID_CLASSICAL_SIGNATURE
    ),
    Phase5DenialReason.INVALID_PQ_SIGNATURE: WalletDenialReason.INVALID_PQ_SIGNATURE,
    Phase5DenialReason.UNENROLLED_SIGNING_KEY: (
        WalletDenialReason.UNENROLLED_SIGNING_KEY
    ),
    Phase5DenialReason.PQ_APPROVER_REQUIRED: (
        WalletDenialReason.AUTHORITY_OR_VELOCITY_EXCEEDED
    ),
    Phase5DenialReason.INPUT_COMMITMENT_REQUIRED: WalletDenialReason.INTENT_MISMATCH,
    Phase5DenialReason.EXPLICIT_EVAL_TIME_REQUIRED: (
        WalletDenialReason.REPLAY_OR_STALE_STATE
    ),
    Phase5DenialReason.MISSING_AUTHENTICATED_INTENT: WalletDenialReason.INTENT_MISMATCH,
    Phase5DenialReason.INVALID_INTENT_AUTH: WalletDenialReason.INTENT_MISMATCH,
    Phase5DenialReason.INTENT_WALLET_OR_CONTEXT_MISMATCH: (
        WalletDenialReason.INTENT_MISMATCH
    ),
    Phase5DenialReason.INTENT_TX_MISMATCH: WalletDenialReason.INTENT_MISMATCH,
    Phase5DenialReason.INTENT_QUORUM_INSUFFICIENT: (
        WalletDenialReason.AUTHORITY_OR_VELOCITY_EXCEEDED
    ),
    Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT: (
        WalletDenialReason.ENVIRONMENT_COMPROMISED
    ),
    Phase5DenialReason.INTENT_APPROVER_REVOKED: (
        WalletDenialReason.AUTHORITY_OR_VELOCITY_EXCEEDED
    ),
    Phase5DenialReason.INTENT_POLICY_EPOCH_STALE: (
        WalletDenialReason.REPLAY_OR_STALE_STATE
    ),
    Phase5DenialReason.INTENT_EXPIRED: WalletDenialReason.REPLAY_OR_STALE_STATE,
    Phase5DenialReason.INTENT_REPLAYED: WalletDenialReason.REPLAY_OR_STALE_STATE,
    Phase5DenialReason.ENVIRONMENT_COMPROMISED: (
        WalletDenialReason.ENVIRONMENT_COMPROMISED
    ),
    Phase5DenialReason.DOWNGRADE_ATTEMPT: WalletDenialReason.DOWNGRADE_ATTEMPT,
    Phase5DenialReason.PROHIBITED_CLASSICAL_LOCKED: (
        WalletDenialReason.DOWNGRADE_ATTEMPT
    ),
    Phase5DenialReason.PERMISSION_LIMIT_EXCEEDED: (
        WalletDenialReason.AUTHORITY_OR_VELOCITY_EXCEEDED
    ),
    Phase5DenialReason.UNSAFE_ADDRESS_REUSE: WalletDenialReason.UNSAFE_ADDRESS_REUSE,
    Phase5DenialReason.QUANTUM_EXPOSED_SCRIPT_FORBIDDEN: (
        WalletDenialReason.QUANTUM_EXPOSED_SCRIPT_FORBIDDEN
    ),
    Phase5DenialReason.TX_REPLAY_OR_STALE: WalletDenialReason.REPLAY_OR_STALE_STATE,
    Phase5DenialReason.POLICY_TRANSITION_DENIED: (
        WalletDenialReason.AUTHORITY_OR_VELOCITY_EXCEEDED
    ),
    Phase5DenialReason.POLICY_ROLLBACK_OR_STALE: WalletDenialReason.DOWNGRADE_ATTEMPT,
    Phase5DenialReason.UNAUTHORIZED_THRESHOLD_REDUCTION: (
        WalletDenialReason.DOWNGRADE_ATTEMPT
    ),
    Phase5DenialReason.REVOKED_CREDENTIAL_OR_KEY: (
        WalletDenialReason.ENVIRONMENT_COMPROMISED
    ),
    Phase5DenialReason.RECOVERY_DENIED: WalletDenialReason.CONTAINMENT_ACTIVE,
}


def create_phase5_policy(
    *,
    require_pq_hybrid: bool = False,
    min_policy_version: int = 2,
    max_spend_sats: int = 50_000_000,
    daily_velocity_limit_sats: int = 100_000_000,
    max_fee_sats: int = 200_000,
    max_fee_rate_sat_vb: float = 150.0,
    max_age_ms: int = 60_000,
    forbid_address_reuse: bool = True,
    forbid_quantum_exposed_scripts: bool = True,
    require_pq_approvers: Optional[bool] = None,
    enforce_enrolled_pubkeys: Optional[bool] = None,
    enrolled_pq_pubkeys: Tuple[str, ...] = (),
    enrolled_classical_pubkeys: Tuple[str, ...] = (),
    require_hybrid_binding: Optional[bool] = None,
    require_bound_inputs: Optional[bool] = None,
    require_explicit_eval_time: Optional[bool] = None,
    require_cross_domain_policy_transition: bool = False,
    require_cross_domain_remediation: bool = False,
) -> WalletPolicyConfig:
    """Create a Phase 5 policy with geometric/statistical telemetry strictly advisory.

    When `require_pq_hybrid=True`, all CFR hardening controls (F1 PQ approvers,
    F2 key pinning, F5 context-bound hybrid signatures, F6 input & explicit
    clock commitments) default ON unless explicitly overridden for isolated
    non-CFR compatibility checks.
    """
    eff_cfr = bool(require_pq_hybrid)
    return WalletPolicyConfig(
        min_policy_version=min_policy_version,
        forbid_address_reuse=forbid_address_reuse,
        forbid_quantum_exposed_scripts=forbid_quantum_exposed_scripts,
        max_spend_sats=max_spend_sats,
        daily_velocity_limit_sats=daily_velocity_limit_sats,
        max_fee_sats=max_fee_sats,
        max_fee_rate_sat_vb=max_fee_rate_sat_vb,
        max_age_ms=max_age_ms,
        require_pq_hybrid=require_pq_hybrid,
        allow_geometric_veto=False,
        require_pq_approvers=(
            eff_cfr if require_pq_approvers is None else require_pq_approvers
        ),
        enforce_enrolled_pubkeys=(
            eff_cfr
            if enforce_enrolled_pubkeys is None
            else enforce_enrolled_pubkeys
        ),
        enrolled_pq_pubkeys=tuple(
            sorted({k.strip().lower() for k in enrolled_pq_pubkeys if k.strip()})
        ),
        enrolled_classical_pubkeys=tuple(
            sorted(
                {k.strip().lower() for k in enrolled_classical_pubkeys if k.strip()}
            )
        ),
        require_hybrid_binding=(
            eff_cfr if require_hybrid_binding is None else require_hybrid_binding
        ),
        require_bound_inputs=(
            eff_cfr if require_bound_inputs is None else require_bound_inputs
        ),
        require_explicit_eval_time=(
            eff_cfr
            if require_explicit_eval_time is None
            else require_explicit_eval_time
        ),
        require_cross_domain_policy_transition=require_cross_domain_policy_transition,
        require_cross_domain_remediation=require_cross_domain_remediation,
    )


def create_kappa2_hardened_policy(
    *,
    enrolled_pq_pubkeys: Sequence[str],
    enrolled_classical_pubkeys: Sequence[str] = (),
    min_policy_version: int = 2,
    max_spend_sats: int = 50_000_000,
    daily_velocity_limit_sats: int = 100_000_000,
    max_fee_sats: int = 200_000,
    max_fee_rate_sat_vb: float = 150.0,
    max_age_ms: int = 60_000,
    forbid_address_reuse: bool = True,
    forbid_quantum_exposed_scripts: bool = True,
) -> WalletPolicyConfig:
    """Create a Phase 6 multi-domain hardened policy with cross-domain co-auth locks."""
    return create_phase5_policy(
        require_pq_hybrid=True,
        min_policy_version=min_policy_version,
        max_spend_sats=max_spend_sats,
        daily_velocity_limit_sats=daily_velocity_limit_sats,
        max_fee_sats=max_fee_sats,
        max_fee_rate_sat_vb=max_fee_rate_sat_vb,
        max_age_ms=max_age_ms,
        forbid_address_reuse=forbid_address_reuse,
        forbid_quantum_exposed_scripts=forbid_quantum_exposed_scripts,
        require_pq_approvers=True,
        enforce_enrolled_pubkeys=True,
        enrolled_pq_pubkeys=tuple(enrolled_pq_pubkeys),
        enrolled_classical_pubkeys=tuple(enrolled_classical_pubkeys),
        require_hybrid_binding=True,
        require_bound_inputs=True,
        require_explicit_eval_time=True,
        require_cross_domain_policy_transition=True,
        require_cross_domain_remediation=True,
    )


def create_cfr_hardened_policy(
    *,
    enrolled_pq_pubkeys: Sequence[str],
    enrolled_classical_pubkeys: Sequence[str] = (),
    min_policy_version: int = 2,
    max_spend_sats: int = 50_000_000,
    daily_velocity_limit_sats: int = 100_000_000,
    max_fee_sats: int = 200_000,
    max_fee_rate_sat_vb: float = 150.0,
    max_age_ms: int = 60_000,
    forbid_address_reuse: bool = True,
    forbid_quantum_exposed_scripts: bool = True,
) -> WalletPolicyConfig:
    """Create a v10.5.0 CFR-hardened policy enabling F1, F2, F5, and F6 controls."""
    return create_phase5_policy(
        require_pq_hybrid=True,
        min_policy_version=min_policy_version,
        max_spend_sats=max_spend_sats,
        daily_velocity_limit_sats=daily_velocity_limit_sats,
        max_fee_sats=max_fee_sats,
        max_fee_rate_sat_vb=max_fee_rate_sat_vb,
        max_age_ms=max_age_ms,
        forbid_address_reuse=forbid_address_reuse,
        forbid_quantum_exposed_scripts=forbid_quantum_exposed_scripts,
        require_pq_approvers=True,
        enforce_enrolled_pubkeys=True,
        enrolled_pq_pubkeys=tuple(enrolled_pq_pubkeys),
        enrolled_classical_pubkeys=tuple(enrolled_classical_pubkeys),
        require_hybrid_binding=True,
        require_bound_inputs=True,
        require_explicit_eval_time=True,
    )


@dataclass(frozen=True)
class InvariantVector:
    """Boolean evaluation of E(x, t) = C & I & P & F & (~K)."""

    c_crypto_valid: bool
    i_intent_authenticated: bool
    p_permissions_valid: bool
    f_freshness_continuity_valid: bool
    k_containment_active: bool
    execution_permitted: bool


def evaluate_execution_invariant(
    *,
    c_crypto_valid: bool,
    i_intent_authenticated: bool,
    p_permissions_valid: bool,
    f_freshness_continuity_valid: bool,
    k_containment_active: bool,
) -> InvariantVector:
    """Evaluate E(x, t) = C(x, t) & I(x, t) & P(x, t) & F(x, t) & (~K(x, t))."""
    for flag in (
        c_crypto_valid,
        i_intent_authenticated,
        p_permissions_valid,
        f_freshness_continuity_valid,
        k_containment_active,
    ):
        if type(flag) is not bool:
            raise TypeError("All Phase 5 invariant inputs must strictly be booleans")
    permitted = (
        c_crypto_valid
        and i_intent_authenticated
        and p_permissions_valid
        and f_freshness_continuity_valid
        and (not k_containment_active)
    )
    return InvariantVector(
        c_crypto_valid=c_crypto_valid,
        i_intent_authenticated=i_intent_authenticated,
        p_permissions_valid=p_permissions_valid,
        f_freshness_continuity_valid=f_freshness_continuity_valid,
        k_containment_active=k_containment_active,
        execution_permitted=permitted,
    )


@dataclass(frozen=True)
class AdvisoryTelemetry:
    """Non-authorizing geometric and temporal shadow telemetry."""

    geometric_admissible: Optional[bool]
    zonotope_gauge: Optional[float]
    sqrt2_margin_ticks: Optional[int]
    temporal_coupled_score: Optional[float] = None
    temporal_uncoupled_score: Optional[float] = None
    temporal_cov_score: Optional[float] = None
    temporal_clipped_score: Optional[float] = None
    telemetry_fault_isolated: bool = False
    authorizing: bool = field(init=False, default=False)


@dataclass(frozen=True)
class IntentVerificationOutcome:
    """Normalized outcome returned by symmetric or asymmetric intent verifiers."""

    verified: bool
    reason: Phase5DenialReason
    trigger_containment: bool
    authenticated: bool
    intent_id: Optional[str]
    issued_at_ms: Optional[int]
    expires_at_ms: Optional[int]
    intent: Optional[IntentRecord]
    verified_quorum_count: Optional[int] = None


@runtime_checkable
class IntentVerifierProtocol(Protocol):
    """Protocol for Phase 5 independent intent verification authorities."""

    def verify_submission(
        self,
        auth_intent: object,
        tx: object,
        wallet_id: str,
    ) -> IntentVerificationOutcome: ...


@dataclass(frozen=True)
class AuthenticatedIntent:
    """Independently authenticated intent bound to wallet context and time window."""

    intent_id: str
    issuer_id: str
    wallet_id: str
    network: NetworkMode
    action_kind: WalletActionKind
    issued_at_ms: int
    expires_at_ms: int
    intent: IntentRecord
    mac_hex: str


def is_non_empty_str(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def is_non_bool_int(value: object) -> bool:
    return type(value) is int


def validate_intent_record(intent: object) -> bool:
    if not isinstance(intent, IntentRecord) or type(intent) is not IntentRecord:
        return False
    if not is_non_empty_str(intent.request_id):
        return False
    if not is_simulated_test_address(intent.expected_recipient_address):
        return False
    if (
        not is_non_bool_int(intent.expected_spend_sats)
        or intent.expected_spend_sats <= 0
        or intent.expected_spend_sats > MAX_SATOSHIS
    ):
        return False
    if (
        not is_non_bool_int(intent.max_fee_sats)
        or intent.max_fee_sats <= 0
        or intent.max_fee_sats > MAX_SATOSHIS
    ):
        return False
    if type(intent.owned_change_addresses) is not tuple or any(
        not is_simulated_test_address(addr) for addr in intent.owned_change_addresses
    ):
        return False
    if (
        not is_non_bool_int(intent.required_quorum_approvals)
        or intent.required_quorum_approvals < 1
        or not is_non_bool_int(intent.obtained_quorum_approvals)
        or intent.obtained_quorum_approvals < 0
    ):
        return False
    if type(intent.environment_attested_clean) is not bool:
        return False
    if not is_non_bool_int(intent.current_time_ms) or intent.current_time_ms < 0:
        return False
    for opt_hex in (intent.expected_inputs_digest, intent.expected_outputs_digest):
        if opt_hex is not None:
            if type(opt_hex) is not str or len(opt_hex.strip()) != 64:
                return False
            try:
                bytes.fromhex(opt_hex.strip())
            except ValueError:
                return False
    return True


def compute_governed_signing_message(
    tx: WalletCandidateTx,
    auth_intent: object,
    *,
    policy_epoch: int = 1,
    require_hybrid_binding: bool = True,
) -> bytes:
    """Compute the exact canonical message signed by classical and PQ wallet keys."""
    base_msg = tx.canonical_message_bytes()
    if not require_hybrid_binding:
        return base_msg
    from .trust_separation import QuorumAuthenticatedIntent, quorum_intent_commitment_bytes

    if isinstance(auth_intent, QuorumAuthenticatedIntent):
        commitment = quorum_intent_commitment_bytes(
            intent_id=auth_intent.intent_id,
            wallet_id=auth_intent.wallet_id,
            network=auth_intent.network,
            action_kind=auth_intent.action_kind,
            issued_at_ms=auth_intent.issued_at_ms,
            expires_at_ms=auth_intent.expires_at_ms,
            intent=auth_intent.intent,
            policy_epoch=auth_intent.policy_epoch,
        )
        intent_digest_hex = hashlib.sha256(commitment).hexdigest()
    elif isinstance(auth_intent, AuthenticatedIntent):
        intent_digest_hex = auth_intent.mac_hex.lower()
    else:
        raise ValueError("auth_intent required for context-bound hybrid signing")

    if not tx.pq_algorithm or not tx.pq_pubkey_hex:
        raise ValueError("pq_algorithm and pq_pubkey_hex required for hybrid binding")
    ctx = HybridBindingContext(
        network=tx.network,
        tx_commitment_bytes=base_msg,
        classical_alg="secp256k1-ECDSA-SHA256",
        pq_alg=PQSignatureAlgorithm(tx.pq_algorithm),
        classical_pubkey_bytes=bytes.fromhex(tx.classical_pubkey_hex),
        pq_pubkey_bytes=bytes.fromhex(tx.pq_pubkey_hex),
        policy_epoch=policy_epoch,
        intent_digest_hex=intent_digest_hex,
    )
    return ctx.canonical_message()


def canonical_intent_bytes(domain: str, payload: Dict[str, Any]) -> bytes:
    """Deterministic ASCII canonical commitment bytes for Phase 5 intent tokens."""
    return json.dumps(
        [domain, payload],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def check_intent_tx_binding(
    *,
    tx: object,
    intent: IntentRecord,
    expected_wallet_id: str,
    token_wallet_id: str,
    token_network: NetworkMode,
    token_action_kind: WalletActionKind,
) -> Tuple[bool, Phase5DenialReason]:
    """Shared strict binding check between an intent token and candidate transaction."""
    if token_wallet_id != expected_wallet_id:
        return False, Phase5DenialReason.INTENT_WALLET_OR_CONTEXT_MISMATCH
    if (
        not isinstance(tx, WalletCandidateTx)
        or type(tx) is not WalletCandidateTx
        or type(tx.outputs) is not tuple
        or any(type(o) is not TxOutputSpec for o in tx.outputs)
    ):
        return False, Phase5DenialReason.INTENT_TX_MISMATCH
    if token_network is not tx.network or token_action_kind is not tx.action_kind:
        return False, Phase5DenialReason.INTENT_WALLET_OR_CONTEXT_MISMATCH
    if tx.request_id != intent.request_id:
        return False, Phase5DenialReason.INTENT_TX_MISMATCH

    non_change_outs = [o for o in tx.outputs if not o.is_change]
    change_outs = [o for o in tx.outputs if o.is_change]
    if len(non_change_outs) != 1:
        return False, Phase5DenialReason.INTENT_TX_MISMATCH

    spend_sats = non_change_outs[0].amount_sats
    if (
        type(spend_sats) is not int
        or non_change_outs[0].address != intent.expected_recipient_address
        or spend_sats != intent.expected_spend_sats
        or any(ch.address not in intent.owned_change_addresses for ch in change_outs)
        or type(tx.fee_sats) is not int
        or tx.fee_sats > intent.max_fee_sats
    ):
        return False, Phase5DenialReason.INTENT_TX_MISMATCH
    if intent.expected_inputs_digest is not None:
        actual_in = compute_inputs_commitment_hex(tx.inputs)
        if not hmac.compare_digest(actual_in, intent.expected_inputs_digest.strip().lower()):
            return False, Phase5DenialReason.INTENT_TX_MISMATCH
    if intent.expected_outputs_digest is not None:
        actual_out = compute_outputs_commitment_hex(tx.outputs)
        if not hmac.compare_digest(
            actual_out, intent.expected_outputs_digest.strip().lower()
        ):
            return False, Phase5DenialReason.INTENT_TX_MISMATCH
    return True, Phase5DenialReason.NONE


def _secret_digest(secret: bytes) -> str:
    return hashlib.sha256(secret).hexdigest()


class IntentAuthority:
    """Isolated intent authentication authority disjoint from signing and containment keys."""

    def __init__(
        self,
        *,
        authority_secret: bytes,
        issuer_id: str = "ailee-isolated-intent-authority-1",
    ) -> None:
        if type(authority_secret) is not bytes or len(authority_secret) < (
            MIN_INTENT_SECRET_BYTES
        ):
            raise ValueError(
                f"authority_secret must be bytes of length >= {MIN_INTENT_SECRET_BYTES}"
            )
        if not is_non_empty_str(issuer_id):
            raise ValueError("issuer_id must be a non-empty string")
        self._secret = authority_secret
        self.issuer_id = issuer_id.strip()

    def secret_fingerprint(self) -> str:
        return _secret_digest(self._secret)

    def _compute_mac(
        self,
        *,
        intent_id: str,
        issuer_id: str,
        wallet_id: str,
        network: NetworkMode,
        action_kind: WalletActionKind,
        issued_at_ms: int,
        expires_at_ms: int,
        intent: IntentRecord,
    ) -> str:
        payload = {
            "intent_id": intent_id,
            "issuer_id": issuer_id,
            "wallet_id": wallet_id,
            "network": network.value,
            "action_kind": action_kind.value,
            "issued_at_ms": issued_at_ms,
            "expires_at_ms": expires_at_ms,
            "request_id": intent.request_id,
            "expected_recipient_address": intent.expected_recipient_address,
            "expected_spend_sats": intent.expected_spend_sats,
            "max_fee_sats": intent.max_fee_sats,
            "owned_change_addresses": list(intent.owned_change_addresses),
            "required_quorum_approvals": intent.required_quorum_approvals,
            "obtained_quorum_approvals": intent.obtained_quorum_approvals,
            "environment_attested_clean": intent.environment_attested_clean,
            "current_time_ms": intent.current_time_ms,
        }
        encoded = canonical_intent_bytes(
            "ailee-phase5-authenticated-intent/v1", payload
        )
        return hmac.new(self._secret, encoded, hashlib.sha256).hexdigest()

    def issue_intent(
        self,
        *,
        intent_id: str,
        wallet_id: str,
        intent: IntentRecord,
        network: NetworkMode = NetworkMode.REGTEST,
        action_kind: WalletActionKind = WalletActionKind.SPEND,
        issued_at_ms: Optional[int] = None,
        expires_at_ms: Optional[int] = None,
    ) -> AuthenticatedIntent:
        """Issue a MAC-authenticated intent token bound to wallet, action, and expiry."""
        if not is_non_empty_str(intent_id):
            raise ValueError("intent_id must be a non-empty string")
        if not is_non_empty_str(wallet_id):
            raise ValueError("wallet_id must be a non-empty string")
        if not isinstance(network, NetworkMode):
            raise ValueError("network must be a NetworkMode")
        if not isinstance(action_kind, WalletActionKind):
            raise ValueError("action_kind must be a WalletActionKind")
        if not validate_intent_record(intent):
            raise ValueError("intent failed strict IntentRecord structural validation")

        eff_issued = intent.current_time_ms if issued_at_ms is None else issued_at_ms
        eff_expires = eff_issued + 60_000 if expires_at_ms is None else expires_at_ms
        if (
            not is_non_bool_int(eff_issued)
            or eff_issued < 0
            or not is_non_bool_int(eff_expires)
            or eff_expires < eff_issued
        ):
            raise ValueError("issued_at_ms and expires_at_ms must satisfy 0 <= i <= e")

        mac = self._compute_mac(
            intent_id=intent_id,
            issuer_id=self.issuer_id,
            wallet_id=wallet_id,
            network=network,
            action_kind=action_kind,
            issued_at_ms=eff_issued,
            expires_at_ms=eff_expires,
            intent=intent,
        )
        return AuthenticatedIntent(
            intent_id=intent_id,
            issuer_id=self.issuer_id,
            wallet_id=wallet_id,
            network=network,
            action_kind=action_kind,
            issued_at_ms=eff_issued,
            expires_at_ms=eff_expires,
            intent=intent,
            mac_hex=mac,
        )

    def verify(self, auth_intent: object) -> bool:
        """Constant-time verification of structural validity and IntentAuthority MAC."""
        if (
            not isinstance(auth_intent, AuthenticatedIntent)
            or type(auth_intent) is not AuthenticatedIntent
        ):
            return False
        if not is_non_empty_str(auth_intent.intent_id):
            return False
        if auth_intent.issuer_id != self.issuer_id:
            return False
        if not is_non_empty_str(auth_intent.wallet_id):
            return False
        if not isinstance(auth_intent.network, NetworkMode) or not isinstance(
            auth_intent.action_kind, WalletActionKind
        ):
            return False
        if (
            not is_non_bool_int(auth_intent.issued_at_ms)
            or auth_intent.issued_at_ms < 0
            or not is_non_bool_int(auth_intent.expires_at_ms)
            or auth_intent.expires_at_ms < auth_intent.issued_at_ms
        ):
            return False
        if not validate_intent_record(auth_intent.intent):
            return False
        if type(auth_intent.mac_hex) is not str or len(auth_intent.mac_hex) != 64:
            return False
        expected = self._compute_mac(
            intent_id=auth_intent.intent_id,
            issuer_id=auth_intent.issuer_id,
            wallet_id=auth_intent.wallet_id,
            network=auth_intent.network,
            action_kind=auth_intent.action_kind,
            issued_at_ms=auth_intent.issued_at_ms,
            expires_at_ms=auth_intent.expires_at_ms,
            intent=auth_intent.intent,
        )
        return hmac.compare_digest(expected, auth_intent.mac_hex.lower())

    def verify_submission(
        self,
        auth_intent: object,
        tx: object,
        wallet_id: str,
    ) -> IntentVerificationOutcome:
        """Verify symmetric AuthenticatedIntent authentication, quorum, and tx binding."""
        if auth_intent is None:
            return IntentVerificationOutcome(
                verified=False,
                reason=Phase5DenialReason.MISSING_AUTHENTICATED_INTENT,
                trigger_containment=False,
                authenticated=False,
                intent_id=None,
                issued_at_ms=None,
                expires_at_ms=None,
                intent=None,
            )
        if not self.verify(auth_intent):
            return IntentVerificationOutcome(
                verified=False,
                reason=Phase5DenialReason.INVALID_INTENT_AUTH,
                trigger_containment=True,
                authenticated=False,
                intent_id=None,
                issued_at_ms=None,
                expires_at_ms=None,
                intent=None,
            )

        assert isinstance(auth_intent, AuthenticatedIntent)
        intent = auth_intent.intent
        bind_ok, bind_reason = check_intent_tx_binding(
            tx=tx,
            intent=intent,
            expected_wallet_id=wallet_id,
            token_wallet_id=auth_intent.wallet_id,
            token_network=auth_intent.network,
            token_action_kind=auth_intent.action_kind,
        )
        if not bind_ok:
            return IntentVerificationOutcome(
                verified=False,
                reason=bind_reason,
                trigger_containment=False,
                authenticated=True,
                intent_id=auth_intent.intent_id,
                issued_at_ms=auth_intent.issued_at_ms,
                expires_at_ms=auth_intent.expires_at_ms,
                intent=intent,
            )
        if (
            intent.required_quorum_approvals < 1
            or intent.obtained_quorum_approvals < intent.required_quorum_approvals
        ):
            return IntentVerificationOutcome(
                verified=False,
                reason=Phase5DenialReason.INTENT_QUORUM_INSUFFICIENT,
                trigger_containment=False,
                authenticated=True,
                intent_id=auth_intent.intent_id,
                issued_at_ms=auth_intent.issued_at_ms,
                expires_at_ms=auth_intent.expires_at_ms,
                intent=intent,
            )
        return IntentVerificationOutcome(
            verified=True,
            reason=Phase5DenialReason.NONE,
            trigger_containment=False,
            authenticated=True,
            intent_id=auth_intent.intent_id,
            issued_at_ms=auth_intent.issued_at_ms,
            expires_at_ms=auth_intent.expires_at_ms,
            intent=intent,
        )


@dataclass(frozen=True)
class ExecutionGovernanceDecision:
    """Structured Phase 5A governance decision with explicit invariant vector."""

    execution_authorized: bool
    reason: Phase5DenialReason
    invariants: InvariantVector
    advisory_telemetry: AdvisoryTelemetry
    state_vector: Optional[WalletStateVector]
    tx_commitment_hex: Optional[str]
    simulator_decision: Optional[WalletGovernanceDecision]
    audit_digest: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "audit_digest",
            canonical_fingerprint(
                "phase5a-execution-governance-decision/v1",
                {
                    "policy_id": PHASE5_GOVERNOR_POLICY_ID,
                    "authorized": self.execution_authorized,
                    "reason": self.reason.value,
                    "C": self.invariants.c_crypto_valid,
                    "I": self.invariants.i_intent_authenticated,
                    "P": self.invariants.p_permissions_valid,
                    "F": self.invariants.f_freshness_continuity_valid,
                    "K": self.invariants.k_containment_active,
                    "E": self.invariants.execution_permitted,
                    "tx_commitment_hex": self.tx_commitment_hex,
                    "advisory_geo": self.advisory_telemetry.geometric_admissible,
                },
            ),
        )


@dataclass(frozen=True)
class ExternalConsensusBroadcastResult:
    """Result of simulating direct external broadcast bypassing the governed wallet."""

    consensus_crypto_valid: bool
    denial_reason: WalletDenialReason
    wallet_governance_bypassed: bool
    broadcast_accepted_in_simulation: bool
    tx_commitment_hex: Optional[str]
    boundary_note: str


def simulate_external_consensus_broadcast(
    tx: WalletCandidateTx,
    classical_verifier: ClassicalVerifier,
    *,
    pq_verifier: Optional[PQVerifierProtocol] = None,
    policy: Optional[WalletPolicyConfig] = None,
) -> ExternalConsensusBroadcastResult:
    """Simulate external single-sig/consensus broadcast outside the governed wallet path.

    Explicitly evaluates ONLY Layer-1 transaction syntax, regtest/testnet address
    safety, value conservation, and script signature verification. Intent (I),
    operational permissions (P), wallet freshness (F), and local containment (K)
    cannot run if an adversary uses compromised keys outside the wallet boundary.
    """
    base_policy = policy or WalletPolicyConfig(allow_geometric_veto=False)
    c_ok, c_reason, msg = validate_cryptographic_layer(
        tx, base_policy, classical_verifier, pq_verifier
    )
    return ExternalConsensusBroadcastResult(
        consensus_crypto_valid=c_ok,
        denial_reason=c_reason,
        wallet_governance_bypassed=True,
        broadcast_accepted_in_simulation=c_ok,
        tx_commitment_hex=msg.hex() if msg is not None else None,
        boundary_note=(
            "Simulated external broadcast bypasses I, P, F, and K: if compromised "
            "signing credentials can sign outside the wallet boundary, local wallet "
            "governance cannot stop a consensus-valid transaction on-chain."
        ),
    )


@dataclass(frozen=True)
class Phase5GovernanceStatus:
    """Concurrency-safe snapshot of Phase 5C durable governor & containment state."""

    wallet_id: str
    initialized: bool
    state_seq: int
    policy_epoch: int
    containment_active: bool
    containment_reason: Optional[str]
    containment_epoch: int
    integrity_compromised: bool
    last_release_nonce: int
    last_recovery_nonce: int
    last_tx_nonce: int
    rolling_spent_sats: int
    intent_min_quorum: Optional[int]
    recovery_min_quorum: Optional[int]
    active_intent_approver_ids: Tuple[str, ...]
    active_recovery_approver_ids: Tuple[str, ...]
    revoked_approver_ids: Tuple[str, ...]
    revoked_pubkeys: Tuple[str, ...]
    state_digest: Optional[str]
    witness_verified: Optional[bool]


class IndependentExecutionGovernor:
    """Phase 5 governor enforcing E = C & I & P & F & (~K) over PersistentWalletSimulator."""

    def __init__(
        self,
        simulator: PersistentWalletSimulator,
        *,
        intent_authority: IntentVerifierProtocol,
        temporal_monitor: Optional[
            Union[TemporalShadowMonitor, ClippedTemporalShadowMonitor]
        ] = None,
        recovery_verifier: Optional[Any] = None,
        min_intent_quorum_floor: int = 1,
        min_recovery_quorum_floor: int = 1,
        known_bitcoin_pubkeys: Sequence[str] = (),
        enforce_phase5c_continuity: bool = False,
    ) -> None:
        if not isinstance(simulator, PersistentWalletSimulator):
            raise TypeError("simulator must be a PersistentWalletSimulator")
        if not isinstance(intent_authority, IntentVerifierProtocol):
            raise TypeError(
                "intent_authority must implement IntentVerifierProtocol "
                "(IntentAuthority or QuorumIntentVerifier)"
            )
        if simulator.policy.allow_geometric_veto:
            raise ValueError(
                "Phase 5 governor requires policy.allow_geometric_veto=False so "
                "geometric and statistical telemetry remain strictly advisory"
            )
        if not is_non_bool_int(min_intent_quorum_floor) or min_intent_quorum_floor < 1:
            raise ValueError("min_intent_quorum_floor must be int >= 1")
        if (
            not is_non_bool_int(min_recovery_quorum_floor)
            or min_recovery_quorum_floor < 1
        ):
            raise ValueError("min_recovery_quorum_floor must be int >= 1")

        from .trust_separation import (
            QuorumIntentVerifier,
            QuorumRecoveryVerifier,
        )

        if recovery_verifier is not None and not isinstance(
            recovery_verifier, QuorumRecoveryVerifier
        ):
            raise TypeError(
                "recovery_verifier must be a QuorumRecoveryVerifier when provided"
            )

        if isinstance(intent_authority, IntentAuthority):
            # Enforce disjoint trust domains across symmetric signing/intent/containment keys
            intent_fp = intent_authority.secret_fingerprint()
            containment_fp = _secret_digest(simulator.containment._secret)
            if hmac.compare_digest(intent_fp, containment_fp):
                raise ValueError(
                    "IntentAuthority secret must be strictly disjoint from containment secret"
                )
            if isinstance(simulator.classical_verifier, HmacTestFixtureVerifier):
                signer_fp = _secret_digest(simulator.classical_verifier._key)
                if hmac.compare_digest(intent_fp, signer_fp):
                    raise ValueError(
                        "IntentAuthority secret must be strictly disjoint from signing key"
                    )

        self._lock = threading.RLock()
        self.simulator = simulator
        self.intent_authority: Any = intent_authority
        self.temporal_monitor = temporal_monitor
        self._recovery_verifier: Optional[QuorumRecoveryVerifier] = recovery_verifier
        self._min_intent_quorum_floor = min_intent_quorum_floor
        self._min_recovery_quorum_floor = min_recovery_quorum_floor
        self._known_bitcoin_pubkeys: Set[str] = {
            k.strip().lower()
            for k in known_bitcoin_pubkeys
            if type(k) is str and k.strip()
        }

        gov = simulator.governance_state_copy()
        st = simulator.status()
        self._phase5c_enabled = bool(
            enforce_phase5c_continuity
            or recovery_verifier is not None
            or gov is not None
        )
        if self._phase5c_enabled:
            simulator._phase5c_required = True
            if (
                not isinstance(intent_authority, QuorumIntentVerifier)
                or recovery_verifier is None
            ):
                raise ValueError(
                    "Phase 5C requires independent intent and recovery verifiers"
                )
            if gov is None and not st.integrity_compromised:
                simulator._latch_integrity_fault("missing_trusted_governance_state")
            if not simulator._witness_required or simulator._witness is None:
                simulator._latch_integrity_fault("independent_witness_required")
        self._consumed_intent_ids: Set[str] = (
            set(gov["consumed_intent_ids"]) if gov is not None else set()
        )
        self._consumed_recovery_ids: Set[str] = (
            set(gov["consumed_recovery_ids"]) if gov is not None else set()
        )
        self._consumed_transition_ids: Set[str] = (
            set(gov["consumed_transition_ids"]) if gov is not None else set()
        )
        self._last_recovery_nonce: int = (
            int(gov["last_recovery_nonce"])
            if gov is not None
            else st.last_recovery_nonce
        )
        self._policy_epoch: int = (
            int(gov["policy_epoch"]) if gov is not None else st.policy_epoch
        )
        self._monotonic_eval_time_ms: int = (
            int(gov.get("monotonic_eval_time_ms", 0)) if gov is not None else 0
        )
        if gov is not None:
            if (
                not isinstance(intent_authority, QuorumIntentVerifier)
                or recovery_verifier is None
                or intent_authority.export_descriptors() != gov["intent_approvers"]
                or intent_authority.min_quorum != gov["intent_min_quorum"]
                or recovery_verifier is None
                or recovery_verifier.export_descriptors() != gov["recovery_approvers"]
                or recovery_verifier.min_quorum != gov["recovery_min_quorum"]
                or set(intent_authority.revoked_approver_ids)
                != set(gov["revoked_approver_ids"])
                or set(recovery_verifier.revoked_approver_ids)
                != set(gov["revoked_approver_ids"])
                or set(intent_authority.revoked_pubkeys) != set(gov["revoked_pubkeys"])
                or set(recovery_verifier.revoked_pubkeys) != set(gov["revoked_pubkeys"])
            ):
                raise ValueError(
                    "Verifier registries must match durable Phase 5C governance state"
                )
            self._known_bitcoin_pubkeys.update(gov["known_bitcoin_pubkeys"])
            self._min_intent_quorum_floor = max(
                self._min_intent_quorum_floor, int(gov["min_intent_quorum_floor"])
            )
            self._min_recovery_quorum_floor = max(
                self._min_recovery_quorum_floor, int(gov["min_recovery_quorum_floor"])
            )
            if (
                intent_authority.min_quorum < self._min_intent_quorum_floor
                or recovery_verifier.min_quorum < self._min_recovery_quorum_floor
                or simulator.policy != policy_from_snapshot(gov["policy_snapshot"])
            ):
                raise ValueError(
                    "Verifier floors and policy must match durable governance state"
                )

        # Enforce cross-domain separation across Bitcoin keys, intent keys, & recovery keys
        intent_pks: Set[str] = set()
        if isinstance(intent_authority, QuorumIntentVerifier):
            intent_pks = set(intent_authority.registered_pubkeys)
            if intent_pks & self._known_bitcoin_pubkeys:
                raise ValueError(
                    "Intent approver keys must remain strictly disjoint from known Bitcoin keys"
                )
        rec_pks: Set[str] = set()
        enrolled_pks = {
            k.strip().lower()
            for k in (
                *simulator.policy.enrolled_pq_pubkeys,
                *simulator.policy.enrolled_classical_pubkeys,
            )
            if type(k) is str and k.strip()
        }
        if enrolled_pks & intent_pks or enrolled_pks & rec_pks:
            raise ValueError(
                "Enrolled wallet keys must remain strictly disjoint from approvers"
            )
        if recovery_verifier is not None:
            rec_pks = set(recovery_verifier.registered_pubkeys)
            if rec_pks & self._known_bitcoin_pubkeys:
                raise ValueError(
                    "Recovery approver keys must remain strictly disjoint from known Bitcoin keys"
                )
            if rec_pks & intent_pks:
                raise ValueError(
                    "Recovery approver trust domain must remain strictly disjoint from intent approvers"
                )
            if isinstance(intent_authority, QuorumIntentVerifier) and (
                set(recovery_verifier.registered_approver_ids)
                & set(intent_authority.registered_approver_ids)
            ):
                raise ValueError("Recovery and intent approver IDs must be disjoint")
            self._recovery_verifier = recovery_verifier.with_updated_state(
                disallowed_pubkeys=tuple(
                    sorted(self._known_bitcoin_pubkeys | enrolled_pks | intent_pks)
                ),
                require_pq_only=(
                    recovery_verifier.require_pq_only
                    or simulator.policy.require_pq_approvers
                ),
            )
        if isinstance(intent_authority, QuorumIntentVerifier) and self._phase5c_enabled:
            self.intent_authority = intent_authority.with_updated_state(
                expected_policy_epoch=self._policy_epoch,
                require_policy_epoch=True,
                disallowed_pubkeys=tuple(
                    sorted(self._known_bitcoin_pubkeys | enrolled_pks | rec_pks)
                ),
                require_pq_only=(
                    intent_authority.require_pq_only
                    or simulator.policy.require_pq_approvers
                ),
            )

    def _build_governance_state_dict(
        self,
        *,
        policy_epoch: int,
        policy: WalletPolicyConfig,
        intent_verifier: Any,
        recovery_verifier: Any,
        consumed_intent_ids: Set[str],
        consumed_recovery_ids: Set[str],
        consumed_transition_ids: Set[str],
        last_recovery_nonce: int,
        prev_payload_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        rev_ids = sorted(
            set(intent_verifier.revoked_approver_ids)
            | set(recovery_verifier.revoked_approver_ids)
        )
        rev_pks = sorted(
            set(intent_verifier.revoked_pubkeys)
            | set(recovery_verifier.revoked_pubkeys)
        )
        return {
            "policy_epoch": policy_epoch,
            "prev_payload_sha256": (
                prev_payload_sha256
                or self.simulator.status().state_digest
                or GENESIS_PREV_DIGEST
            ),
            "last_recovery_nonce": last_recovery_nonce,
            "consumed_intent_ids": sorted(consumed_intent_ids),
            "consumed_recovery_ids": sorted(consumed_recovery_ids),
            "consumed_transition_ids": sorted(consumed_transition_ids),
            "intent_min_quorum": intent_verifier.min_quorum,
            "min_intent_quorum_floor": self._min_intent_quorum_floor,
            "intent_approvers": intent_verifier.export_descriptors(),
            "recovery_min_quorum": recovery_verifier.min_quorum,
            "min_recovery_quorum_floor": self._min_recovery_quorum_floor,
            "recovery_approvers": recovery_verifier.export_descriptors(),
            "revoked_approver_ids": rev_ids,
            "revoked_pubkeys": rev_pks,
            "known_bitcoin_pubkeys": sorted(self._known_bitcoin_pubkeys),
            "policy_snapshot": policy_to_snapshot(policy),
            "monotonic_eval_time_ms": self._monotonic_eval_time_ms,
        }

    def status(self) -> Phase5GovernanceStatus:
        """Return a lock-consistent snapshot of Phase 5C durable governance state."""
        from .trust_separation import QuorumIntentVerifier

        with self._lock, self.simulator._lock_context():
            st = self.simulator.status()
            gov = self.simulator.governance_state_copy()
            intent_ids: Tuple[str, ...] = ()
            intent_q: Optional[int] = None
            rev_ids: Set[str] = set()
            rev_pks: Set[str] = set()
            if isinstance(self.intent_authority, QuorumIntentVerifier):
                intent_ids = self.intent_authority.registered_approver_ids
                intent_q = self.intent_authority.min_quorum
                rev_ids.update(self.intent_authority.revoked_approver_ids)
                rev_pks.update(self.intent_authority.revoked_pubkeys)
            rec_ids: Tuple[str, ...] = ()
            rec_q: Optional[int] = None
            if self._recovery_verifier is not None:
                rec_ids = self._recovery_verifier.registered_approver_ids
                rec_q = self._recovery_verifier.min_quorum
                rev_ids.update(self._recovery_verifier.revoked_approver_ids)
                rev_pks.update(self._recovery_verifier.revoked_pubkeys)
            if gov is not None:
                rev_ids.update(gov["revoked_approver_ids"])
                rev_pks.update(gov["revoked_pubkeys"])
            return Phase5GovernanceStatus(
                wallet_id=st.wallet_id,
                initialized=st.initialized,
                state_seq=st.state_seq,
                policy_epoch=(
                    int(gov["policy_epoch"]) if gov is not None else self._policy_epoch
                ),
                containment_active=st.containment_active,
                containment_reason=st.containment_reason,
                containment_epoch=st.containment_epoch,
                integrity_compromised=st.integrity_compromised,
                last_release_nonce=st.last_release_nonce,
                last_recovery_nonce=(
                    int(gov["last_recovery_nonce"])
                    if gov is not None
                    else self._last_recovery_nonce
                ),
                last_tx_nonce=st.last_nonce,
                rolling_spent_sats=st.rolling_spent_sats,
                intent_min_quorum=intent_q,
                recovery_min_quorum=rec_q,
                active_intent_approver_ids=intent_ids,
                active_recovery_approver_ids=rec_ids,
                revoked_approver_ids=tuple(sorted(rev_ids)),
                revoked_pubkeys=tuple(sorted(rev_pks)),
                state_digest=st.state_digest,
                witness_verified=st.witness_verified,
            )

    def _evaluate_permission_predicate(
        self,
        tx: object,
        intent_outcome: IntentVerificationOutcome,
        *,
        signing_message_override: Optional[bytes] = None,
    ) -> Tuple[bool, Phase5DenialReason, bool]:
        """Evaluate operational policy, downgrade locks, reuse, exposure, & environment."""
        if intent_outcome.authenticated and intent_outcome.intent is not None:
            if not intent_outcome.intent.environment_attested_clean:
                return False, Phase5DenialReason.ENVIRONMENT_COMPROMISED, True

        if (
            not isinstance(tx, WalletCandidateTx)
            or type(tx) is not WalletCandidateTx
            or type(tx.inputs) is not tuple
            or type(tx.outputs) is not tuple
            or not tx.inputs
            or not tx.outputs
            or any(type(i) is not TxInputSpec for i in tx.inputs)
            or any(type(o) is not TxOutputSpec for o in tx.outputs)
        ):
            return False, Phase5DenialReason.MALFORMED_CANDIDATE, False

        policy = self.simulator.policy
        ledger = self.simulator.ledger
        if self._phase5c_enabled and self._recovery_verifier is not None:
            from .trust_separation import _collect_tx_bitcoin_pubkeys

            if _collect_tx_bitcoin_pubkeys(tx) & set(
                self._recovery_verifier.registered_pubkeys
            ):
                return False, Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT, True

        if (
            type(tx.policy_version_claimed) is not int
            or tx.policy_version_claimed < policy.min_policy_version
        ):
            return False, Phase5DenialReason.DOWNGRADE_ATTEMPT, True

        revoked_pks: FrozenSet[str] = frozenset()
        if self._recovery_verifier is not None:
            revoked_pks = revoked_pks | self._recovery_verifier.revoked_pubkeys
        from .trust_separation import QuorumIntentVerifier

        if isinstance(self.intent_authority, QuorumIntentVerifier):
            revoked_pks = revoked_pks | self.intent_authority.revoked_pubkeys

        if policy.require_bound_inputs and (
            not intent_outcome.authenticated
            or intent_outcome.intent is None
            or intent_outcome.intent.expected_inputs_digest is None
        ):
            return False, Phase5DenialReason.INPUT_COMMITMENT_REQUIRED, False

        if self.simulator.migration.prohibited_classical_locked:
            if not (tx.pq_algorithm and tx.pq_pubkey_hex and tx.pq_signature_hex):
                return False, Phase5DenialReason.PROHIBITED_CLASSICAL_LOCKED, True
            key_ok, _ = check_enrolled_signing_keys(tx, policy, revoked_pks)
            if not key_ok:
                return False, Phase5DenialReason.UNENROLLED_SIGNING_KEY, True
            eff_pq_msg = (
                signing_message_override
                if signing_message_override is not None
                else tx.canonical_message_bytes()
            )
            if self.simulator.pq_verifier is not None and not (
                self.simulator.pq_verifier.verify(
                    tx.pq_algorithm,
                    eff_pq_msg,
                    tx.pq_pubkey_hex,
                    tx.pq_signature_hex,
                )
            ):
                return False, Phase5DenialReason.INVALID_PQ_SIGNATURE, True

        if (
            type(tx.fee_sats) is not int
            or tx.fee_sats <= 0
            or type(tx.tx_vbytes) is not int
            or tx.tx_vbytes <= 0
        ):
            return False, Phase5DenialReason.INVALID_AMOUNT_OR_FEE, False

        non_change_outs = [o for o in tx.outputs if not o.is_change]
        change_outs = [o for o in tx.outputs if o.is_change]
        spend_sats = sum(
            o.amount_sats for o in non_change_outs if type(o.amount_sats) is int
        )
        fee_rate = tx.fee_sats / tx.tx_vbytes

        if (
            spend_sats > policy.max_spend_sats
            or ledger.rolling_spent_sats + spend_sats > policy.daily_velocity_limit_sats
            or tx.fee_sats > policy.max_fee_sats
            or fee_rate > policy.max_fee_rate_sat_vb
        ):
            return False, Phase5DenialReason.PERMISSION_LIMIT_EXCEEDED, False

        if policy.forbid_address_reuse:
            for inp in tx.inputs:
                if (
                    inp.already_exposed_on_chain
                    or inp.pubkey_hex.lower() in ledger.exposed_pubkeys
                    or inp.address in ledger.used_addresses
                ):
                    return False, Phase5DenialReason.UNSAFE_ADDRESS_REUSE, False
            for ch in change_outs:
                if ch.address in ledger.used_addresses:
                    return False, Phase5DenialReason.UNSAFE_ADDRESS_REUSE, False

        if policy.forbid_quantum_exposed_scripts:
            for inp in tx.inputs:
                if inp.script_type in QUANTUM_EXPOSED_SCRIPTS:
                    return (
                        False,
                        Phase5DenialReason.QUANTUM_EXPOSED_SCRIPT_FORBIDDEN,
                        False,
                    )

        return True, Phase5DenialReason.NONE, False

    def _evaluate_freshness_predicate(
        self,
        tx: object,
        intent_outcome: IntentVerificationOutcome,
        eval_time_ms: Optional[int],
    ) -> Tuple[bool, Phase5DenialReason]:
        """Evaluate intent single-use/expiry and tx replay/nonce/freshness."""
        if intent_outcome.authenticated and intent_outcome.intent_id is not None:
            if intent_outcome.intent_id in self._consumed_intent_ids:
                return False, Phase5DenialReason.INTENT_REPLAYED
            if (
                eval_time_ms is None
                or intent_outcome.issued_at_ms is None
                or intent_outcome.expires_at_ms is None
                or eval_time_ms < intent_outcome.issued_at_ms
                or eval_time_ms > intent_outcome.expires_at_ms
            ):
                return False, Phase5DenialReason.INTENT_EXPIRED

        if not isinstance(tx, WalletCandidateTx) or type(tx) is not WalletCandidateTx:
            return False, Phase5DenialReason.MALFORMED_CANDIDATE

        ledger = self.simulator.ledger
        if (
            tx.request_id in ledger.seen_request_ids
            or type(tx.nonce) is not int
            or tx.nonce <= ledger.last_nonce
        ):
            return False, Phase5DenialReason.TX_REPLAY_OR_STALE

        if eval_time_ms is not None:
            if type(tx.created_at_ms) is not int:
                return False, Phase5DenialReason.TX_REPLAY_OR_STALE
            if (
                self.simulator.policy.require_explicit_eval_time
                and eval_time_ms < self._monotonic_eval_time_ms
            ):
                return False, Phase5DenialReason.TX_REPLAY_OR_STALE
            age_ms = eval_time_ms - tx.created_at_ms
            if age_ms < 0 or age_ms > self.simulator.policy.max_age_ms:
                return False, Phase5DenialReason.TX_REPLAY_OR_STALE

        return True, Phase5DenialReason.NONE

    def _collect_advisory_telemetry(
        self,
        tx: WalletCandidateTx,
        effective_intent: Optional[IntentRecord],
    ) -> Tuple[AdvisoryTelemetry, Optional[WalletStateVector]]:
        """Collect sandboxed non-authorizing Layer 3 & temporal shadow telemetry."""
        if effective_intent is None:
            return AdvisoryTelemetry(None, None, None), None

        fault_isolated = False
        state_vec: Optional[WalletStateVector] = None
        geo_ok: Optional[bool] = None
        gauge5: Optional[float] = None
        margin8: Optional[int] = None
        try:
            _, _, state_vec = validate_operational_layer(
                tx, effective_intent, self.simulator.policy, self.simulator.ledger
            )
            raw_geo, raw_gauge, raw_margin = self.simulator.geometric_observer.evaluate(
                state_vec
            )
            if type(raw_geo) is not bool:
                raise TypeError("advisory geometric_admissible must be bool")
            geo_ok = raw_geo
            gauge5 = float(raw_gauge)
            margin8 = int(raw_margin)
        except Exception:
            fault_isolated = True
            geo_ok, gauge5, margin8 = None, None, None

        coupled: Optional[float] = None
        uncoupled: Optional[float] = None
        tcov: Optional[float] = None
        clipped: Optional[float] = None
        if self.temporal_monitor is not None and state_vec is not None:
            try:
                obs = self.temporal_monitor.observe(state_vec.core_5d)
                if isinstance(obs, ClippedTemporalShadowObservation):
                    clipped = float(obs.coupled_clipped_score)
                    coupled = float(obs.coupled_score)
                    uncoupled = float(obs.uncoupled_score)
                    tcov = float(obs.temporal_cov_score)
                elif isinstance(obs, TemporalShadowObservation):
                    coupled = float(obs.coupled_score)
                    uncoupled = float(obs.uncoupled_score)
                    tcov = float(obs.temporal_cov_score)
            except Exception:
                fault_isolated = True
                coupled = uncoupled = tcov = clipped = None

        return (
            AdvisoryTelemetry(
                geometric_admissible=geo_ok,
                zonotope_gauge=gauge5,
                sqrt2_margin_ticks=margin8,
                temporal_coupled_score=coupled,
                temporal_uncoupled_score=uncoupled,
                temporal_cov_score=tcov,
                temporal_clipped_score=clipped,
                telemetry_fault_isolated=fault_isolated,
            ),
            state_vec,
        )

    def _short_circuit_contained(
        self, reason: Phase5DenialReason
    ) -> ExecutionGovernanceDecision:
        inv = evaluate_execution_invariant(
            c_crypto_valid=False,
            i_intent_authenticated=False,
            p_permissions_valid=False,
            f_freshness_continuity_valid=False,
            k_containment_active=True,
        )
        return ExecutionGovernanceDecision(
            execution_authorized=False,
            reason=reason,
            invariants=inv,
            advisory_telemetry=AdvisoryTelemetry(None, None, None),
            state_vector=None,
            tx_commitment_hex=None,
            simulator_decision=None,
        )

    def evaluate(
        self,
        tx: WalletCandidateTx,
        auth_intent: Optional[object] = None,
        *,
        current_time_ms: Optional[int] = None,
    ) -> ExecutionGovernanceDecision:
        """Evaluate E = C & I & P & F & (~K) atomically under governor + store locks."""
        if current_time_ms is not None and (
            type(current_time_ms) is not int or current_time_ms < 0
        ):
            raise ValueError(
                "current_time_ms must be a non-negative integer when given"
            )

        with self._lock, self.simulator._lock_context():
            # Stage 1: Independent containment & persisted store/witness continuity (K=1 => E=0)
            if (
                self.simulator.containment.active
                or self.simulator.migration.state is MigrationState.CONTAINMENT
            ):
                return self._short_circuit_contained(
                    Phase5DenialReason.CONTAINMENT_ACTIVE
                )

            if not self.simulator.verify_continuity():
                return self._short_circuit_contained(
                    Phase5DenialReason.STATE_CONTINUITY_FAILED
                )

            # Stage 2: Independent evaluation of C, I, P, F predicates
            from .trust_separation import QuorumIntentVerifier

            revoked_pks: FrozenSet[str] = frozenset()
            if self._recovery_verifier is not None:
                revoked_pks = revoked_pks | self._recovery_verifier.revoked_pubkeys
            if isinstance(self.intent_authority, QuorumIntentVerifier):
                revoked_pks = revoked_pks | self.intent_authority.revoked_pubkeys

            i_outcome = self.intent_authority.verify_submission(
                auth_intent, tx, self.simulator.store.wallet_id
            )
            i_ok = i_outcome.verified
            i_reason = i_outcome.reason
            i_latch = i_outcome.trigger_containment

            signing_msg: Optional[bytes] = None
            binding_error_reason: Optional[Phase5DenialReason] = None
            if self.simulator.policy.require_hybrid_binding:
                if i_outcome.authenticated and type(tx) is WalletCandidateTx:
                    try:
                        signing_msg = compute_governed_signing_message(
                            tx,
                            auth_intent,
                            policy_epoch=self._policy_epoch,
                            require_hybrid_binding=True,
                        )
                    except Exception:
                        binding_error_reason = Phase5DenialReason.INVALID_PQ_SIGNATURE
                elif not i_outcome.authenticated:
                    binding_error_reason = i_reason

            if binding_error_reason is not None and not i_outcome.authenticated:
                # Even without valid intent, validate basic tx/key enrollment fail-closed
                if type(tx) is WalletCandidateTx:
                    key_ok, _ = check_enrolled_signing_keys(
                        tx, self.simulator.policy, revoked_pks
                    )
                    if not key_ok:
                        c_ok = False
                        c_reason = Phase5DenialReason.UNENROLLED_SIGNING_KEY
                    else:
                        c_ok = False
                        c_reason = i_reason
                else:
                    c_ok = False
                    c_reason = Phase5DenialReason.MALFORMED_CANDIDATE
                tx_msg_hex = None
            elif binding_error_reason is not None:
                c_ok = False
                c_reason = binding_error_reason
                tx_msg_hex = None
            else:
                c_ok, c_wallet_reason, msg = validate_cryptographic_layer(
                    tx,
                    self.simulator.policy,
                    self.simulator.classical_verifier,
                    self.simulator.pq_verifier,
                    signing_message_override=signing_msg,
                    revoked_pubkeys=revoked_pks,
                )
                c_reason = _CRYPTO_REASON_MAP.get(
                    c_wallet_reason, Phase5DenialReason.MALFORMED_CANDIDATE
                )
                tx_msg_hex = msg.hex() if msg is not None else None

            p_ok, p_reason, p_latch = self._evaluate_permission_predicate(
                tx, i_outcome, signing_message_override=signing_msg
            )

            eval_time_ms: Optional[int] = current_time_ms
            eff_intent: Optional[IntentRecord] = None
            explicit_time_missing = (
                self.simulator.policy.require_explicit_eval_time
                and eval_time_ms is None
            )
            if i_outcome.authenticated and i_outcome.intent is not None:
                if eval_time_ms is None and not self.simulator.policy.require_explicit_eval_time:
                    eval_time_ms = i_outcome.intent.current_time_ms
                eff_quorum = (
                    i_outcome.verified_quorum_count
                    if i_outcome.verified_quorum_count is not None
                    else i_outcome.intent.obtained_quorum_approvals
                )
                eff_intent = replace(
                    i_outcome.intent,
                    current_time_ms=(
                        i_outcome.intent.current_time_ms
                        if eval_time_ms is None
                        else eval_time_ms
                    ),
                    obtained_quorum_approvals=eff_quorum,
                )
            elif (
                eval_time_ms is None
                and not self.simulator.policy.require_explicit_eval_time
                and type(tx) is WalletCandidateTx
            ):
                if type(tx.created_at_ms) is int:
                    eval_time_ms = tx.created_at_ms

            if explicit_time_missing:
                f_ok, f_reason = False, Phase5DenialReason.EXPLICIT_EVAL_TIME_REQUIRED
            else:
                f_ok, f_reason = self._evaluate_freshness_predicate(
                    tx, i_outcome, eval_time_ms
                )

            # Stage 3: Sandboxed advisory-only telemetry (never alters C, I, P, F, K, or E)
            telemetry = AdvisoryTelemetry(None, None, None)
            state_vec: Optional[WalletStateVector] = None
            if c_ok and type(tx) is WalletCandidateTx:
                telemetry, state_vec = self._collect_advisory_telemetry(tx, eff_intent)

            # Stage 4: Pre-execution invariant evaluation
            pre_inv = evaluate_execution_invariant(
                c_crypto_valid=c_ok,
                i_intent_authenticated=i_ok,
                p_permissions_valid=p_ok,
                f_freshness_continuity_valid=f_ok,
                k_containment_active=self.simulator.containment.active,
            )

            if pre_inv.execution_permitted:
                from .trust_separation import _collect_tx_bitcoin_pubkeys

                assert eff_intent is not None
                assert i_outcome.intent_id is not None
                pre_status = self.simulator.status()
                pre_gov = self.simulator.governance_state_copy()
                staged_gov: Optional[Dict[str, Any]] = None
                next_mono_ts = (
                    max(self._monotonic_eval_time_ms, eval_time_ms)
                    if eval_time_ms is not None
                    else self._monotonic_eval_time_ms
                )
                if pre_gov is not None:
                    observed_wallet_keys = _collect_tx_bitcoin_pubkeys(tx)
                    staged_gov = {
                        **pre_gov,
                        "consumed_intent_ids": sorted(
                            self._consumed_intent_ids | {i_outcome.intent_id}
                        ),
                        "known_bitcoin_pubkeys": sorted(
                            self._known_bitcoin_pubkeys | observed_wallet_keys
                        ),
                        "monotonic_eval_time_ms": next_mono_ts,
                    }
                sim_dec = self.simulator._evaluate_governed_tx(
                    tx,
                    eff_intent,
                    staged_governance=staged_gov,
                    signing_message_override=signing_msg,
                    revoked_pubkeys=revoked_pks,
                )
                post_status = self.simulator.status()
                post_k = (
                    post_status.containment_active
                    or self.simulator.migration.state is MigrationState.CONTAINMENT
                )
                durable_commit_ok = (
                    sim_dec.execution_authorized
                    and not post_k
                    and post_status.initialized
                    and post_status.state_seq > pre_status.state_seq
                    and post_status.state_digest is not None
                )
                if durable_commit_ok:
                    self._consumed_intent_ids.add(i_outcome.intent_id)
                    if eval_time_ms is not None:
                        self._monotonic_eval_time_ms = max(
                            self._monotonic_eval_time_ms, eval_time_ms
                        )
                    if pre_gov is not None:
                        self._known_bitcoin_pubkeys.update(
                            _collect_tx_bitcoin_pubkeys(tx)
                        )
                    return ExecutionGovernanceDecision(
                        execution_authorized=True,
                        reason=Phase5DenialReason.NONE,
                        invariants=pre_inv,
                        advisory_telemetry=telemetry,
                        state_vector=sim_dec.state_vector or state_vec,
                        tx_commitment_hex=sim_dec.tx_commitment_hex or tx_msg_hex,
                        simulator_decision=sim_dec,
                    )

                post_inv = evaluate_execution_invariant(
                    c_crypto_valid=sim_dec.layer1_crypto_valid,
                    i_intent_authenticated=i_ok,
                    p_permissions_valid=sim_dec.layer2_operational_valid,
                    f_freshness_continuity_valid=False if post_k else f_ok,
                    k_containment_active=post_k,
                )
                fail_reason = (
                    Phase5DenialReason.CONTAINMENT_ACTIVE
                    if post_k
                    else Phase5DenialReason.STATE_CONTINUITY_FAILED
                )
                return ExecutionGovernanceDecision(
                    execution_authorized=False,
                    reason=fail_reason,
                    invariants=post_inv,
                    advisory_telemetry=telemetry,
                    state_vector=sim_dec.state_vector or state_vec,
                    tx_commitment_hex=tx_msg_hex,
                    simulator_decision=sim_dec,
                )

            # Determine primary denial reason and containment escalation, then persist atomically
            primary_reason: Phase5DenialReason
            if not c_ok:
                primary_reason = c_reason
            elif not i_ok:
                primary_reason = i_reason
            elif not p_ok:
                primary_reason = p_reason
            else:
                primary_reason = f_reason

            trigger_containment = (
                (
                    not c_ok
                    and c_reason
                    in (
                        Phase5DenialReason.INVALID_CLASSICAL_SIGNATURE,
                        Phase5DenialReason.INVALID_PQ_SIGNATURE,
                        Phase5DenialReason.UNENROLLED_SIGNING_KEY,
                        Phase5DenialReason.MAINNET_FORBIDDEN,
                    )
                )
                or (not i_ok and i_latch)
                or (not p_ok and p_latch)
            )
            wallet_reason = _PHASE5_TO_WALLET_DENIAL.get(
                primary_reason, WalletDenialReason.AUTHORITY_OR_VELOCITY_EXCEEDED
            )
            persisted_ok = self.simulator.record_governed_denial(
                wallet_reason,
                trigger_containment=trigger_containment,
                containment_reason=(
                    f"phase5_trigger:{primary_reason.value}"
                    if trigger_containment
                    else None
                ),
            )
            final_k = self.simulator.containment.active or (not persisted_ok)
            final_inv = evaluate_execution_invariant(
                c_crypto_valid=c_ok,
                i_intent_authenticated=i_ok,
                p_permissions_valid=p_ok,
                f_freshness_continuity_valid=f_ok and persisted_ok,
                k_containment_active=final_k,
            )
            return ExecutionGovernanceDecision(
                execution_authorized=False,
                reason=(
                    primary_reason
                    if persisted_ok
                    else Phase5DenialReason.STATE_CONTINUITY_FAILED
                ),
                invariants=final_inv,
                advisory_telemetry=telemetry,
                state_vector=state_vec,
                tx_commitment_hex=tx_msg_hex,
                simulator_decision=None,
            )

    def recover_with_quorum(
        self,
        auth: object,
        *,
        current_time_ms: int,
    ) -> RecoveryDecision:
        """Clear containment ONLY upon independent recovery quorum & state continuity."""
        from .trust_separation import (
            QuorumIntentVerifier,
            QuorumRecoveryAuthorization,
        )

        with self._lock, self.simulator._lock_context():
            if self._recovery_verifier is None or not isinstance(
                self.intent_authority, QuorumIntentVerifier
            ):
                raise RuntimeError(
                    "recover_with_quorum requires QuorumRecoveryVerifier & QuorumIntentVerifier"
                )
            st = self.simulator.status()
            if (
                not st.initialized
                or st.integrity_compromised
                or not self.simulator._verify_store_continuity(allow_contained=True)
            ):
                post = self.simulator.status()
                return RecoveryDecision(
                    recovered=False,
                    containment_active=post.containment_active,
                    reason="TRUSTED_STATE_REMEDIATION_REQUIRED",
                    containment_epoch=post.containment_epoch,
                    last_release_nonce=post.last_release_nonce,
                    integrity_compromised=post.integrity_compromised,
                )
            cur_reason = st.containment_reason
            outcome = self._recovery_verifier.verify_recovery(
                auth,
                expected_wallet_id=st.wallet_id,
                expected_reason=cur_reason,
                current_state_seq=st.state_seq,
                current_containment_epoch=st.containment_epoch,
                current_policy_epoch=self._policy_epoch,
                last_recovery_nonce=self._last_recovery_nonce,
                consumed_recovery_ids=self._consumed_recovery_ids,
                containment_active=st.containment_active,
                integrity_compromised=st.integrity_compromised,
                current_time_ms=current_time_ms,
                extra_disallowed_pubkeys=tuple(
                    self._known_bitcoin_pubkeys
                    | set(self.intent_authority.registered_pubkeys)
                ),
            )
            if not outcome.verified:
                if outcome.trigger_containment and not st.containment_active:
                    self.simulator.record_governed_denial(
                        WalletDenialReason.ENVIRONMENT_COMPROMISED,
                        trigger_containment=True,
                        containment_reason=f"forged_recovery:{outcome.reason}",
                    )
                elif outcome.bump_failed_attempts and st.containment_active:
                    self.simulator.record_quorum_failed_recovery_audit(
                        bump_attempts=True
                    )
                post = self.simulator.status()
                return RecoveryDecision(
                    recovered=False,
                    containment_active=post.containment_active,
                    reason=outcome.reason,
                    containment_epoch=post.containment_epoch,
                    last_release_nonce=post.last_release_nonce,
                    integrity_compromised=post.integrity_compromised,
                )

            assert isinstance(auth, QuorumRecoveryAuthorization)
            staged_gov = self._build_governance_state_dict(
                policy_epoch=self._policy_epoch,
                policy=self.simulator.policy,
                intent_verifier=self.intent_authority,
                recovery_verifier=self._recovery_verifier,
                consumed_intent_ids=self._consumed_intent_ids,
                consumed_recovery_ids=self._consumed_recovery_ids | {auth.recovery_id},
                consumed_transition_ids=self._consumed_transition_ids,
                last_recovery_nonce=auth.recovery_nonce,
            )
            dec = self.simulator._commit_governed_recovery(
                authority_id=",".join(outcome.verified_approver_ids),
                acknowledge_integrity_fault=auth.acknowledge_integrity_fault,
                staged_governance=staged_gov,
            )
            if dec.recovered:
                self._last_recovery_nonce = auth.recovery_nonce
                self._consumed_recovery_ids.add(auth.recovery_id)
            return dec

    def remediate_integrity_with_quorum(
        self,
        auth: object,
        *,
        current_time_ms: int,
        known_revoked_approver_ids: Sequence[str] = (),
        known_revoked_pubkeys: Sequence[str] = (),
        replacement_witness: Optional[ContinuityWitnessProtocol] = None,
        co_auth_signatures: Sequence[Any] = (),
        min_last_tx_nonce_floor: int = 0,
        min_rolling_spent_sats_floor: int = 0,
    ) -> RecoveryDecision:
        """Phase 1 T=1 remediation: restore durable state continuity under recovery quorum.

        Heals corrupted store/witness files monotonically while preserving all known
        revocations and KEEPING containment active until a separate Phase 2
        recover_with_quorum call clears K = 1 -> 0.
        """
        from .trust_separation import (
            QuorumIntentVerifier,
            QuorumRecoveryAuthorization,
            verify_remediation_coauth,
        )

        with self._lock, self.simulator._lock_context():
            if self._recovery_verifier is None or not isinstance(
                self.intent_authority, QuorumIntentVerifier
            ):
                raise RuntimeError(
                    "remediate_integrity_with_quorum requires QuorumRecoveryVerifier & QuorumIntentVerifier"
                )
            st = self.simulator.status()
            if (
                st.initialized
                and not st.integrity_compromised
                and self.simulator._verify_store_continuity(allow_contained=True)
            ):
                return RecoveryDecision(
                    recovered=False,
                    containment_active=st.containment_active,
                    reason="INTEGRITY_FAULT_NOT_PRESENT",
                    containment_epoch=st.containment_epoch,
                    last_release_nonce=st.last_release_nonce,
                    integrity_compromised=False,
                )

            outcome = self._recovery_verifier.verify_integrity_remediation(
                auth,
                expected_wallet_id=st.wallet_id,
                current_policy_epoch=self._policy_epoch,
                last_recovery_nonce=self._last_recovery_nonce,
                consumed_recovery_ids=self._consumed_recovery_ids,
                current_time_ms=current_time_ms,
                extra_disallowed_pubkeys=tuple(
                    self._known_bitcoin_pubkeys
                    | set(self.intent_authority.registered_pubkeys)
                ),
            )
            if not outcome.verified:
                post = self.simulator.status()
                return RecoveryDecision(
                    recovered=False,
                    containment_active=post.containment_active,
                    reason=outcome.reason,
                    containment_epoch=post.containment_epoch,
                    last_release_nonce=post.last_release_nonce,
                    integrity_compromised=post.integrity_compromised,
                )

            assert isinstance(auth, QuorumRecoveryAuthorization)
            if self.simulator.policy.require_cross_domain_remediation or co_auth_signatures:
                co_outcome = verify_remediation_coauth(
                    auth,
                    tuple(co_auth_signatures),
                    intent_verifier=self.intent_authority,
                    recovery_verifier=self._recovery_verifier,
                    known_bitcoin_pubkeys=self._known_bitcoin_pubkeys,
                    min_last_tx_nonce_floor=min_last_tx_nonce_floor,
                    min_rolling_spent_sats_floor=min_rolling_spent_sats_floor,
                )
                if not co_outcome.verified:
                    post = self.simulator.status()
                    return RecoveryDecision(
                        recovered=False,
                        containment_active=post.containment_active,
                        reason=co_outcome.reason,
                        containment_epoch=post.containment_epoch,
                        last_release_nonce=post.last_release_nonce,
                        integrity_compromised=post.integrity_compromised,
                    )
            merged_rev_ids = tuple(
                sorted(
                    set(self.intent_authority.revoked_approver_ids)
                    | set(self._recovery_verifier.revoked_approver_ids)
                    | {s.strip() for s in known_revoked_approver_ids if s.strip()}
                )
            )
            merged_rev_pks = tuple(
                sorted(
                    set(self.intent_authority.revoked_pubkeys)
                    | set(self._recovery_verifier.revoked_pubkeys)
                    | {s.strip().lower() for s in known_revoked_pubkeys if s.strip()}
                )
            )
            next_intent_verifier = self.intent_authority.with_updated_state(
                revoked_approver_ids=merged_rev_ids,
                revoked_pubkeys=merged_rev_pks,
                expected_policy_epoch=max(self._policy_epoch, auth.expected_policy_epoch) + 1,
                require_policy_epoch=True,
            )
            next_recovery_verifier = self._recovery_verifier.with_updated_state(
                revoked_approver_ids=merged_rev_ids,
                revoked_pubkeys=merged_rev_pks,
            )
            next_policy_epoch = max(self._policy_epoch, auth.expected_policy_epoch) + 1
            staged_gov = self._build_governance_state_dict(
                policy_epoch=next_policy_epoch,
                policy=self.simulator.policy,
                intent_verifier=next_intent_verifier,
                recovery_verifier=next_recovery_verifier,
                consumed_intent_ids=self._consumed_intent_ids,
                consumed_recovery_ids=self._consumed_recovery_ids | {auth.recovery_id},
                consumed_transition_ids=self._consumed_transition_ids,
                last_recovery_nonce=max(self._last_recovery_nonce, auth.recovery_nonce),
            )
            dec = self.simulator._remediate_governed_integrity(
                authority_id=",".join(outcome.verified_approver_ids),
                min_state_seq_floor=auth.expected_state_seq,
                min_containment_epoch_floor=auth.expected_containment_epoch,
                min_policy_epoch_floor=next_policy_epoch,
                min_recovery_nonce_floor=max(self._last_recovery_nonce, auth.recovery_nonce),
                staged_governance=staged_gov,
                replacement_witness=replacement_witness,
                min_last_tx_nonce_floor=min_last_tx_nonce_floor,
                min_rolling_spent_sats_floor=min_rolling_spent_sats_floor,
            )
            if not dec.integrity_compromised:
                self._policy_epoch = next_policy_epoch
                self._last_recovery_nonce = max(self._last_recovery_nonce, auth.recovery_nonce)
                self._consumed_recovery_ids.add(auth.recovery_id)
                self.intent_authority = next_intent_verifier
                self._recovery_verifier = next_recovery_verifier
            return dec

    def transition_policy(
        self,
        auth: object,
        *,
        current_time_ms: int,
    ) -> Any:
        """Atomically rotate/revoke credentials or advance policy epoch P_{e+1} > P_e."""
        from .trust_separation import (
            PolicyTransitionDecision,
            QuorumIntentVerifier,
            QuorumPolicyTransitionAuthorization,
            plan_authorized_policy_transition,
        )

        with self._lock, self.simulator._lock_context():
            if self._recovery_verifier is None or not isinstance(
                self.intent_authority, QuorumIntentVerifier
            ):
                raise RuntimeError(
                    "transition_policy requires QuorumRecoveryVerifier & QuorumIntentVerifier"
                )
            st = self.simulator.status()
            if not self.simulator._verify_store_continuity(allow_contained=True):
                post = self.simulator.status()
                return PolicyTransitionDecision(
                    transitioned=False,
                    reason=Phase5DenialReason.STATE_CONTINUITY_FAILED,
                    detail="TRUSTED_STATE_REMEDIATION_REQUIRED",
                    policy_epoch=post.policy_epoch,
                    state_seq=post.state_seq,
                    containment_active=post.containment_active,
                    intent_min_quorum=self.intent_authority.min_quorum,
                    recovery_min_quorum=self._recovery_verifier.min_quorum,
                )
            plan = plan_authorized_policy_transition(
                auth,
                wallet_id=st.wallet_id,
                current_state_seq=st.state_seq,
                current_policy_epoch=self._policy_epoch,
                current_policy=self.simulator.policy,
                intent_verifier=self.intent_authority,
                recovery_verifier=self._recovery_verifier,
                min_intent_quorum_floor=self._min_intent_quorum_floor,
                min_recovery_quorum_floor=self._min_recovery_quorum_floor,
                consumed_transition_ids=self._consumed_transition_ids,
                containment_active=st.containment_active,
                integrity_compromised=st.integrity_compromised,
                known_bitcoin_pubkeys=self._known_bitcoin_pubkeys,
                current_time_ms=current_time_ms,
                require_cross_domain_coauth=self.simulator.policy.require_cross_domain_policy_transition,
            )
            if not plan.approved:
                if plan.trigger_containment and not st.containment_active:
                    self.simulator.record_governed_denial(
                        WalletDenialReason.AUTHORITY_OR_VELOCITY_EXCEEDED,
                        trigger_containment=True,
                        containment_reason=f"forged_policy_transition:{plan.detail}",
                    )
                elif st.initialized and not st.containment_active:
                    self.simulator.record_governed_denial(
                        WalletDenialReason.AUTHORITY_OR_VELOCITY_EXCEEDED,
                        trigger_containment=False,
                    )
                post = self.simulator.status()
                return PolicyTransitionDecision(
                    transitioned=False,
                    reason=plan.reason,
                    detail=plan.detail,
                    policy_epoch=self._policy_epoch,
                    state_seq=post.state_seq,
                    containment_active=post.containment_active,
                    intent_min_quorum=self.intent_authority.min_quorum,
                    recovery_min_quorum=self._recovery_verifier.min_quorum,
                )

            assert isinstance(auth, QuorumPolicyTransitionAuthorization)
            next_policy_epoch = self._policy_epoch + 1
            next_intent_pks = {a.pubkey_hex for a in plan.next_intent_approvers}
            next_recovery_pks = {a.pubkey_hex for a in plan.next_recovery_approvers}
            next_enrolled_pks = {
                k.strip().lower()
                for k in (
                    *plan.new_policy.enrolled_pq_pubkeys,
                    *plan.new_policy.enrolled_classical_pubkeys,
                )
                if type(k) is str and k.strip()
            }
            next_intent_verifier = self.intent_authority.with_updated_state(
                registered_approvers=plan.next_intent_approvers,
                min_quorum=plan.next_intent_min_quorum,
                expected_policy_epoch=next_policy_epoch,
                require_policy_epoch=True,
                revoked_approver_ids=plan.next_revoked_ids,
                revoked_pubkeys=plan.next_revoked_pubkeys,
                disallowed_pubkeys=tuple(
                    sorted(
                        self._known_bitcoin_pubkeys
                        | next_enrolled_pks
                        | next_recovery_pks
                    )
                ),
                require_pq_only=plan.new_policy.require_pq_approvers,
            )
            next_recovery_verifier = self._recovery_verifier.with_updated_state(
                registered_approvers=plan.next_recovery_approvers,
                min_quorum=plan.next_recovery_min_quorum,
                revoked_approver_ids=plan.next_revoked_ids,
                revoked_pubkeys=plan.next_revoked_pubkeys,
                disallowed_pubkeys=tuple(
                    sorted(
                        self._known_bitcoin_pubkeys
                        | next_enrolled_pks
                        | next_intent_pks
                    )
                ),
                require_pq_only=plan.new_policy.require_pq_approvers,
            )
            staged_gov = self._build_governance_state_dict(
                policy_epoch=next_policy_epoch,
                policy=plan.new_policy,
                intent_verifier=next_intent_verifier,
                recovery_verifier=next_recovery_verifier,
                consumed_intent_ids=self._consumed_intent_ids,
                consumed_recovery_ids=self._consumed_recovery_ids,
                consumed_transition_ids=(
                    self._consumed_transition_ids | {auth.request.transition_id}
                ),
                last_recovery_nonce=self._last_recovery_nonce,
            )
            ok, detail = self.simulator._commit_governed_policy_transition(
                staged_policy=plan.new_policy,
                staged_governance=staged_gov,
            )
            post = self.simulator.status()
            if not ok:
                return PolicyTransitionDecision(
                    transitioned=False,
                    reason=Phase5DenialReason.STATE_CONTINUITY_FAILED,
                    detail=detail,
                    policy_epoch=self._policy_epoch,
                    state_seq=post.state_seq,
                    containment_active=post.containment_active,
                    intent_min_quorum=self.intent_authority.min_quorum,
                    recovery_min_quorum=self._recovery_verifier.min_quorum,
                )

            self._policy_epoch = next_policy_epoch
            self.intent_authority = next_intent_verifier
            self._recovery_verifier = next_recovery_verifier
            self._consumed_transition_ids.add(auth.request.transition_id)
            return PolicyTransitionDecision(
                transitioned=True,
                reason=Phase5DenialReason.NONE,
                detail="POLICY_TRANSITION_COMMITTED",
                policy_epoch=self._policy_epoch,
                state_seq=post.state_seq,
                containment_active=post.containment_active,
                intent_min_quorum=next_intent_verifier.min_quorum,
                recovery_min_quorum=next_recovery_verifier.min_quorum,
            )


def _validate_phase5c_witness(
    state_dir: Path,
    witness: Optional[ContinuityWitnessProtocol],
    require_witness: bool,
    authority_secret: bytes,
    integrity_key: Optional[bytes],
) -> None:
    if require_witness is not True or witness is None:
        raise ValueError("Phase 5C requires an independent continuity witness")
    store_key = (
        integrity_key
        if integrity_key is not None
        else hashlib.sha256(
            b"ailee-state-store-key/v1:" + authority_secret
        ).digest()
    )
    resolved_state = Path(state_dir).resolve()

    def _validate_node(node: ContinuityWitnessProtocol) -> None:
        if isinstance(node, QuorumContinuityWitness):
            for child in node.witnesses:
                _validate_node(child)
            return
        if isinstance(node, FileContinuityWitness):
            if node.witness_path.resolve().is_relative_to(resolved_state):
                raise ValueError("Continuity witness must be outside the state directory")
            if hmac.compare_digest(
                node._integrity_key, store_key
            ) or hmac.compare_digest(node._integrity_key, authority_secret):
                raise ValueError("Continuity witness requires a distinct integrity key")
            return
        sock_path = getattr(node, "socket_path", None)
        if sock_path is not None and Path(sock_path).resolve().is_relative_to(resolved_state):
            raise ValueError("Process witness socket must be outside the state directory")

    _validate_node(witness)


def create_phase5c_governor(
    state_dir: Path,
    *,
    classical_verifier: ClassicalVerifier,
    intent_approvers: Sequence[Any],
    intent_min_quorum: int,
    recovery_approvers: Sequence[Any],
    recovery_min_quorum: int,
    wallet_id: str = "offline-regtest-wallet-phase5c-1",
    policy: Optional[WalletPolicyConfig] = None,
    pq_verifier: Optional[PQVerifierProtocol] = None,
    geometric_observer: Optional[GeometricWalletObserver] = None,
    temporal_monitor: Optional[
        Union[TemporalShadowMonitor, ClippedTemporalShadowMonitor]
    ] = None,
    authority_secret: bytes = b"ailee-phase5c-containment-secret-v1",
    integrity_key: Optional[bytes] = None,
    witness: Optional[ContinuityWitnessProtocol] = None,
    require_witness: bool = True,
    min_intent_quorum_floor: int = 1,
    min_recovery_quorum_floor: int = 1,
    known_bitcoin_pubkeys: Sequence[str] = (),
    known_revoked_approver_ids: Sequence[str] = (),
    known_revoked_pubkeys: Sequence[str] = (),
) -> IndependentExecutionGovernor:
    """Create a fresh Phase 5C persistent wallet governor with separate recovery domain."""
    from .trust_separation import QuorumIntentVerifier, QuorumRecoveryVerifier

    _validate_phase5c_witness(
        state_dir, witness, require_witness, authority_secret, integrity_key
    )
    eff_policy = policy or create_phase5_policy()
    if eff_policy.allow_geometric_veto:
        raise ValueError("Phase 5C requires policy.allow_geometric_veto=False")
    if intent_min_quorum < min_intent_quorum_floor:
        raise ValueError("intent_min_quorum cannot be below min_intent_quorum_floor")
    if recovery_min_quorum < min_recovery_quorum_floor:
        raise ValueError(
            "recovery_min_quorum cannot be below min_recovery_quorum_floor"
        )

    btc_pks = sorted(
        {
            k.strip().lower()
            for k in known_bitcoin_pubkeys
            if type(k) is str and k.strip()
        }
    )
    enrolled_pks = {
        k.strip().lower()
        for k in (*eff_policy.enrolled_pq_pubkeys, *eff_policy.enrolled_classical_pubkeys)
        if type(k) is str and k.strip()
    }
    intent_verifier = QuorumIntentVerifier(
        intent_approvers,
        min_quorum=intent_min_quorum,
        expected_policy_epoch=1,
        require_policy_epoch=True,
        disallowed_pubkeys=sorted(set(btc_pks) | enrolled_pks),
        require_pq_only=eff_policy.require_pq_approvers,
    )
    recovery_verifier = QuorumRecoveryVerifier(
        recovery_approvers,
        min_quorum=recovery_min_quorum,
        disallowed_pubkeys=sorted(
            set(btc_pks) | enrolled_pks | set(intent_verifier.registered_pubkeys)
        ),
        require_pq_only=eff_policy.require_pq_approvers,
    )
    init_gov = {
        "policy_epoch": 1,
        "prev_payload_sha256": GENESIS_PREV_DIGEST,
        "last_recovery_nonce": 0,
        "consumed_intent_ids": [],
        "consumed_recovery_ids": [],
        "consumed_transition_ids": [],
        "intent_min_quorum": intent_verifier.min_quorum,
        "min_intent_quorum_floor": min_intent_quorum_floor,
        "intent_approvers": intent_verifier.export_descriptors(),
        "recovery_min_quorum": recovery_verifier.min_quorum,
        "min_recovery_quorum_floor": min_recovery_quorum_floor,
        "recovery_approvers": recovery_verifier.export_descriptors(),
        "revoked_approver_ids": [],
        "revoked_pubkeys": [],
        "known_bitcoin_pubkeys": btc_pks,
        "policy_snapshot": policy_to_snapshot(eff_policy),
    }
    sim = PersistentWalletSimulator.initialize(
        state_dir,
        classical_verifier=classical_verifier,
        wallet_id=wallet_id,
        policy=eff_policy,
        geometric_observer=geometric_observer,
        pq_verifier=pq_verifier,
        authority_secret=authority_secret,
        integrity_key=integrity_key,
        witness=witness,
        require_witness=require_witness,
        initial_governance_state=init_gov,
    )
    return IndependentExecutionGovernor(
        sim,
        intent_authority=intent_verifier,
        recovery_verifier=recovery_verifier,
        temporal_monitor=temporal_monitor,
        min_intent_quorum_floor=min_intent_quorum_floor,
        min_recovery_quorum_floor=min_recovery_quorum_floor,
        known_bitcoin_pubkeys=btc_pks,
        enforce_phase5c_continuity=True,
    )


def _descriptors_to_registered(items: Sequence[Dict[str, str]]) -> Tuple[Any, ...]:
    from .trust_separation import IntentApprovalAlgorithm, RegisteredApprover

    return tuple(
        RegisteredApprover(
            approver_id=item["approver_id"],
            algorithm=IntentApprovalAlgorithm(item["algorithm"]),
            pubkey_hex=item["pubkey_hex"],
        )
        for item in items
    )


def open_phase5c_governor(
    state_dir: Path,
    *,
    classical_verifier: ClassicalVerifier,
    fallback_intent_approvers: Sequence[Any],
    fallback_intent_min_quorum: int,
    fallback_recovery_approvers: Sequence[Any],
    fallback_recovery_min_quorum: int,
    wallet_id: str = "offline-regtest-wallet-phase5c-1",
    fallback_policy: Optional[WalletPolicyConfig] = None,
    pq_verifier: Optional[PQVerifierProtocol] = None,
    geometric_observer: Optional[GeometricWalletObserver] = None,
    temporal_monitor: Optional[
        Union[TemporalShadowMonitor, ClippedTemporalShadowMonitor]
    ] = None,
    authority_secret: bytes = b"ailee-phase5c-containment-secret-v1",
    integrity_key: Optional[bytes] = None,
    witness: Optional[ContinuityWitnessProtocol] = None,
    require_witness: bool = True,
    min_intent_quorum_floor: int = 1,
    min_recovery_quorum_floor: int = 1,
    known_bitcoin_pubkeys: Sequence[str] = (),
    known_revoked_approver_ids: Sequence[str] = (),
    known_revoked_pubkeys: Sequence[str] = (),
) -> IndependentExecutionGovernor:
    """Re-open a persisted Phase 5C governor cleanly or fail-closed across restarts."""
    from .trust_separation import QuorumIntentVerifier, QuorumRecoveryVerifier

    _validate_phase5c_witness(
        state_dir, witness, require_witness, authority_secret, integrity_key
    )
    eff_fallback_policy = fallback_policy or create_phase5_policy()
    sim = PersistentWalletSimulator.open(
        state_dir,
        classical_verifier=classical_verifier,
        wallet_id=wallet_id,
        policy=eff_fallback_policy,
        geometric_observer=geometric_observer,
        pq_verifier=pq_verifier,
        authority_secret=authority_secret,
        integrity_key=integrity_key,
        witness=witness,
        require_witness=require_witness,
    )
    gov = sim.governance_state_copy()
    st = sim.status()
    btc_pks = sorted(
        {
            k.strip().lower()
            for k in known_bitcoin_pubkeys
            if type(k) is str and k.strip()
        }
    )
    if gov is not None and st.initialized:
        intent_regs = _descriptors_to_registered(gov["intent_approvers"])
        rec_regs = _descriptors_to_registered(gov["recovery_approvers"])
        intent_q = int(gov["intent_min_quorum"])
        rec_q = int(gov["recovery_min_quorum"])
        i_floor = max(min_intent_quorum_floor, int(gov["min_intent_quorum_floor"]))
        r_floor = max(min_recovery_quorum_floor, int(gov["min_recovery_quorum_floor"]))
        if intent_q < i_floor or rec_q < r_floor:
            raise ValueError("Persisted quorums do not satisfy configured floors")
        pol_epoch = int(gov["policy_epoch"])
        rev_ids = tuple(gov["revoked_approver_ids"])
        rev_pks = tuple(gov["revoked_pubkeys"])
        btc_pks = sorted(set(btc_pks) | set(gov["known_bitcoin_pubkeys"]))
    else:
        intent_regs = tuple(fallback_intent_approvers)
        rec_regs = tuple(fallback_recovery_approvers)
        intent_q = fallback_intent_min_quorum
        rec_q = fallback_recovery_min_quorum
        i_floor = min_intent_quorum_floor
        r_floor = min_recovery_quorum_floor
        pol_epoch = st.policy_epoch
        rev_ids = tuple(
            sorted({s.strip() for s in known_revoked_approver_ids if s.strip()})
        )
        rev_pks = tuple(
            sorted({s.strip().lower() for s in known_revoked_pubkeys if s.strip()})
        )

    rec_pks = {a.pubkey_hex for a in rec_regs}
    intent_pks = {a.pubkey_hex for a in intent_regs}
    active_policy = sim.policy
    enrolled_pks = {
        k.strip().lower()
        for k in (
            *active_policy.enrolled_pq_pubkeys,
            *active_policy.enrolled_classical_pubkeys,
        )
        if type(k) is str and k.strip()
    }
    intent_verifier = QuorumIntentVerifier(
        intent_regs,
        min_quorum=intent_q,
        expected_policy_epoch=pol_epoch,
        require_policy_epoch=True,
        revoked_approver_ids=rev_ids,
        revoked_pubkeys=rev_pks,
        disallowed_pubkeys=sorted(set(btc_pks) | enrolled_pks | rec_pks),
        require_pq_only=active_policy.require_pq_approvers,
    )
    recovery_verifier = QuorumRecoveryVerifier(
        rec_regs,
        min_quorum=rec_q,
        revoked_approver_ids=rev_ids,
        revoked_pubkeys=rev_pks,
        disallowed_pubkeys=sorted(set(btc_pks) | enrolled_pks | intent_pks),
        require_pq_only=active_policy.require_pq_approvers,
    )
    return IndependentExecutionGovernor(
        sim,
        intent_authority=intent_verifier,
        recovery_verifier=recovery_verifier,
        temporal_monitor=temporal_monitor,
        min_intent_quorum_floor=i_floor,
        min_recovery_quorum_floor=r_floor,
        known_bitcoin_pubkeys=btc_pks,
        enforce_phase5c_continuity=True,
    )


@dataclass(frozen=True)
class ReferenceWalletState:
    """Minimal mathematical reference state for Phase 5C transition verification."""

    contained: bool
    integrity_compromised: bool
    state_seq: int
    policy_epoch: int
    containment_epoch: int
    last_tx_nonce: int
    last_recovery_nonce: int
    rolling_spent_sats: int
    consecutive_rejections: int
    seen_request_ids: FrozenSet[str]
    consumed_intent_ids: FrozenSet[str]
    consumed_recovery_ids: FrozenSet[str]
    consumed_transition_ids: FrozenSet[str]
    active_intent_approvers: FrozenSet[str]
    active_recovery_approvers: FrozenSet[str]
    revoked_ids: FrozenSet[str]
    intent_min_quorum: int
    recovery_min_quorum: int
    min_intent_quorum_floor: int
    min_recovery_quorum_floor: int
    max_spend_sats: int
    daily_velocity_limit_sats: int
    min_policy_version: int
    prohibited_classical_locked: bool


def assert_temporal_persistence_invariants(
    prev: ReferenceWalletState,
    nxt: ReferenceWalletState,
    *,
    execution_authorized: bool,
    recovery_succeeded: bool,
    commit_succeeded: bool,
    c_valid: Optional[bool] = None,
    i_valid: Optional[bool] = None,
    p_valid: Optional[bool] = None,
    f_valid: Optional[bool] = None,
) -> None:
    """Check the listed temporal and persistence invariants in the reference model."""
    if prev.contained and not recovery_succeeded:
        assert (
            nxt.contained
        ), "Containment persistence violated: K(t)=1 & R(t)=0 => K(t+1)=1"
    if prev.contained:
        assert not execution_authorized, "K(t)=1 => E(x,t)=0 violated"
    if execution_authorized:
        assert commit_succeeded, "E(x,t)=1 => D(x,t)=1 violated"
        if None not in (c_valid, i_valid, p_valid, f_valid):
            assert c_valid and i_valid and p_valid and f_valid and not prev.contained
        assert nxt.state_seq > prev.state_seq, "Committed S_{n+1} > S_n violated"
    if commit_succeeded:
        assert nxt.state_seq > prev.state_seq, "S_{n+1} > S_n violated"
        assert nxt.policy_epoch >= prev.policy_epoch, "P_{e+1} >= P_e violated"


class ReferenceWalletStateMachine:
    """Executable abstract transition reference; not a proof of the implementation."""

    def __init__(self, initial: ReferenceWalletState) -> None:
        self.state = initial

    def step_execute(
        self,
        *,
        c_valid: bool,
        i_valid: bool,
        intent_id: Optional[str],
        intent_policy_epoch: Optional[int],
        spend_sats: int,
        policy_version_claimed: int,
        request_id: str,
        tx_nonce: int,
        pq_locked_missing: bool = False,
        critical_latch: bool = False,
        commit_succeeds: bool = True,
    ) -> Tuple[bool, str, ReferenceWalletState]:
        s = self.state
        if s.contained:
            return False, "CONTAINMENT_ACTIVE", s

        eff_p = (
            c_valid
            and policy_version_claimed >= s.min_policy_version
            and not pq_locked_missing
            and spend_sats <= s.max_spend_sats
            and (s.rolling_spent_sats + spend_sats) <= s.daily_velocity_limit_sats
        )
        eff_i = i_valid and intent_policy_epoch == s.policy_epoch
        eff_f = (
            intent_id is not None
            and intent_id not in s.consumed_intent_ids
            and request_id not in s.seen_request_ids
            and tx_nonce > s.last_tx_nonce
        )
        inv = evaluate_execution_invariant(
            c_crypto_valid=c_valid,
            i_intent_authenticated=eff_i,
            p_permissions_valid=eff_p,
            f_freshness_continuity_valid=eff_f,
            k_containment_active=s.contained,
        )
        if not commit_succeeds:
            nxt = replace(
                s,
                contained=True,
                integrity_compromised=True,
                containment_epoch=s.containment_epoch + 1,
                prohibited_classical_locked=True,
            )
            self.state = nxt
            assert_temporal_persistence_invariants(
                s,
                nxt,
                execution_authorized=False,
                recovery_succeeded=False,
                commit_succeeded=False,
            )
            return False, "STATE_CONTINUITY_FAILED", nxt

        if inv.execution_permitted:
            assert intent_id is not None
            nxt = replace(
                s,
                state_seq=s.state_seq + 1,
                last_tx_nonce=tx_nonce,
                rolling_spent_sats=s.rolling_spent_sats + spend_sats,
                consecutive_rejections=0,
                seen_request_ids=s.seen_request_ids | {request_id},
                consumed_intent_ids=s.consumed_intent_ids | {intent_id},
            )
            self.state = nxt
            assert_temporal_persistence_invariants(
                s,
                nxt,
                execution_authorized=True,
                recovery_succeeded=False,
                commit_succeeded=True,
                c_valid=c_valid,
                i_valid=eff_i,
                p_valid=eff_p,
                f_valid=eff_f,
            )
            return True, "NONE", nxt

        will_latch = (
            critical_latch
            or policy_version_claimed < s.min_policy_version
            or pq_locked_missing
            or (s.consecutive_rejections + 1 >= 3)
        )
        nxt = replace(
            s,
            state_seq=s.state_seq + 1,
            consecutive_rejections=s.consecutive_rejections + 1,
            contained=will_latch,
            containment_epoch=(
                s.containment_epoch + 1 if will_latch else s.containment_epoch
            ),
        )
        self.state = nxt
        assert_temporal_persistence_invariants(
            s,
            nxt,
            execution_authorized=False,
            recovery_succeeded=False,
            commit_succeeded=True,
        )
        return False, "DENIED", nxt

    def step_recover(
        self,
        *,
        recovery_id: str,
        recovery_nonce: int,
        quorum_valid: bool,
        binds_state: bool,
        acknowledge_integrity_fault: bool,
        commit_succeeds: bool = True,
    ) -> Tuple[bool, str, ReferenceWalletState]:
        s = self.state
        valid_rec = (
            s.contained
            and quorum_valid
            and binds_state
            and not s.integrity_compromised
            and recovery_nonce > s.last_recovery_nonce
            and recovery_id not in s.consumed_recovery_ids
        )
        if not valid_rec:
            if not s.contained or s.integrity_compromised:
                return False, "RECOVERY_DENIED", s
            nxt = replace(s, state_seq=s.state_seq + 1)
            self.state = nxt
            assert_temporal_persistence_invariants(
                s,
                nxt,
                execution_authorized=False,
                recovery_succeeded=False,
                commit_succeeded=True,
            )
            return False, "RECOVERY_DENIED", nxt

        if not commit_succeeds:
            nxt = replace(
                s,
                contained=True,
                integrity_compromised=True,
                containment_epoch=s.containment_epoch + 1,
            )
            self.state = nxt
            assert_temporal_persistence_invariants(
                s,
                nxt,
                execution_authorized=False,
                recovery_succeeded=False,
                commit_succeeded=False,
            )
            return False, "RECOVERY_PERSISTENCE_FAILED", nxt

        nxt = replace(
            s,
            contained=False,
            integrity_compromised=False,
            consecutive_rejections=0,
            state_seq=s.state_seq + 1,
            last_recovery_nonce=recovery_nonce,
            consumed_recovery_ids=s.consumed_recovery_ids | {recovery_id},
        )
        self.state = nxt
        assert_temporal_persistence_invariants(
            s,
            nxt,
            execution_authorized=False,
            recovery_succeeded=True,
            commit_succeeded=True,
        )
        return True, "RECOVERED", nxt

    def step_policy_transition(
        self,
        *,
        transition_id: str,
        target_policy_epoch: int,
        recovery_quorum_valid: bool,
        new_intent_min_quorum: Optional[int] = None,
        allow_threshold_reduction: bool = False,
        new_max_spend_sats: Optional[int] = None,
        new_min_policy_version: Optional[int] = None,
        commit_succeeds: bool = True,
    ) -> Tuple[bool, str, ReferenceWalletState]:
        s = self.state
        eff_q = (
            s.intent_min_quorum
            if new_intent_min_quorum is None
            else new_intent_min_quorum
        )
        eff_spend = (
            s.max_spend_sats if new_max_spend_sats is None else new_max_spend_sats
        )
        eff_ver = (
            s.min_policy_version
            if new_min_policy_version is None
            else new_min_policy_version
        )
        valid_trans = (
            not s.integrity_compromised
            and recovery_quorum_valid
            and transition_id not in s.consumed_transition_ids
            and target_policy_epoch == s.policy_epoch + 1
            and eff_ver >= s.min_policy_version
            and eff_q >= s.min_intent_quorum_floor
            and eff_q <= len(s.active_intent_approvers)
            and (
                eff_q >= s.intent_min_quorum
                or (allow_threshold_reduction and not s.contained)
            )
            and (not s.contained or eff_spend <= s.max_spend_sats)
        )
        if not valid_trans:
            if not s.contained and not s.integrity_compromised:
                nxt = replace(s, state_seq=s.state_seq + 1)
                self.state = nxt
                return False, "POLICY_TRANSITION_DENIED", nxt
            return False, "POLICY_TRANSITION_DENIED", s

        if not commit_succeeds:
            nxt = replace(
                s,
                contained=True,
                integrity_compromised=True,
                containment_epoch=s.containment_epoch + 1,
            )
            self.state = nxt
            return False, "STATE_CONTINUITY_FAILED", nxt

        nxt = replace(
            s,
            state_seq=s.state_seq + 1,
            policy_epoch=target_policy_epoch,
            intent_min_quorum=eff_q,
            max_spend_sats=eff_spend,
            min_policy_version=eff_ver,
            consumed_transition_ids=s.consumed_transition_ids | {transition_id},
        )
        self.state = nxt
        assert_temporal_persistence_invariants(
            s,
            nxt,
            execution_authorized=False,
            recovery_succeeded=False,
            commit_succeeded=True,
        )
        return True, "POLICY_TRANSITION_COMMITTED", nxt
