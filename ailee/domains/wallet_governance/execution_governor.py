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
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import (
    Any,
    Dict,
    Optional,
    Protocol,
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
    is_simulated_test_address,
)
from .layers import (
    ClassicalVerifier,
    HmacTestFixtureVerifier,
    PQVerifierProtocol,
    validate_cryptographic_layer,
    validate_operational_layer,
)
from .migration import MigrationState
from .persistence import PersistentWalletSimulator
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
    MISSING_AUTHENTICATED_INTENT = "MISSING_AUTHENTICATED_INTENT"
    INVALID_INTENT_AUTH = "INVALID_INTENT_AUTH"
    INTENT_WALLET_OR_CONTEXT_MISMATCH = "INTENT_WALLET_OR_CONTEXT_MISMATCH"
    INTENT_TX_MISMATCH = "INTENT_TX_MISMATCH"
    INTENT_QUORUM_INSUFFICIENT = "INTENT_QUORUM_INSUFFICIENT"
    INTENT_SIGNER_NOT_INDEPENDENT = "INTENT_SIGNER_NOT_INDEPENDENT"
    INTENT_EXPIRED = "INTENT_EXPIRED"
    INTENT_REPLAYED = "INTENT_REPLAYED"
    ENVIRONMENT_COMPROMISED = "ENVIRONMENT_COMPROMISED"
    DOWNGRADE_ATTEMPT = "DOWNGRADE_ATTEMPT"
    PROHIBITED_CLASSICAL_LOCKED = "PROHIBITED_CLASSICAL_LOCKED"
    PERMISSION_LIMIT_EXCEEDED = "PERMISSION_LIMIT_EXCEEDED"
    UNSAFE_ADDRESS_REUSE = "UNSAFE_ADDRESS_REUSE"
    QUANTUM_EXPOSED_SCRIPT_FORBIDDEN = "QUANTUM_EXPOSED_SCRIPT_FORBIDDEN"
    TX_REPLAY_OR_STALE = "TX_REPLAY_OR_STALE"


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
) -> WalletPolicyConfig:
    """Create a Phase 5 policy with geometric/statistical telemetry strictly advisory."""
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
    return True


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

        self.simulator = simulator
        self.intent_authority = intent_authority
        self.temporal_monitor = temporal_monitor
        self._consumed_intent_ids: Set[str] = set()

    def _evaluate_permission_predicate(
        self,
        tx: object,
        intent_outcome: IntentVerificationOutcome,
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

        if (
            type(tx.policy_version_claimed) is not int
            or tx.policy_version_claimed < policy.min_policy_version
        ):
            return False, Phase5DenialReason.DOWNGRADE_ATTEMPT, True

        if self.simulator.migration.prohibited_classical_locked:
            if not (tx.pq_algorithm and tx.pq_pubkey_hex and tx.pq_signature_hex):
                return False, Phase5DenialReason.PROHIBITED_CLASSICAL_LOCKED, True
            if self.simulator.pq_verifier is not None and not (
                self.simulator.pq_verifier.verify(
                    tx.pq_algorithm,
                    tx.canonical_message_bytes(),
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
        """Evaluate E = C & I & P & F & (~K) and delegate authorized runs to simulator."""
        if current_time_ms is not None and (
            type(current_time_ms) is not int or current_time_ms < 0
        ):
            raise ValueError(
                "current_time_ms must be a non-negative integer when given"
            )

        # Stage 1: Independent containment & persisted store continuity (K=1 => E=0)
        if (
            self.simulator.containment.active
            or self.simulator.migration.state is MigrationState.CONTAINMENT
        ):
            return self._short_circuit_contained(Phase5DenialReason.CONTAINMENT_ACTIVE)

        if not self.simulator.verify_continuity():
            return self._short_circuit_contained(
                Phase5DenialReason.STATE_CONTINUITY_FAILED
            )

        # Stage 2: Independent evaluation of C, I, P, F predicates
        c_ok, c_wallet_reason, msg = validate_cryptographic_layer(
            tx,
            self.simulator.policy,
            self.simulator.classical_verifier,
            self.simulator.pq_verifier,
        )
        c_reason = _CRYPTO_REASON_MAP.get(
            c_wallet_reason, Phase5DenialReason.MALFORMED_CANDIDATE
        )
        tx_msg_hex = msg.hex() if msg is not None else None

        i_outcome = self.intent_authority.verify_submission(
            auth_intent, tx, self.simulator.store.wallet_id
        )
        i_ok = i_outcome.verified
        i_reason = i_outcome.reason
        i_latch = i_outcome.trigger_containment

        p_ok, p_reason, p_latch = self._evaluate_permission_predicate(tx, i_outcome)

        eval_time_ms: Optional[int] = current_time_ms
        eff_intent: Optional[IntentRecord] = None
        if i_outcome.authenticated and i_outcome.intent is not None:
            if eval_time_ms is None:
                eval_time_ms = i_outcome.intent.current_time_ms
            eff_quorum = (
                i_outcome.verified_quorum_count
                if i_outcome.verified_quorum_count is not None
                else i_outcome.intent.obtained_quorum_approvals
            )
            eff_intent = replace(
                i_outcome.intent,
                current_time_ms=eval_time_ms,
                obtained_quorum_approvals=eff_quorum,
            )
        elif eval_time_ms is None and type(tx) is WalletCandidateTx:
            if type(tx.created_at_ms) is int:
                eval_time_ms = tx.created_at_ms

        f_ok, f_reason = self._evaluate_freshness_predicate(tx, i_outcome, eval_time_ms)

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
            assert eff_intent is not None
            assert i_outcome.intent_id is not None
            sim_dec = self.simulator.evaluate_tx(tx, eff_intent)
            post_k = (
                self.simulator.containment.active
                or self.simulator.migration.state is MigrationState.CONTAINMENT
            )
            if sim_dec.execution_authorized and not post_k:
                self._consumed_intent_ids.add(i_outcome.intent_id)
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
