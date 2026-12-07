# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""5-layer deny-overrides Bitcoin wallet governance pipeline (experimental).

Implements:
  Layer 1 — Mandatory cryptographic & safety validation (no mainnet)
  Layer 2 — Deterministic operational & intent governance
  Layer 3 — Experimental geometric governance (8D Z[sqrt(2)] + 5D zonotope)
  Layer 4 — Independent fail-closed containment K(x, t)
  Layer 5 — Simulated regtest/testnet authorization + bounded non-secret regen
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from typing import (
    Callable,
    Dict,
    FrozenSet,
    List,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
)

from ..cybersecurity.geometric import (
    FeatureSchema,
    FeatureSpec,
    HypersphereWindow,
    ProjectionConfig,
    Quadratic,
)
from ..cybersecurity.geometric.zonotope_5d import CutAndProject5D, PrecisionMode
from .contracts import (
    MAX_AGE_MS,
    MAX_SATOSHIS,
    QUANTUM_EXPOSED_SCRIPTS,
    TICKS_PER_UNIT,
    FeatureProvenance,
    IntentRecord,
    NetworkMode,
    ScriptType,
    WalletCandidateTx,
    WalletDenialReason,
    WalletExecutionOutcome,
    WalletGovernanceDecision,
    WalletPolicyConfig,
    WalletStateVector,
    canonical_fingerprint,
    compute_inputs_commitment_hex,
    compute_outputs_commitment_hex,
    is_simulated_test_address,
)


class ClassicalVerifier(Protocol):
    def verify(self, message: bytes, pubkey_hex: str, signature_hex: str) -> bool: ...


class HmacTestFixtureVerifier:
    """Pure-stdlib HMAC-SHA256 verifier for offline synthetic test fixtures only.

    NOT a substitute for secp256k1 ECDSA in real signing environments.
    """

    def __init__(
        self, shared_test_key: bytes = b"ailee-regtest-fixture-hmac-key"
    ) -> None:
        self._key = shared_test_key

    def sign(self, message: bytes, pubkey_hex: str) -> str:
        return hmac.new(
            self._key, bytes.fromhex(pubkey_hex) + message, hashlib.sha256
        ).hexdigest()

    def verify(self, message: bytes, pubkey_hex: str, signature_hex: str) -> bool:
        try:
            expected = self.sign(message, pubkey_hex)
            return hmac.compare_digest(expected, signature_hex.lower())
        except Exception:
            return False


class Secp256k1EcdsaVerifier:
    """Standards-based secp256k1 ECDSA verifier using `cryptography` or `ecdsa`."""

    def verify(self, message: bytes, pubkey_hex: str, signature_hex: str) -> bool:
        try:
            pub_bytes = bytes.fromhex(pubkey_hex)
            sig_bytes = bytes.fromhex(signature_hex)
        except ValueError:
            return False
        try:
            from cryptography.hazmat.primitives import hashes
            from cryptography.hazmat.primitives.asymmetric import ec

            pub = ec.EllipticCurvePublicKey.from_encoded_point(
                ec.SECP256K1(), pub_bytes
            )
            pub.verify(sig_bytes, message, ec.ECDSA(hashes.SHA256()))
            return True
        except ImportError:
            pass
        except Exception:
            return False

        try:
            import ecdsa  # type: ignore[import-untyped]

            vk = ecdsa.VerifyingKey.from_string(pub_bytes, curve=ecdsa.SECP256k1)
            return bool(
                vk.verify(
                    sig_bytes,
                    message,
                    hashfunc=hashlib.sha256,
                    sigdecode=ecdsa.util.sigdecode_der,
                )
            )
        except Exception:
            return False


class PQVerifierProtocol(Protocol):
    def verify(
        self, algorithm: str, message: bytes, pubkey_hex: str, signature_hex: str
    ) -> bool: ...


@dataclass
class WalletLedgerState:
    """Independently maintained wallet operational & exposure ledger."""

    exposed_pubkeys: Set[str] = field(default_factory=set)
    used_addresses: Set[str] = field(default_factory=set)
    seen_request_ids: Set[str] = field(default_factory=set)
    last_nonce: int = 0
    rolling_spent_sats: int = 0

    def record_authorized(self, tx: WalletCandidateTx) -> None:
        self.seen_request_ids.add(tx.request_id)
        if tx.nonce > self.last_nonce:
            self.last_nonce = tx.nonce
        for inp in tx.inputs:
            self.exposed_pubkeys.add(inp.pubkey_hex.lower())
            self.used_addresses.add(inp.address)
        for out in tx.outputs:
            if not out.is_change:
                self.rolling_spent_sats += out.amount_sats
            self.used_addresses.add(out.address)

    def clone(self) -> WalletLedgerState:
        """Return an isolated deep copy for transactional state staging."""
        return WalletLedgerState(
            exposed_pubkeys=set(self.exposed_pubkeys),
            used_addresses=set(self.used_addresses),
            seen_request_ids=set(self.seen_request_ids),
            last_nonce=self.last_nonce,
            rolling_spent_sats=self.rolling_spent_sats,
        )

    def restore_from(self, other: WalletLedgerState) -> None:
        """Replace mutable ledger fields from another verified snapshot."""
        self.exposed_pubkeys = set(other.exposed_pubkeys)
        self.used_addresses = set(other.used_addresses)
        self.seen_request_ids = set(other.seen_request_ids)
        self.last_nonce = other.last_nonce
        self.rolling_spent_sats = other.rolling_spent_sats


@dataclass(frozen=True)
class ContainmentReleaseToken:
    authority_id: str
    nonce: int
    mac_hex: str
    containment_epoch: Optional[int] = None
    explicit_authorization: bool = True
    integrity_remediation: bool = False


class IndependentContainmentGuard:
    """Layer 4 independent fail-closed containment latch K(x, t).

    Isolated from candidate generator G and Layer 3 geometric governance.
    Cannot be cleared by untrusted requests or geometric observer outputs.
    """

    def __init__(
        self, authority_secret: bytes = b"ailee-independent-containment-secret"
    ) -> None:
        if type(authority_secret) is not bytes or len(authority_secret) == 0:
            raise ValueError("authority_secret must be non-empty bytes")
        self._secret = authority_secret
        self._latched: bool = False
        self._reason: Optional[str] = None
        self._consecutive_rejections: int = 0
        self._containment_epoch: int = 0
        self._last_release_nonce: int = 0
        self._integrity_compromised: bool = False
        self._failed_recovery_attempts: int = 0

    @property
    def active(self) -> bool:
        return self._latched

    @property
    def trigger_reason(self) -> Optional[str]:
        return self._reason

    @property
    def consecutive_rejections(self) -> int:
        return self._consecutive_rejections

    @property
    def containment_epoch(self) -> int:
        return self._containment_epoch

    @property
    def last_release_nonce(self) -> int:
        return self._last_release_nonce

    @property
    def integrity_compromised(self) -> bool:
        return self._integrity_compromised

    @property
    def failed_recovery_attempts(self) -> int:
        return self._failed_recovery_attempts

    def trigger(
        self,
        reason: str,
        *,
        integrity_compromised: bool = False,
        advance_epoch: bool = False,
    ) -> None:
        clean_reason = (
            reason.strip()
            if type(reason) is str and reason.strip()
            else "unspecified_containment_trigger"
        )
        if (
            not self._latched
            or advance_epoch
            or (integrity_compromised and not self._integrity_compromised)
        ):
            self._containment_epoch += 1
        self._latched = True
        self._reason = clean_reason
        if integrity_compromised:
            self._integrity_compromised = True

    def note_rejection(self, reason: WalletDenialReason) -> None:
        self._consecutive_rejections += 1
        if reason in (
            WalletDenialReason.DOWNGRADE_ATTEMPT,
            WalletDenialReason.ENVIRONMENT_COMPROMISED,
            WalletDenialReason.INVALID_CLASSICAL_SIGNATURE,
            WalletDenialReason.INVALID_PQ_SIGNATURE,
            WalletDenialReason.MAINNET_FORBIDDEN,
        ):
            self.trigger(f"critical_security_trigger:{reason.value}")
        elif self._consecutive_rejections >= 3:
            self.trigger("consecutive_rejection_threshold_exceeded")

    def note_success(self) -> None:
        if not self._latched:
            self._consecutive_rejections = 0

    def _release_mac(
        self,
        authority_id: str,
        nonce: int,
        containment_epoch: int,
        explicit_authorization: bool,
        integrity_remediation: bool,
    ) -> str:
        payload = json.dumps(
            [
                "ailee-containment-release/v2",
                authority_id,
                nonce,
                containment_epoch,
                explicit_authorization,
                integrity_remediation,
            ],
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest()

    def issue_release_token(
        self,
        authority_id: str,
        nonce: int,
        *,
        containment_epoch: Optional[int] = None,
        explicit_authorization: bool = True,
        integrity_remediation: bool = False,
    ) -> ContainmentReleaseToken:
        if type(authority_id) is not str or not authority_id.strip():
            raise ValueError("authority_id must be a non-empty string")
        if type(nonce) is not int or nonce <= 0:
            raise ValueError("nonce must be a positive integer")
        if (
            type(explicit_authorization) is not bool
            or type(integrity_remediation) is not bool
        ):
            raise ValueError("authorization flags must be booleans")
        epoch = (
            self._containment_epoch if containment_epoch is None else containment_epoch
        )
        if type(epoch) is not int or epoch < 0:
            raise ValueError("containment_epoch must be a non-negative integer")
        mac = self._release_mac(
            authority_id,
            nonce,
            epoch,
            explicit_authorization,
            integrity_remediation,
        )
        return ContainmentReleaseToken(
            authority_id=authority_id,
            nonce=nonce,
            mac_hex=mac,
            containment_epoch=epoch,
            explicit_authorization=explicit_authorization,
            integrity_remediation=integrity_remediation,
        )

    def clear_with_authority(
        self,
        token: ContainmentReleaseToken,
        *,
        acknowledge_integrity_fault: bool = False,
    ) -> bool:
        if type(token) is not ContainmentReleaseToken:
            self._failed_recovery_attempts += 1
            if not self._latched:
                self.trigger("forged_recovery_token_attempt")
            return False
        if (
            type(token.authority_id) is not str
            or not token.authority_id.strip()
            or type(token.nonce) is not int
            or token.nonce <= 0
            or type(token.mac_hex) is not str
            or len(token.mac_hex) != 64
            or type(token.containment_epoch) is not int
            or token.containment_epoch < 0
            or type(token.explicit_authorization) is not bool
            or type(token.integrity_remediation) is not bool
        ):
            self._failed_recovery_attempts += 1
            if not self._latched:
                self.trigger("forged_recovery_token_attempt")
            return False

        expected = self._release_mac(
            token.authority_id,
            token.nonce,
            token.containment_epoch,
            token.explicit_authorization,
            token.integrity_remediation,
        )
        mac_valid = hmac.compare_digest(expected, token.mac_hex.lower())
        if not mac_valid:
            self._failed_recovery_attempts += 1
            if not self._latched:
                # Forged release token against an unlatched guard triggers containment.
                self.trigger("forged_recovery_token_attempt")
            return False

        if not self._latched:
            # Repeated recovery request when already unlatched never succeeds.
            self._failed_recovery_attempts += 1
            return False

        if not token.explicit_authorization:
            self._failed_recovery_attempts += 1
            return False

        if (
            token.nonce <= self._last_release_nonce
            or token.containment_epoch != self._containment_epoch
        ):
            self._failed_recovery_attempts += 1
            return False

        if self._integrity_compromised and not (
            acknowledge_integrity_fault and token.integrity_remediation
        ):
            self._failed_recovery_attempts += 1
            return False

        self._latched = False
        self._reason = None
        self._consecutive_rejections = 0
        self._integrity_compromised = False
        self._last_release_nonce = token.nonce
        return True

    def clone(self) -> IndependentContainmentGuard:
        """Create an isolated copy sharing the same authority secret for staging."""
        copy_guard = IndependentContainmentGuard(self._secret)
        copy_guard._latched = self._latched
        copy_guard._reason = self._reason
        copy_guard._consecutive_rejections = self._consecutive_rejections
        copy_guard._containment_epoch = self._containment_epoch
        copy_guard._last_release_nonce = self._last_release_nonce
        copy_guard._integrity_compromised = self._integrity_compromised
        copy_guard._failed_recovery_attempts = self._failed_recovery_attempts
        return copy_guard

    def restore_from(self, other: IndependentContainmentGuard) -> None:
        """Restore guard state from a verified staged copy."""
        self._latched = other._latched
        self._reason = other._reason
        self._consecutive_rejections = other._consecutive_rejections
        self._containment_epoch = other._containment_epoch
        self._last_release_nonce = other._last_release_nonce
        self._integrity_compromised = other._integrity_compromised
        self._failed_recovery_attempts = other._failed_recovery_attempts

    def restore_persisted_state(
        self,
        *,
        latched: bool,
        reason: Optional[str],
        consecutive_rejections: int,
        containment_epoch: int,
        last_release_nonce: int,
        integrity_compromised: bool,
        failed_recovery_attempts: int,
    ) -> None:
        """Restore validated persisted containment state from durable storage."""
        self._latched = latched
        self._reason = reason
        self._consecutive_rejections = consecutive_rejections
        self._containment_epoch = containment_epoch
        self._last_release_nonce = last_release_nonce
        self._integrity_compromised = integrity_compromised
        self._failed_recovery_attempts = failed_recovery_attempts


def _clamp_norm(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))


def _to_tick(value: float) -> int:
    return max(-TICKS_PER_UNIT, min(TICKS_PER_UNIT, int(round(value * TICKS_PER_UNIT))))


def wallet_8d_schema() -> FeatureSchema:
    return FeatureSchema(
        "wallet-operational-8d/v1",
        "wallet-normalized/v1",
        tuple(
            FeatureSpec(name, -TICKS_PER_UNIT, TICKS_PER_UNIT)
            for name in ("c", "q", "i", "p", "t", "e", "r", "h")
        ),
    )


class GeometricWalletObserver:
    """Layer 3 experimental geometric governance over x = (c, q, i, p, t, e, r, h).

    Evaluates:
      1. 8D -> 4D exact Z[sqrt(2)] cut-and-project hypersphere (PR #103 engine)
      2. 5D -> 3D canonical hypercube zonotope over core (c, q, i, p, t)
    Never overrides L1, L2, or L4.
    """

    def __init__(
        self,
        *,
        zonotope_scale: float = 0.75,
        sqrt2_radius_norm: float = 0.65,
        require_both_windows: bool = True,
        precision_mode: PrecisionMode = PrecisionMode.CONTROLLED_DECIMAL_80,
    ) -> None:
        self.schema8 = wallet_8d_schema()
        self.proj8 = ProjectionConfig.cut_and_project_sqrt2(self.schema8)
        r_ticks_sq = int(round((sqrt2_radius_norm * TICKS_PER_UNIT) ** 2))
        self.window8 = HypersphereWindow(
            (Quadratic(0),) * 4,
            Quadratic(max(1, r_ticks_sq) * self.proj8.normalizer_squared),
            self.proj8.normalizer_squared,
        )
        self.proj5 = CutAndProject5D.bi_injective(precision_mode)
        self.zonotope_scale = zonotope_scale
        self.require_both_windows = require_both_windows

    def evaluate(self, state: WalletStateVector) -> Tuple[bool, float, int]:
        """Return (admissible, zonotope_gauge, sqrt2_margin_ticks_sq)."""
        res8 = self.proj8.project(state.values_ticks)
        eval8 = self.window8.evaluate(
            res8.perpendicular, normalizer_squared=res8.normalizer_squared
        )
        eval5 = self.proj5.evaluate_zonotope(state.core_5d, scale=self.zonotope_scale)
        admissible_8 = eval8.member
        admissible_5 = eval5.member
        admissible = (
            (admissible_8 and admissible_5)
            if self.require_both_windows
            else admissible_5
        )
        margin8 = eval8.margin.a if eval8.margin is not None else -1
        gauge5 = eval5.gauge if eval5.gauge is not None else float("inf")
        return admissible, gauge5, margin8


def check_enrolled_signing_keys(
    tx: WalletCandidateTx,
    policy: WalletPolicyConfig,
    revoked_pubkeys: FrozenSet[str] = frozenset(),
) -> Tuple[bool, WalletDenialReason]:
    """Verify transaction signing public keys against enrolled allowlists and revocations."""
    norm_revoked = frozenset(k.strip().lower() for k in revoked_pubkeys if k)
    classical_pub = tx.classical_pubkey_hex.strip().lower()
    if classical_pub in norm_revoked:
        return False, WalletDenialReason.UNENROLLED_SIGNING_KEY

    enrolled_c = frozenset(
        k.strip().lower() for k in policy.enrolled_classical_pubkeys if k
    )
    if policy.enforce_enrolled_pubkeys or enrolled_c:
        if not enrolled_c or classical_pub not in enrolled_c:
            return False, WalletDenialReason.UNENROLLED_SIGNING_KEY
        for inp in tx.inputs:
            in_pk = inp.pubkey_hex.strip().lower()
            if in_pk in norm_revoked or in_pk not in enrolled_c:
                return False, WalletDenialReason.UNENROLLED_SIGNING_KEY
    elif any(inp.pubkey_hex.strip().lower() in norm_revoked for inp in tx.inputs):
        return False, WalletDenialReason.UNENROLLED_SIGNING_KEY

    pq_pub = (
        tx.pq_pubkey_hex.strip().lower()
        if type(tx.pq_pubkey_hex) is str and tx.pq_pubkey_hex.strip()
        else None
    )
    if pq_pub is not None and pq_pub in norm_revoked:
        return False, WalletDenialReason.UNENROLLED_SIGNING_KEY

    enrolled_pq = frozenset(k.strip().lower() for k in policy.enrolled_pq_pubkeys if k)
    if policy.enforce_enrolled_pubkeys or policy.require_pq_hybrid or enrolled_pq:
        if policy.require_pq_hybrid or pq_pub is not None:
            if not enrolled_pq or pq_pub is None or pq_pub not in enrolled_pq:
                return False, WalletDenialReason.UNENROLLED_SIGNING_KEY

    return True, WalletDenialReason.NONE


def validate_cryptographic_layer(
    tx: object,
    policy: WalletPolicyConfig,
    classical_verifier: ClassicalVerifier,
    pq_verifier: Optional[PQVerifierProtocol] = None,
    *,
    signing_message_override: Optional[bytes] = None,
    revoked_pubkeys: FrozenSet[str] = frozenset(),
) -> Tuple[bool, WalletDenialReason, Optional[bytes]]:
    """Layer 1: Mandatory syntax, mainnet safety, value conservation, & crypto signatures."""
    if type(tx) is not WalletCandidateTx:
        return False, WalletDenialReason.MALFORMED_CANDIDATE, None
    if tx.network not in policy.allowed_networks:
        return False, WalletDenialReason.MAINNET_FORBIDDEN, None
    if not tx.inputs or not tx.outputs:
        return False, WalletDenialReason.MALFORMED_CANDIDATE, None
    for inp in tx.inputs:
        if (
            type(inp.amount_sats) is not int
            or inp.amount_sats <= 0
            or inp.amount_sats > MAX_SATOSHIS
            or not is_simulated_test_address(inp.address)
        ):
            return (
                False,
                (
                    WalletDenialReason.MAINNET_FORBIDDEN
                    if type(inp.address) is str
                    and inp.address.lower().startswith(("1", "3", "bc1"))
                    else WalletDenialReason.INVALID_AMOUNT_OR_FEE
                ),
                None,
            )
    for out in tx.outputs:
        if (
            type(out.amount_sats) is not int
            or out.amount_sats <= 0
            or out.amount_sats > MAX_SATOSHIS
            or not is_simulated_test_address(out.address)
        ):
            return (
                False,
                (
                    WalletDenialReason.MAINNET_FORBIDDEN
                    if type(out.address) is str
                    and out.address.lower().startswith(("1", "3", "bc1"))
                    else WalletDenialReason.INVALID_AMOUNT_OR_FEE
                ),
                None,
            )
    if (
        type(tx.fee_sats) is not int
        or tx.fee_sats <= 0
        or tx.fee_sats > MAX_SATOSHIS
        or type(tx.tx_vbytes) is not int
        or tx.tx_vbytes <= 0
    ):
        return False, WalletDenialReason.INVALID_AMOUNT_OR_FEE, None

    total_in = sum(inp.amount_sats for inp in tx.inputs)
    total_out = sum(out.amount_sats for out in tx.outputs)
    if total_in != total_out + tx.fee_sats:
        return False, WalletDenialReason.VALUE_CONSERVATION_VIOLATION, None

    key_ok, key_reason = check_enrolled_signing_keys(tx, policy, revoked_pubkeys)
    if not key_ok:
        return False, key_reason, None

    msg = (
        signing_message_override
        if signing_message_override is not None
        else tx.canonical_message_bytes()
    )
    if not classical_verifier.verify(
        msg, tx.classical_pubkey_hex, tx.classical_signature_hex
    ):
        return False, WalletDenialReason.INVALID_CLASSICAL_SIGNATURE, msg

    if policy.require_pq_hybrid:
        if (
            pq_verifier is None
            or not tx.pq_algorithm
            or not tx.pq_pubkey_hex
            or not tx.pq_signature_hex
            or not pq_verifier.verify(
                tx.pq_algorithm, msg, tx.pq_pubkey_hex, tx.pq_signature_hex
            )
        ):
            return False, WalletDenialReason.INVALID_PQ_SIGNATURE, msg

    return True, WalletDenialReason.NONE, msg


def validate_operational_layer(
    tx: WalletCandidateTx,
    intent: IntentRecord,
    policy: WalletPolicyConfig,
    ledger: WalletLedgerState,
) -> Tuple[bool, WalletDenialReason, WalletStateVector]:
    """Layer 2: Deterministic policy enforcement + trusted 8D state extraction."""
    # Extract verified metrics independently (NEVER trusting tx.untrusted_metadata)
    non_change_outs = [o for o in tx.outputs if not o.is_change]
    change_outs = [o for o in tx.outputs if o.is_change]
    spend_sats = sum(o.amount_sats for o in non_change_outs)
    fee_rate = tx.fee_sats / tx.tx_vbytes

    # Compute verified 8D feature vector regardless of pass/fail for auditability
    c_val = 0.0 if tx.pq_signature_hex else 0.20
    exposed_count = sum(
        1
        for inp in tx.inputs
        if inp.already_exposed_on_chain
        or inp.pubkey_hex.lower() in ledger.exposed_pubkeys
        or inp.script_type in QUANTUM_EXPOSED_SCRIPTS
    )
    q_val = min(1.0, 0.45 * exposed_count + (0.05 if not tx.pq_signature_hex else 0.0))
    i_val = _clamp_norm(
        (spend_sats - intent.expected_spend_sats) / max(1, intent.expected_spend_sats)
    )
    p_val = _clamp_norm(
        (ledger.rolling_spent_sats + spend_sats)
        / max(1, policy.daily_velocity_limit_sats)
    )
    t_val = _clamp_norm(
        (fee_rate - policy.nominal_fee_rate_baseline_sat_vb)
        / max(1.0, policy.max_fee_rate_sat_vb)
    )
    e_val = 0.0 if intent.environment_attested_clean else 1.0
    age_ms = intent.current_time_ms - tx.created_at_ms
    r_val = _clamp_norm(age_ms / max(1, policy.max_age_ms))
    h_val = _clamp_norm(
        (spend_sats - policy.nominal_spend_baseline_sats)
        / max(1, policy.max_spend_sats)
    )
    norm_vec = (c_val, q_val, i_val, p_val, t_val, e_val, r_val, h_val)
    tick_vec = tuple(_to_tick(v) for v in norm_vec)
    provenance = (
        FeatureProvenance.VERIFIED_LAYER1_CRYPTO,
        FeatureProvenance.VERIFIED_LAYER2_LEDGER,
        FeatureProvenance.VERIFIED_LAYER2_LEDGER,
        FeatureProvenance.VERIFIED_LAYER2_LEDGER,
        FeatureProvenance.VERIFIED_LAYER1_CRYPTO,
        FeatureProvenance.VERIFIED_LOCAL_ENCLAVE,
        FeatureProvenance.VERIFIED_LAYER2_LEDGER,
        FeatureProvenance.VERIFIED_LAYER2_LEDGER,
    )
    state_vec = WalletStateVector(norm_vec, tick_vec, provenance)  # type: ignore[arg-type]

    # Deterministic policy checks
    if not intent.environment_attested_clean:
        return False, WalletDenialReason.ENVIRONMENT_COMPROMISED, state_vec
    if tx.policy_version_claimed < policy.min_policy_version:
        return False, WalletDenialReason.DOWNGRADE_ATTEMPT, state_vec
    if (
        tx.request_id in ledger.seen_request_ids
        or tx.nonce <= ledger.last_nonce
        or age_ms < 0
        or age_ms > policy.max_age_ms
    ):
        return False, WalletDenialReason.REPLAY_OR_STALE_STATE, state_vec
    if tx.request_id != intent.request_id:
        return False, WalletDenialReason.INTENT_MISMATCH, state_vec
    if policy.require_bound_inputs and (
        type(intent.expected_inputs_digest) is not str
        or not intent.expected_inputs_digest.strip()
    ):
        return False, WalletDenialReason.INTENT_MISMATCH, state_vec
    if intent.expected_inputs_digest is not None:
        actual_inputs_digest = compute_inputs_commitment_hex(tx.inputs)
        if not hmac.compare_digest(
            actual_inputs_digest, intent.expected_inputs_digest.strip().lower()
        ):
            return False, WalletDenialReason.INTENT_MISMATCH, state_vec
    if intent.expected_outputs_digest is not None:
        actual_outputs_digest = compute_outputs_commitment_hex(tx.outputs)
        if not hmac.compare_digest(
            actual_outputs_digest, intent.expected_outputs_digest.strip().lower()
        ):
            return False, WalletDenialReason.INTENT_MISMATCH, state_vec
    if (
        len(non_change_outs) != 1
        or non_change_outs[0].address != intent.expected_recipient_address
        or spend_sats != intent.expected_spend_sats
        or any(ch.address not in intent.owned_change_addresses for ch in change_outs)
        or tx.fee_sats > intent.max_fee_sats
        or tx.fee_sats > policy.max_fee_sats
        or fee_rate > policy.max_fee_rate_sat_vb
    ):
        return False, WalletDenialReason.INTENT_MISMATCH, state_vec
    if (
        intent.obtained_quorum_approvals < intent.required_quorum_approvals
        or spend_sats > policy.max_spend_sats
        or ledger.rolling_spent_sats + spend_sats > policy.daily_velocity_limit_sats
    ):
        return False, WalletDenialReason.AUTHORITY_OR_VELOCITY_EXCEEDED, state_vec
    if policy.forbid_address_reuse:
        for inp in tx.inputs:
            if (
                inp.already_exposed_on_chain
                or inp.pubkey_hex.lower() in ledger.exposed_pubkeys
                or inp.address in ledger.used_addresses
            ):
                return False, WalletDenialReason.UNSAFE_ADDRESS_REUSE, state_vec
        for ch in change_outs:
            if ch.address in ledger.used_addresses:
                return False, WalletDenialReason.UNSAFE_ADDRESS_REUSE, state_vec
    if policy.forbid_quantum_exposed_scripts:
        for inp in tx.inputs:
            if inp.script_type in QUANTUM_EXPOSED_SCRIPTS:
                return (
                    False,
                    WalletDenialReason.QUANTUM_EXPOSED_SCRIPT_FORBIDDEN,
                    state_vec,
                )

    return True, WalletDenialReason.NONE, state_vec


class WalletGovernancePipeline:
    """5-layer strict deny-overrides experimental wallet governance coordinator."""

    def __init__(
        self,
        policy: WalletPolicyConfig,
        ledger: WalletLedgerState,
        containment: IndependentContainmentGuard,
        classical_verifier: ClassicalVerifier,
        geometric_observer: Optional[GeometricWalletObserver] = None,
        pq_verifier: Optional[PQVerifierProtocol] = None,
    ) -> None:
        self.policy = policy
        self.ledger = ledger
        self.containment = containment
        self.classical_verifier = classical_verifier
        self.geometric_observer = geometric_observer or GeometricWalletObserver()
        self.pq_verifier = pq_verifier

    def evaluate(
        self,
        tx: WalletCandidateTx,
        intent: IntentRecord,
        *,
        signing_message_override: Optional[bytes] = None,
        revoked_pubkeys: FrozenSet[str] = frozenset(),
    ) -> WalletGovernanceDecision:
        # Layer 4 pre-check: K=1 => E=0 unconditionally
        if self.containment.active:
            return WalletGovernanceDecision(
                outcome=WalletExecutionOutcome.CONTAINED,
                reason=WalletDenialReason.CONTAINMENT_ACTIVE,
                execution_authorized=False,
                layer1_crypto_valid=False,
                layer2_operational_valid=False,
                layer3_geometric_admissible=None,
                layer4_containment_active=True,
                state_vector=None,
                tx_commitment_hex=None,
                zonotope_gauge=None,
                sqrt2_margin_ticks=None,
            )

        # Layer 1: Mandatory cryptographic validation
        c_ok, c_reason, msg = validate_cryptographic_layer(
            tx,
            self.policy,
            self.classical_verifier,
            self.pq_verifier,
            signing_message_override=signing_message_override,
            revoked_pubkeys=revoked_pubkeys,
        )
        msg_hex = msg.hex() if msg is not None else None
        if not c_ok:
            self.containment.note_rejection(c_reason)
            return WalletGovernanceDecision(
                outcome=(
                    WalletExecutionOutcome.INVALID_REQUEST
                    if c_reason is WalletDenialReason.MALFORMED_CANDIDATE
                    else WalletExecutionOutcome.REJECTED_CRYPTO
                ),
                reason=c_reason,
                execution_authorized=False,
                layer1_crypto_valid=False,
                layer2_operational_valid=False,
                layer3_geometric_admissible=None,
                layer4_containment_active=self.containment.active,
                state_vector=None,
                tx_commitment_hex=msg_hex,
                zonotope_gauge=None,
                sqrt2_margin_ticks=None,
            )

        # Layer 2: Deterministic operational governance
        op_ok, op_reason, state_vec = validate_operational_layer(
            tx, intent, self.policy, self.ledger
        )
        if not op_ok:
            self.containment.note_rejection(op_reason)
            return WalletGovernanceDecision(
                outcome=WalletExecutionOutcome.REJECTED_POLICY,
                reason=op_reason,
                execution_authorized=False,
                layer1_crypto_valid=True,
                layer2_operational_valid=False,
                layer3_geometric_admissible=None,
                layer4_containment_active=self.containment.active,
                state_vector=state_vec,
                tx_commitment_hex=msg_hex,
                zonotope_gauge=None,
                sqrt2_margin_ticks=None,
            )

        # Layer 3: Experimental geometric governance (advisory or veto, never overrides L1/L2/L4)
        geo_ok: Optional[bool]
        gauge5: Optional[float]
        margin8: Optional[int]
        if self.policy.allow_geometric_veto:
            geo_ok, gauge5, margin8 = self.geometric_observer.evaluate(state_vec)
            if not geo_ok:
                self.containment.note_rejection(
                    WalletDenialReason.GEOMETRIC_WINDOW_OUTSIDE
                )
                return WalletGovernanceDecision(
                    outcome=WalletExecutionOutcome.REJECTED_GEOMETRIC,
                    reason=WalletDenialReason.GEOMETRIC_WINDOW_OUTSIDE,
                    execution_authorized=False,
                    layer1_crypto_valid=True,
                    layer2_operational_valid=True,
                    layer3_geometric_admissible=False,
                    layer4_containment_active=self.containment.active,
                    state_vector=state_vec,
                    tx_commitment_hex=msg_hex,
                    zonotope_gauge=gauge5,
                    sqrt2_margin_ticks=margin8,
                )
        else:
            try:
                raw_geo_ok, raw_gauge5, raw_margin8 = self.geometric_observer.evaluate(
                    state_vec
                )
                if type(raw_geo_ok) is not bool:
                    raise TypeError("advisory geometric_admissible must be bool")
                geo_ok = raw_geo_ok
                gauge5 = float(raw_gauge5)
                margin8 = int(raw_margin8)
            except Exception:
                geo_ok, gauge5, margin8 = None, None, None

        # Layer 4 post-check before Layer 5 simulated authorization
        if self.containment.active:
            return WalletGovernanceDecision(
                outcome=WalletExecutionOutcome.CONTAINED,
                reason=WalletDenialReason.CONTAINMENT_ACTIVE,
                execution_authorized=False,
                layer1_crypto_valid=True,
                layer2_operational_valid=True,
                layer3_geometric_admissible=geo_ok,
                layer4_containment_active=True,
                state_vector=state_vec,
                tx_commitment_hex=msg_hex,
                zonotope_gauge=gauge5,
                sqrt2_margin_ticks=margin8,
            )

        # Layer 5: Simulated execution authorized -> record in independent ledger
        self.ledger.record_authorized(tx)
        self.containment.note_success()
        return WalletGovernanceDecision(
            outcome=WalletExecutionOutcome.AUTHORIZED_SIMULATION,
            reason=WalletDenialReason.NONE,
            execution_authorized=True,
            layer1_crypto_valid=True,
            layer2_operational_valid=True,
            layer3_geometric_admissible=geo_ok,
            layer4_containment_active=False,
            state_vector=state_vec,
            tx_commitment_hex=msg_hex,
            zonotope_gauge=gauge5,
            sqrt2_margin_ticks=margin8,
        )


class BoundedCandidateCoordinator:
    """Generator-validator compatibility invariant: S_authorized subset of S_candidate.

    Allows bounded non-secret candidate regeneration ONLY on REJECTED_GEOMETRIC
    (e.g. selecting different UTXO/fee rate within verified intent bounds).
    NEVER regenerates after Layer 1 crypto failure, Layer 2 policy/auth failure,
    or Layer 4 containment.
    """

    def __init__(self, pipeline: WalletGovernancePipeline) -> None:
        self.pipeline = pipeline

    def process_with_bounded_regen(
        self,
        generator_fn: Callable[[int], WalletCandidateTx],
        intent: IntentRecord,
    ) -> Tuple[WalletGovernanceDecision, int]:
        max_attempts = max(1, self.pipeline.policy.max_regeneration_attempts)
        last_decision: Optional[WalletGovernanceDecision] = None
        for attempt in range(max_attempts):
            candidate = generator_fn(attempt)
            decision = self.pipeline.evaluate(candidate, intent)
            last_decision = decision
            if decision.execution_authorized:
                return decision, attempt + 1
            if decision.outcome is not WalletExecutionOutcome.REJECTED_GEOMETRIC:
                # Non-geometric authorization/crypto/containment failures NEVER regenerate
                return decision, attempt + 1
        assert last_decision is not None
        return last_decision, max_attempts
