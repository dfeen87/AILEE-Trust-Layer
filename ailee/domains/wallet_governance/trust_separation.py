# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Phase 5B Trust Separation: Isolated Asymmetric & M-of-N Quorum Intent Verifiers.

Eliminates shared symmetric HMAC secrets on the wallet host by separating:
  - AsymmetricIntentApprover (isolated off-host signing credentials; Ed25519 or
    secp256k1 private keys NEVER stored in the wallet host / governor)
  - QuorumIntentVerifier (public-key-only M-of-N verifier held inside the governor;
    counts cryptographically distinct registered approvers, rejects Bitcoin
    key-reuse collisions, and resists host-memory verification key leaks).

Uses optional `cryptography` for standards-based Ed25519 / secp256k1 signatures,
preserving zero hard external dependencies for core AILEE imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Sequence, Set, Tuple

from .contracts import (
    IntentRecord,
    NetworkMode,
    TxInputSpec,
    WalletActionKind,
    WalletCandidateTx,
)
from .execution_governor import (
    IntentVerificationOutcome,
    Phase5DenialReason,
    canonical_intent_bytes,
    check_intent_tx_binding,
    is_non_bool_int,
    is_non_empty_str,
    validate_intent_record,
)

PHASE5B_QUORUM_DOMAIN = "ailee-phase5b-quorum-intent/v1"


class UnsupportedIntentCryptoError(RuntimeError):
    """Raised when Ed25519/secp256k1 crypto backend is unavailable."""


class IntentApprovalAlgorithm(str, Enum):
    ED25519 = "Ed25519"
    SECP256K1_ECDSA = "secp256k1-ECDSA-SHA256"


def _normalize_pubkey_hex(
    algorithm: IntentApprovalAlgorithm, pubkey_hex: object
) -> str:
    if type(pubkey_hex) is not str:
        raise ValueError("pubkey_hex must be a hex string")
    clean = pubkey_hex.strip().lower()
    try:
        raw = bytes.fromhex(clean)
    except ValueError as exc:
        raise ValueError("pubkey_hex must be valid hexadecimal") from exc
    if algorithm is IntentApprovalAlgorithm.ED25519:
        if len(raw) != 32:
            raise ValueError("Ed25519 pubkey_hex must be 32 raw bytes (64 hex chars)")
    elif algorithm is IntentApprovalAlgorithm.SECP256K1_ECDSA:
        if len(raw) != 33 or raw[0] not in (0x02, 0x03):
            raise ValueError(
                "secp256k1 pubkey_hex must be a 33-byte compressed point (66 hex chars)"
            )
    else:
        raise ValueError(f"Unsupported IntentApprovalAlgorithm: {algorithm}")
    return clean


@dataclass(frozen=True)
class RegisteredApprover:
    """Public-key descriptor of an isolated out-of-band intent approver."""

    approver_id: str
    algorithm: IntentApprovalAlgorithm
    pubkey_hex: str

    def __post_init__(self) -> None:
        if not is_non_empty_str(self.approver_id):
            raise ValueError("approver_id must be a non-empty string")
        if not isinstance(self.algorithm, IntentApprovalAlgorithm):
            raise ValueError("algorithm must be an IntentApprovalAlgorithm")
        normalized = _normalize_pubkey_hex(self.algorithm, self.pubkey_hex)
        object.__setattr__(self, "approver_id", self.approver_id.strip())
        object.__setattr__(self, "pubkey_hex", normalized)


@dataclass(frozen=True)
class IntentApprovalSignature:
    """Detached asymmetric signature from one isolated intent approver."""

    approver_id: str
    algorithm: IntentApprovalAlgorithm
    pubkey_hex: str
    signature_hex: str


@dataclass(frozen=True)
class QuorumAuthenticatedIntent:
    """Asymmetrically signed M-of-N intent token bound to wallet, action, & window."""

    intent_id: str
    wallet_id: str
    network: NetworkMode
    action_kind: WalletActionKind
    issued_at_ms: int
    expires_at_ms: int
    intent: IntentRecord
    signatures: Tuple[IntentApprovalSignature, ...]


def quorum_intent_commitment_bytes(
    *,
    intent_id: str,
    wallet_id: str,
    network: NetworkMode,
    action_kind: WalletActionKind,
    issued_at_ms: int,
    expires_at_ms: int,
    intent: IntentRecord,
) -> bytes:
    """Build canonical commitment signed independently by external approvers."""
    payload = {
        "intent_id": intent_id,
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
        "environment_attested_clean": intent.environment_attested_clean,
        "current_time_ms": intent.current_time_ms,
    }
    return canonical_intent_bytes(PHASE5B_QUORUM_DOMAIN, payload)


class AsymmetricIntentApprover:
    """Isolated out-of-band intent approver holding private keys off the wallet host."""

    def __init__(
        self,
        *,
        approver_id: str,
        algorithm: IntentApprovalAlgorithm = IntentApprovalAlgorithm.ED25519,
        private_key_obj: object,
        pubkey_hex: str,
    ) -> None:
        if not is_non_empty_str(approver_id):
            raise ValueError("approver_id must be a non-empty string")
        self.approver_id = approver_id.strip()
        self.algorithm = algorithm
        self._priv = private_key_obj
        self.pubkey_hex = _normalize_pubkey_hex(algorithm, pubkey_hex)

    @classmethod
    def generate(
        cls,
        approver_id: str,
        *,
        algorithm: IntentApprovalAlgorithm = IntentApprovalAlgorithm.ED25519,
    ) -> AsymmetricIntentApprover:
        """Generate a fresh isolated Ed25519 or secp256k1 approver keypair."""
        if algorithm is IntentApprovalAlgorithm.ED25519:
            try:
                from cryptography.hazmat.primitives import serialization
                from cryptography.hazmat.primitives.asymmetric import ed25519
            except ImportError as exc:
                raise UnsupportedIntentCryptoError(
                    "cryptography ed25519 support unavailable"
                ) from exc
            priv = ed25519.Ed25519PrivateKey.generate()
            pub_hex = (
                priv.public_key()
                .public_bytes(
                    serialization.Encoding.Raw, serialization.PublicFormat.Raw
                )
                .hex()
            )
            return cls(
                approver_id=approver_id,
                algorithm=algorithm,
                private_key_obj=priv,
                pubkey_hex=pub_hex,
            )

        if algorithm is IntentApprovalAlgorithm.SECP256K1_ECDSA:
            try:
                from cryptography.hazmat.primitives import serialization
                from cryptography.hazmat.primitives.asymmetric import ec
            except ImportError as exc:
                raise UnsupportedIntentCryptoError(
                    "cryptography secp256k1 support unavailable"
                ) from exc
            priv = ec.generate_private_key(ec.SECP256K1())
            pub_hex = (
                priv.public_key()
                .public_bytes(
                    serialization.Encoding.X962,
                    serialization.PublicFormat.CompressedPoint,
                )
                .hex()
            )
            return cls(
                approver_id=approver_id,
                algorithm=algorithm,
                private_key_obj=priv,
                pubkey_hex=pub_hex,
            )

        raise ValueError(f"Unsupported IntentApprovalAlgorithm: {algorithm}")

    def public_descriptor(self) -> RegisteredApprover:
        """Export ONLY public identity/key descriptor for wallet host installation."""
        return RegisteredApprover(
            approver_id=self.approver_id,
            algorithm=self.algorithm,
            pubkey_hex=self.pubkey_hex,
        )

    def sign_commitment(self, commitment: bytes) -> IntentApprovalSignature:
        if type(commitment) is not bytes or len(commitment) == 0:
            raise ValueError("commitment must be non-empty bytes")
        if self.algorithm is IntentApprovalAlgorithm.ED25519:
            sig_bytes = self._priv.sign(commitment)  # type: ignore[attr-defined]
        elif self.algorithm is IntentApprovalAlgorithm.SECP256K1_ECDSA:
            from cryptography.hazmat.primitives import hashes
            from cryptography.hazmat.primitives.asymmetric import ec

            sig_bytes = self._priv.sign(  # type: ignore[attr-defined]
                commitment, ec.ECDSA(hashes.SHA256())
            )
        else:
            raise ValueError(f"Unsupported IntentApprovalAlgorithm: {self.algorithm}")
        return IntentApprovalSignature(
            approver_id=self.approver_id,
            algorithm=self.algorithm,
            pubkey_hex=self.pubkey_hex,
            signature_hex=bytes(sig_bytes).hex(),
        )

    def sign_intent(
        self,
        *,
        intent_id: str,
        wallet_id: str,
        network: NetworkMode,
        action_kind: WalletActionKind,
        issued_at_ms: int,
        expires_at_ms: int,
        intent: IntentRecord,
    ) -> IntentApprovalSignature:
        commitment = quorum_intent_commitment_bytes(
            intent_id=intent_id,
            wallet_id=wallet_id,
            network=network,
            action_kind=action_kind,
            issued_at_ms=issued_at_ms,
            expires_at_ms=expires_at_ms,
            intent=intent,
        )
        return self.sign_commitment(commitment)


def assemble_quorum_intent(
    *,
    intent_id: str,
    wallet_id: str,
    intent: IntentRecord,
    approvers: Sequence[AsymmetricIntentApprover],
    network: NetworkMode = NetworkMode.REGTEST,
    action_kind: WalletActionKind = WalletActionKind.SPEND,
    issued_at_ms: Optional[int] = None,
    expires_at_ms: Optional[int] = None,
) -> QuorumAuthenticatedIntent:
    """Assemble an M-of-N QuorumAuthenticatedIntent signed by isolated approvers."""
    if not is_non_empty_str(intent_id) or not is_non_empty_str(wallet_id):
        raise ValueError("intent_id and wallet_id must be non-empty strings")
    if not isinstance(network, NetworkMode) or not isinstance(
        action_kind, WalletActionKind
    ):
        raise ValueError("invalid network or action_kind")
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

    commitment = quorum_intent_commitment_bytes(
        intent_id=intent_id,
        wallet_id=wallet_id,
        network=network,
        action_kind=action_kind,
        issued_at_ms=eff_issued,
        expires_at_ms=eff_expires,
        intent=intent,
    )
    sigs = tuple(app.sign_commitment(commitment) for app in approvers)
    return QuorumAuthenticatedIntent(
        intent_id=intent_id,
        wallet_id=wallet_id,
        network=network,
        action_kind=action_kind,
        issued_at_ms=eff_issued,
        expires_at_ms=eff_expires,
        intent=intent,
        signatures=sigs,
    )


def _verify_asymmetric_signature(
    algorithm: IntentApprovalAlgorithm,
    pubkey_hex: str,
    commitment: bytes,
    signature_hex: str,
) -> bool:
    try:
        pub_bytes = bytes.fromhex(pubkey_hex)
        sig_bytes = bytes.fromhex(signature_hex)
    except ValueError:
        return False

    if algorithm is IntentApprovalAlgorithm.ED25519:
        try:
            from cryptography.hazmat.primitives.asymmetric import ed25519
        except ImportError:
            return False
        try:
            pub = ed25519.Ed25519PublicKey.from_public_bytes(pub_bytes)
            pub.verify(sig_bytes, commitment)
            return True
        except Exception:
            return False

    if algorithm is IntentApprovalAlgorithm.SECP256K1_ECDSA:
        try:
            from cryptography.hazmat.primitives import hashes
            from cryptography.hazmat.primitives.asymmetric import ec
        except ImportError:
            return False
        try:
            pub_ec = ec.EllipticCurvePublicKey.from_encoded_point(
                ec.SECP256K1(), pub_bytes
            )
            pub_ec.verify(sig_bytes, commitment, ec.ECDSA(hashes.SHA256()))
            return True
        except Exception:
            return False

    return False


def _collect_tx_bitcoin_pubkeys(tx: object) -> Set[str]:
    if not isinstance(tx, WalletCandidateTx) or type(tx) is not WalletCandidateTx:
        return set()
    keys: Set[str] = set()
    if type(tx.classical_pubkey_hex) is str and tx.classical_pubkey_hex:
        keys.add(tx.classical_pubkey_hex.lower())
    if type(tx.pq_pubkey_hex) is str and tx.pq_pubkey_hex:
        keys.add(tx.pq_pubkey_hex.lower())
    if type(tx.inputs) is tuple:
        for inp in tx.inputs:
            if isinstance(inp, TxInputSpec) and type(inp.pubkey_hex) is str:
                keys.add(inp.pubkey_hex.lower())
    return keys


class QuorumIntentVerifier:
    """Public-key-only M-of-N intent verifier holding ZERO private signing keys."""

    def __init__(
        self,
        registered_approvers: Sequence[RegisteredApprover],
        *,
        min_quorum: int = 1,
        verifier_id: str = "ailee-quorum-intent-verifier/v1",
    ) -> None:
        if not registered_approvers:
            raise ValueError("registered_approvers must be non-empty")
        if not is_non_bool_int(min_quorum) or min_quorum < 1:
            raise ValueError("min_quorum must be an integer >= 1")
        if min_quorum > len(registered_approvers):
            raise ValueError("min_quorum cannot exceed len(registered_approvers)")
        if not is_non_empty_str(verifier_id):
            raise ValueError("verifier_id must be a non-empty string")

        by_id: Dict[str, RegisteredApprover] = {}
        seen_pubkeys: Set[str] = set()
        for app in registered_approvers:
            if not isinstance(app, RegisteredApprover):
                raise TypeError(
                    "registered_approvers must hold RegisteredApprover items"
                )
            if app.approver_id in by_id:
                raise ValueError(f"Duplicate approver_id: {app.approver_id}")
            if app.pubkey_hex in seen_pubkeys:
                raise ValueError(f"Duplicate approver pubkey_hex: {app.pubkey_hex}")
            by_id[app.approver_id] = app
            seen_pubkeys.add(app.pubkey_hex)

        self._approvers = by_id
        self._registered_pubkeys = frozenset(seen_pubkeys)
        self.min_quorum = min_quorum
        self.issuer_id = verifier_id.strip()

    @property
    def registered_approver_ids(self) -> Tuple[str, ...]:
        return tuple(self._approvers.keys())

    @property
    def registered_pubkeys(self) -> Tuple[str, ...]:
        return tuple(self._registered_pubkeys)

    def _invalid(
        self,
        reason: Phase5DenialReason,
        *,
        trigger_containment: bool = False,
        authenticated: bool = False,
        token: Optional[QuorumAuthenticatedIntent] = None,
    ) -> IntentVerificationOutcome:
        return IntentVerificationOutcome(
            verified=False,
            reason=reason,
            trigger_containment=trigger_containment,
            authenticated=authenticated,
            intent_id=token.intent_id if token is not None else None,
            issued_at_ms=token.issued_at_ms if token is not None else None,
            expires_at_ms=token.expires_at_ms if token is not None else None,
            intent=token.intent if token is not None else None,
        )

    def verify_submission(
        self,
        auth_intent: object,
        tx: object,
        wallet_id: str,
    ) -> IntentVerificationOutcome:
        """Verify M-of-N distinct asymmetric approvers, key separation, & tx binding."""
        if auth_intent is None:
            return self._invalid(Phase5DenialReason.MISSING_AUTHENTICATED_INTENT)
        if (
            not isinstance(auth_intent, QuorumAuthenticatedIntent)
            or type(auth_intent) is not QuorumAuthenticatedIntent
        ):
            return self._invalid(
                Phase5DenialReason.INVALID_INTENT_AUTH, trigger_containment=True
            )
        if (
            not is_non_empty_str(auth_intent.intent_id)
            or not is_non_empty_str(auth_intent.wallet_id)
            or not isinstance(auth_intent.network, NetworkMode)
            or not isinstance(auth_intent.action_kind, WalletActionKind)
            or not is_non_bool_int(auth_intent.issued_at_ms)
            or auth_intent.issued_at_ms < 0
            or not is_non_bool_int(auth_intent.expires_at_ms)
            or auth_intent.expires_at_ms < auth_intent.issued_at_ms
            or not validate_intent_record(auth_intent.intent)
            or type(auth_intent.signatures) is not tuple
        ):
            return self._invalid(
                Phase5DenialReason.INVALID_INTENT_AUTH, trigger_containment=True
            )

        # Enforce cryptographic key separation: intent approvers cannot collide with tx Bitcoin keys
        tx_keys = _collect_tx_bitcoin_pubkeys(tx)
        if tx_keys & self._registered_pubkeys:
            return self._invalid(
                Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT,
                trigger_containment=True,
            )

        commitment = quorum_intent_commitment_bytes(
            intent_id=auth_intent.intent_id,
            wallet_id=auth_intent.wallet_id,
            network=auth_intent.network,
            action_kind=auth_intent.action_kind,
            issued_at_ms=auth_intent.issued_at_ms,
            expires_at_ms=auth_intent.expires_at_ms,
            intent=auth_intent.intent,
        )

        valid_approver_ids: Set[str] = set()
        valid_pubkeys: Set[str] = set()
        for sig in auth_intent.signatures:
            if (
                not isinstance(sig, IntentApprovalSignature)
                or type(sig) is not IntentApprovalSignature
                or not is_non_empty_str(sig.approver_id)
                or not isinstance(sig.algorithm, IntentApprovalAlgorithm)
                or type(sig.pubkey_hex) is not str
                or type(sig.signature_hex) is not str
            ):
                return self._invalid(
                    Phase5DenialReason.INVALID_INTENT_AUTH, trigger_containment=True
                )
            sig_pub = sig.pubkey_hex.strip().lower()
            if sig_pub in tx_keys:
                return self._invalid(
                    Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT,
                    trigger_containment=True,
                )
            reg = self._approvers.get(sig.approver_id.strip())
            if (
                reg is None
                or reg.algorithm is not sig.algorithm
                or reg.pubkey_hex != sig_pub
            ):
                return self._invalid(
                    Phase5DenialReason.INVALID_INTENT_AUTH, trigger_containment=True
                )
            if not _verify_asymmetric_signature(
                reg.algorithm, reg.pubkey_hex, commitment, sig.signature_hex
            ):
                return self._invalid(
                    Phase5DenialReason.INVALID_INTENT_AUTH, trigger_containment=True
                )
            # Duplicate signatures from same approver/pubkey count at most once
            if reg.approver_id not in valid_approver_ids and reg.pubkey_hex not in (
                valid_pubkeys
            ):
                valid_approver_ids.add(reg.approver_id)
                valid_pubkeys.add(reg.pubkey_hex)

        eff_required = max(
            self.min_quorum, auth_intent.intent.required_quorum_approvals
        )
        if not auth_intent.signatures:
            return self._invalid(Phase5DenialReason.INTENT_QUORUM_INSUFFICIENT)
        if len(valid_approver_ids) < eff_required:
            return self._invalid(
                Phase5DenialReason.INTENT_QUORUM_INSUFFICIENT,
                authenticated=True,
                token=auth_intent,
            )

        bind_ok, bind_reason = check_intent_tx_binding(
            tx=tx,
            intent=auth_intent.intent,
            expected_wallet_id=wallet_id,
            token_wallet_id=auth_intent.wallet_id,
            token_network=auth_intent.network,
            token_action_kind=auth_intent.action_kind,
        )
        if not bind_ok:
            return self._invalid(
                bind_reason,
                authenticated=True,
                token=auth_intent,
            )

        return IntentVerificationOutcome(
            verified=True,
            reason=Phase5DenialReason.NONE,
            trigger_containment=False,
            authenticated=True,
            intent_id=auth_intent.intent_id,
            issued_at_ms=auth_intent.issued_at_ms,
            expires_at_ms=auth_intent.expires_at_ms,
            intent=auth_intent.intent,
            verified_quorum_count=len(valid_approver_ids),
        )
