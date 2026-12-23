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

from dataclasses import dataclass, field
from enum import Enum
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .contracts import (
    IntentRecord,
    NetworkMode,
    TxInputSpec,
    WalletActionKind,
    WalletCandidateTx,
    WalletPolicyConfig,
    canonical_fingerprint,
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
from .persistence import policy_from_snapshot, policy_to_snapshot
from .pqc_hybrid import (
    MAX_PQ_PUBKEY_BYTES,
    PQKeyPair,
    PQSignatureAlgorithm,
    StandardsPQVerifier,
    UnsupportedPQCBackendError,
    _find_pqc_openssl,
    expected_mldsa_pubkey_bytes,
)

PHASE5B_QUORUM_DOMAIN = "ailee-phase5b-quorum-intent/v1"
PHASE5C_RECOVERY_DOMAIN = "ailee-phase5c-quorum-recovery/v1"
PHASE5C_POLICY_DOMAIN = "ailee-phase5c-policy-transition/v1"
PHASE6_POLICY_COAUTH_DOMAIN = "ailee-phase6-policy-coauth/v1"
PHASE6_REMEDIATION_COAUTH_DOMAIN = "ailee-phase6-remediation-coauth/v1"
ED25519_SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")


def _find_ed25519_openssl() -> Optional[str]:
    pqc_ssl = _find_pqc_openssl()
    if pqc_ssl is not None:
        return pqc_ssl
    which_ssl = shutil.which("openssl")
    if which_ssl and Path(which_ssl).is_absolute():
        return which_ssl
    return None


class _OpenSSLEd25519PrivateKey:
    def __init__(self, openssl_bin: str, priv_pem: bytes) -> None:
        self._openssl_bin = openssl_bin
        self._priv_pem = priv_pem

    def sign(self, message: bytes) -> bytes:
        with tempfile.TemporaryDirectory() as tmp:
            priv_p = Path(tmp) / "ed_priv.pem"
            msg_p = Path(tmp) / "ed_msg.bin"
            sig_p = Path(tmp) / "ed_sig.bin"
            priv_p.write_bytes(self._priv_pem)
            msg_p.write_bytes(message)
            subprocess.run(
                [
                    self._openssl_bin,
                    "pkeyutl",
                    "-sign",
                    "-rawin",
                    "-inkey",
                    str(priv_p),
                    "-in",
                    str(msg_p),
                    "-out",
                    str(sig_p),
                ],
                check=True,
                capture_output=True,
            )
            return sig_p.read_bytes()


class _EcdsaSecp256k1PrivateKey:
    def __init__(self, signing_key: Any) -> None:
        self._signing_key = signing_key

    def sign_der_sha256(self, message: bytes) -> bytes:
        import ecdsa  # type: ignore[import-untyped]

        return bytes(
            self._signing_key.sign_deterministic(
                message,
                hashfunc=hashlib.sha256,
                sigencode=ecdsa.util.sigencode_der,
            )
        )


class UnsupportedIntentCryptoError(RuntimeError):
    """Raised when Ed25519/secp256k1/PQC crypto backend is unavailable."""


class IntentApprovalAlgorithm(str, Enum):
    ED25519 = "Ed25519"
    SECP256K1_ECDSA = "secp256k1-ECDSA-SHA256"
    ML_DSA_44 = "ML-DSA-44"
    ML_DSA_65 = "ML-DSA-65"
    ML_DSA_87 = "ML-DSA-87"
    SLH_DSA_SHA2_128S = "SLH-DSA-SHA2-128s"
    SLH_DSA_SHA2_128F = "SLH-DSA-SHA2-128f"


CLASSICAL_INTENT_ALGORITHMS = frozenset(
    {
        IntentApprovalAlgorithm.ED25519,
        IntentApprovalAlgorithm.SECP256K1_ECDSA,
    }
)

POST_QUANTUM_INTENT_ALGORITHMS = frozenset(
    {
        IntentApprovalAlgorithm.ML_DSA_44,
        IntentApprovalAlgorithm.ML_DSA_65,
        IntentApprovalAlgorithm.ML_DSA_87,
        IntentApprovalAlgorithm.SLH_DSA_SHA2_128S,
        IntentApprovalAlgorithm.SLH_DSA_SHA2_128F,
    }
)


def is_pq_intent_algorithm(algorithm: IntentApprovalAlgorithm) -> bool:
    """Return True if algorithm is a standardized post-quantum intent scheme."""
    return algorithm in POST_QUANTUM_INTENT_ALGORITHMS


_SHARED_PQ_VERIFIER = StandardsPQVerifier()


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
    elif algorithm in (
        IntentApprovalAlgorithm.ML_DSA_44,
        IntentApprovalAlgorithm.ML_DSA_65,
        IntentApprovalAlgorithm.ML_DSA_87,
    ):
        exp_len = expected_mldsa_pubkey_bytes(PQSignatureAlgorithm(algorithm.value))
        if exp_len is None or len(raw) != exp_len:
            raise ValueError(f"{algorithm.value} pubkey_hex must be {exp_len} raw bytes")
    elif algorithm in (
        IntentApprovalAlgorithm.SLH_DSA_SHA2_128S,
        IntentApprovalAlgorithm.SLH_DSA_SHA2_128F,
    ):
        if not raw or len(raw) > MAX_PQ_PUBKEY_BYTES:
            raise ValueError(f"{algorithm.value} pubkey_hex size out of bounds")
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
    policy_epoch: Optional[int] = None


def quorum_intent_commitment_bytes(
    *,
    intent_id: str,
    wallet_id: str,
    network: NetworkMode,
    action_kind: WalletActionKind,
    issued_at_ms: int,
    expires_at_ms: int,
    intent: IntentRecord,
    policy_epoch: Optional[int] = None,
) -> bytes:
    """Build canonical commitment signed independently by external approvers."""
    payload: Dict[str, Any] = {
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
    if intent.expected_inputs_digest is not None:
        payload["expected_inputs_digest"] = intent.expected_inputs_digest.strip().lower()
    if intent.expected_outputs_digest is not None:
        payload["expected_outputs_digest"] = intent.expected_outputs_digest.strip().lower()
    if policy_epoch is not None:
        payload["policy_epoch"] = policy_epoch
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
                ssl_bin = _find_ed25519_openssl()
                if ssl_bin is None:
                    raise UnsupportedIntentCryptoError(
                        "cryptography ed25519 support unavailable and openssl not found"
                    ) from exc
                with tempfile.TemporaryDirectory() as tmp:
                    priv_p = Path(tmp) / "ed_priv.pem"
                    pub_der_p = Path(tmp) / "ed_pub.der"
                    subprocess.run(
                        [ssl_bin, "genpkey", "-algorithm", "ED25519", "-out", str(priv_p)],
                        check=True,
                        capture_output=True,
                    )
                    subprocess.run(
                        [
                            ssl_bin,
                            "pkey",
                            "-in",
                            str(priv_p),
                            "-pubout",
                            "-outform",
                            "DER",
                            "-out",
                            str(pub_der_p),
                        ],
                        check=True,
                        capture_output=True,
                    )
                    der = pub_der_p.read_bytes()
                    if not der.startswith(ED25519_SPKI_PREFIX) or len(der) != 44:
                        raise UnsupportedIntentCryptoError(
                            "Unexpected Ed25519 SPKI DER layout"
                        )
                    priv_pem = priv_p.read_bytes()
                return cls(
                    approver_id=approver_id,
                    algorithm=algorithm,
                    private_key_obj=_OpenSSLEd25519PrivateKey(ssl_bin, priv_pem),
                    pubkey_hex=der[len(ED25519_SPKI_PREFIX) :].hex(),
                )
            priv_ed: Any = ed25519.Ed25519PrivateKey.generate()
            pub_hex = (
                priv_ed.public_key()
                .public_bytes(
                    serialization.Encoding.Raw, serialization.PublicFormat.Raw
                )
                .hex()
            )
            return cls(
                approver_id=approver_id,
                algorithm=algorithm,
                private_key_obj=priv_ed,
                pubkey_hex=pub_hex,
            )

        if algorithm is IntentApprovalAlgorithm.SECP256K1_ECDSA:
            try:
                from cryptography.hazmat.primitives import serialization
                from cryptography.hazmat.primitives.asymmetric import ec
            except ImportError:
                try:
                    import ecdsa  # type: ignore[import-untyped]
                except ImportError as exc2:
                    raise UnsupportedIntentCryptoError(
                        "cryptography and ecdsa secp256k1 support unavailable"
                    ) from exc2
                sk = ecdsa.SigningKey.generate(curve=ecdsa.SECP256k1)
                pub_hex = sk.verifying_key.to_string("compressed").hex()
                return cls(
                    approver_id=approver_id,
                    algorithm=algorithm,
                    private_key_obj=_EcdsaSecp256k1PrivateKey(sk),
                    pubkey_hex=pub_hex,
                )
            priv_ec: Any = ec.generate_private_key(ec.SECP256K1())
            pub_hex = (
                priv_ec.public_key()
                .public_bytes(
                    serialization.Encoding.X962,
                    serialization.PublicFormat.CompressedPoint,
                )
                .hex()
            )
            return cls(
                approver_id=approver_id,
                algorithm=algorithm,
                private_key_obj=priv_ec,
                pubkey_hex=pub_hex,
            )

        if algorithm in POST_QUANTUM_INTENT_ALGORITHMS:
            try:
                pq_kp = PQKeyPair(PQSignatureAlgorithm(algorithm.value))
            except UnsupportedPQCBackendError as exc:
                raise UnsupportedIntentCryptoError(str(exc)) from exc
            return cls(
                approver_id=approver_id,
                algorithm=algorithm,
                private_key_obj=pq_kp,
                pubkey_hex=pq_kp.public_key_bytes.hex(),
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
            if isinstance(self._priv, _EcdsaSecp256k1PrivateKey):
                sig_bytes = self._priv.sign_der_sha256(commitment)
            else:
                from cryptography.hazmat.primitives import hashes
                from cryptography.hazmat.primitives.asymmetric import ec

                sig_bytes = self._priv.sign(  # type: ignore[attr-defined]
                    commitment, ec.ECDSA(hashes.SHA256())
                )
        elif self.algorithm in POST_QUANTUM_INTENT_ALGORITHMS:
            sig_bytes = self._priv.sign(commitment)  # type: ignore[attr-defined]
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
        policy_epoch: Optional[int] = None,
    ) -> IntentApprovalSignature:
        commitment = quorum_intent_commitment_bytes(
            intent_id=intent_id,
            wallet_id=wallet_id,
            network=network,
            action_kind=action_kind,
            issued_at_ms=issued_at_ms,
            expires_at_ms=expires_at_ms,
            intent=intent,
            policy_epoch=policy_epoch,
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
    policy_epoch: Optional[int] = None,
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
    if policy_epoch is not None and (
        not is_non_bool_int(policy_epoch) or policy_epoch < 1
    ):
        raise ValueError("policy_epoch must be a positive integer when provided")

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
        policy_epoch=policy_epoch,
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
        policy_epoch=policy_epoch,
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
        if len(pub_bytes) != 32:
            return False
        try:
            from cryptography.hazmat.primitives.asymmetric import ed25519

            pub = ed25519.Ed25519PublicKey.from_public_bytes(pub_bytes)
            pub.verify(sig_bytes, commitment)
            return True
        except ImportError:
            ssl_bin = _find_ed25519_openssl()
            if ssl_bin is None:
                return False
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    pub_p = Path(tmp) / "ed_pub.der"
                    msg_p = Path(tmp) / "ed_msg.bin"
                    sig_p = Path(tmp) / "ed_sig.bin"
                    pub_p.write_bytes(ED25519_SPKI_PREFIX + pub_bytes)
                    msg_p.write_bytes(commitment)
                    sig_p.write_bytes(sig_bytes)
                    proc = subprocess.run(
                        [
                            ssl_bin,
                            "pkeyutl",
                            "-verify",
                            "-pubin",
                            "-keyform",
                            "DER",
                            "-rawin",
                            "-inkey",
                            str(pub_p),
                            "-in",
                            str(msg_p),
                            "-sigfile",
                            str(sig_p),
                        ],
                        capture_output=True,
                        timeout=5,
                    )
                    return proc.returncode == 0
            except Exception:
                return False
        except Exception:
            return False

    if algorithm is IntentApprovalAlgorithm.SECP256K1_ECDSA:
        if len(pub_bytes) != 33 or pub_bytes[0] not in (0x02, 0x03):
            return False
        try:
            from cryptography.hazmat.primitives import hashes
            from cryptography.hazmat.primitives.asymmetric import ec

            pub_ec = ec.EllipticCurvePublicKey.from_encoded_point(
                ec.SECP256K1(), pub_bytes
            )
            pub_ec.verify(sig_bytes, commitment, ec.ECDSA(hashes.SHA256()))
            return True
        except ImportError:
            try:
                import ecdsa  # type: ignore[import-untyped]

                vk = ecdsa.VerifyingKey.from_string(
                    pub_bytes, curve=ecdsa.SECP256k1
                )
                return bool(
                    vk.verify(
                        sig_bytes,
                        commitment,
                        hashfunc=hashlib.sha256,
                        sigdecode=ecdsa.util.sigdecode_der,
                    )
                )
            except Exception:
                return False
        except Exception:
            return False

    if algorithm in POST_QUANTUM_INTENT_ALGORITHMS:
        return _SHARED_PQ_VERIFIER.verify(
            algorithm.value, commitment, pubkey_hex, signature_hex
        )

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


@dataclass(frozen=True)
class _SignatureBatchOutcome:
    ok: bool
    reason: Phase5DenialReason
    trigger_containment: bool
    authenticated: bool
    valid_approver_ids: Tuple[str, ...]
    detail: str = ""


def _validate_approver_registry(
    registered_approvers: Sequence[RegisteredApprover],
    min_quorum: int,
    *,
    label: str = "approver",
) -> Tuple[Dict[str, RegisteredApprover], FrozenSet[str]]:
    if not registered_approvers:
        raise ValueError(f"registered_{label}s must be non-empty")
    if not is_non_bool_int(min_quorum) or min_quorum < 1:
        raise ValueError("min_quorum must be an integer >= 1")
    if min_quorum > len(registered_approvers):
        raise ValueError(f"min_quorum cannot exceed len(registered_{label}s)")

    by_id: Dict[str, RegisteredApprover] = {}
    seen_pubkeys: Set[str] = set()
    for app in registered_approvers:
        if not isinstance(app, RegisteredApprover):
            raise TypeError(f"registered_{label}s must hold RegisteredApprover items")
        if app.approver_id in by_id:
            raise ValueError(f"Duplicate approver_id: {app.approver_id}")
        if app.pubkey_hex in seen_pubkeys:
            raise ValueError(f"Duplicate approver pubkey_hex: {app.pubkey_hex}")
        by_id[app.approver_id] = app
        seen_pubkeys.add(app.pubkey_hex)
    return by_id, frozenset(seen_pubkeys)


def _normalize_revoked_sets(
    revoked_ids: Sequence[str],
    revoked_pubkeys: Sequence[str],
    disallowed_pubkeys: Sequence[str],
) -> Tuple[FrozenSet[str], FrozenSet[str], FrozenSet[str]]:
    r_ids = frozenset(s.strip() for s in revoked_ids if type(s) is str and s.strip())
    r_pks = frozenset(
        s.strip().lower() for s in revoked_pubkeys if type(s) is str and s.strip()
    )
    d_pks = frozenset(
        s.strip().lower() for s in disallowed_pubkeys if type(s) is str and s.strip()
    )
    return r_ids, r_pks, d_pks


def _verify_quorum_signatures(
    signatures: object,
    commitment: bytes,
    *,
    approvers_by_id: Dict[str, RegisteredApprover],
    min_quorum: int,
    required_quorum_approvals: int,
    disallowed_pubkeys: FrozenSet[str] = frozenset(),
    revoked_approver_ids: FrozenSet[str] = frozenset(),
    revoked_pubkeys: FrozenSet[str] = frozenset(),
    registered_pubkeys: FrozenSet[str] = frozenset(),
    require_pq_only: bool = False,
) -> _SignatureBatchOutcome:
    """Verify M-of-N detached asymmetric signatures with zero duplication."""
    if registered_pubkeys & disallowed_pubkeys:
        return _SignatureBatchOutcome(
            ok=False,
            reason=Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT,
            trigger_containment=True,
            authenticated=False,
            valid_approver_ids=(),
            detail="REGISTERED_KEY_IN_DISALLOWED_DOMAIN",
        )
    if (
        registered_pubkeys & revoked_pubkeys
        or set(approvers_by_id.keys()) & revoked_approver_ids
    ):
        return _SignatureBatchOutcome(
            ok=False,
            reason=Phase5DenialReason.INTENT_APPROVER_REVOKED,
            trigger_containment=False,
            authenticated=False,
            valid_approver_ids=(),
            detail="REGISTERED_APPROVER_OR_KEY_REVOKED",
        )
    if type(signatures) is not tuple:
        return _SignatureBatchOutcome(
            ok=False,
            reason=Phase5DenialReason.INVALID_INTENT_AUTH,
            trigger_containment=True,
            authenticated=False,
            valid_approver_ids=(),
            detail="MALFORMED_SIGNATURE_TUPLE",
        )

    valid_approver_ids: List[str] = []
    valid_id_set: Set[str] = set()
    valid_pubkeys: Set[str] = set()
    for sig in signatures:
        if (
            not isinstance(sig, IntentApprovalSignature)
            or type(sig) is not IntentApprovalSignature
            or not is_non_empty_str(sig.approver_id)
            or not isinstance(sig.algorithm, IntentApprovalAlgorithm)
            or type(sig.pubkey_hex) is not str
            or type(sig.signature_hex) is not str
        ):
            return _SignatureBatchOutcome(
                ok=False,
                reason=Phase5DenialReason.INVALID_INTENT_AUTH,
                trigger_containment=True,
                authenticated=False,
                valid_approver_ids=(),
                detail="MALFORMED_SIGNATURE_ITEM",
            )
        clean_id = sig.approver_id.strip()
        sig_pub = sig.pubkey_hex.strip().lower()
        if require_pq_only and sig.algorithm not in POST_QUANTUM_INTENT_ALGORITHMS:
            return _SignatureBatchOutcome(
                ok=False,
                reason=Phase5DenialReason.PQ_APPROVER_REQUIRED,
                trigger_containment=True,
                authenticated=False,
                valid_approver_ids=(),
                detail="CLASSICAL_INTENT_APPROVER_FORBIDDEN_BY_PQ_POLICY",
            )
        if sig_pub in disallowed_pubkeys:
            return _SignatureBatchOutcome(
                ok=False,
                reason=Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT,
                trigger_containment=True,
                authenticated=False,
                valid_approver_ids=(),
                detail="SIGNER_KEY_NOT_INDEPENDENT",
            )
        if clean_id in revoked_approver_ids or sig_pub in revoked_pubkeys:
            return _SignatureBatchOutcome(
                ok=False,
                reason=Phase5DenialReason.INTENT_APPROVER_REVOKED,
                trigger_containment=False,
                authenticated=False,
                valid_approver_ids=(),
                detail="REVOKED_APPROVER_OR_KEY",
            )
        reg = approvers_by_id.get(clean_id)
        if (
            reg is None
            or reg.algorithm is not sig.algorithm
            or reg.pubkey_hex != sig_pub
        ):
            return _SignatureBatchOutcome(
                ok=False,
                reason=Phase5DenialReason.INVALID_INTENT_AUTH,
                trigger_containment=True,
                authenticated=False,
                valid_approver_ids=(),
                detail="UNKNOWN_OR_MISMATCHED_SIGNER",
            )
        if not _verify_asymmetric_signature(
            reg.algorithm, reg.pubkey_hex, commitment, sig.signature_hex
        ):
            return _SignatureBatchOutcome(
                ok=False,
                reason=Phase5DenialReason.INVALID_INTENT_AUTH,
                trigger_containment=True,
                authenticated=False,
                valid_approver_ids=(),
                detail="INVALID_CRYPTOGRAPHIC_SIGNATURE",
            )
        # Duplicate signatures from same approver/pubkey count at most once
        if reg.approver_id not in valid_id_set and reg.pubkey_hex not in valid_pubkeys:
            valid_id_set.add(reg.approver_id)
            valid_pubkeys.add(reg.pubkey_hex)
            valid_approver_ids.append(reg.approver_id)

    if not signatures:
        return _SignatureBatchOutcome(
            ok=False,
            reason=Phase5DenialReason.INTENT_QUORUM_INSUFFICIENT,
            trigger_containment=False,
            authenticated=False,
            valid_approver_ids=(),
            detail="EMPTY_SIGNATURE_LIST",
        )
    eff_required = max(min_quorum, required_quorum_approvals)
    if len(valid_approver_ids) < eff_required:
        return _SignatureBatchOutcome(
            ok=False,
            reason=Phase5DenialReason.INTENT_QUORUM_INSUFFICIENT,
            trigger_containment=False,
            authenticated=True,
            valid_approver_ids=tuple(valid_approver_ids),
            detail="QUORUM_COUNT_INSUFFICIENT",
        )
    return _SignatureBatchOutcome(
        ok=True,
        reason=Phase5DenialReason.NONE,
        trigger_containment=False,
        authenticated=True,
        valid_approver_ids=tuple(valid_approver_ids),
        detail="OK",
    )


class QuorumIntentVerifier:
    """Public-key-only M-of-N intent verifier holding ZERO private signing keys."""

    def __init__(
        self,
        registered_approvers: Sequence[RegisteredApprover],
        *,
        min_quorum: int = 1,
        verifier_id: str = "ailee-quorum-intent-verifier/v1",
        expected_policy_epoch: Optional[int] = None,
        require_policy_epoch: bool = False,
        revoked_approver_ids: Sequence[str] = (),
        revoked_pubkeys: Sequence[str] = (),
        disallowed_pubkeys: Sequence[str] = (),
        require_pq_only: bool = False,
    ) -> None:
        if not is_non_empty_str(verifier_id):
            raise ValueError("verifier_id must be a non-empty string")
        if expected_policy_epoch is not None and (
            not is_non_bool_int(expected_policy_epoch) or expected_policy_epoch < 1
        ):
            raise ValueError("expected_policy_epoch must be int >= 1")
        if require_policy_epoch and expected_policy_epoch is None:
            raise ValueError("require_policy_epoch=True requires expected_policy_epoch")
        if type(require_policy_epoch) is not bool:
            raise ValueError("require_policy_epoch must be bool")
        if type(require_pq_only) is not bool:
            raise ValueError("require_pq_only must be bool")

        by_id, seen_pubkeys = _validate_approver_registry(
            registered_approvers, min_quorum, label="approver"
        )
        if require_pq_only and any(
            app.algorithm not in POST_QUANTUM_INTENT_ALGORITHMS
            for app in by_id.values()
        ):
            raise ValueError(
                "require_pq_only=True forbids classical Ed25519/secp256k1 intent approvers"
            )
        r_ids, r_pks, d_pks = _normalize_revoked_sets(
            revoked_approver_ids, revoked_pubkeys, disallowed_pubkeys
        )
        self._approvers = by_id
        self._registered_pubkeys = seen_pubkeys
        self.min_quorum = min_quorum
        self.issuer_id = verifier_id.strip()
        self.expected_policy_epoch = expected_policy_epoch
        self.require_policy_epoch = require_policy_epoch
        self.require_pq_only = require_pq_only
        self._revoked_approver_ids = r_ids
        self._revoked_pubkeys = r_pks
        self._disallowed_pubkeys = d_pks

    @property
    def registered_approver_ids(self) -> Tuple[str, ...]:
        return tuple(self._approvers.keys())

    @property
    def registered_approvers(self) -> Tuple[RegisteredApprover, ...]:
        return tuple(self._approvers.values())

    @property
    def registered_pubkeys(self) -> Tuple[str, ...]:
        return tuple(self._registered_pubkeys)

    @property
    def revoked_approver_ids(self) -> FrozenSet[str]:
        return self._revoked_approver_ids

    @property
    def revoked_pubkeys(self) -> FrozenSet[str]:
        return self._revoked_pubkeys

    @property
    def disallowed_pubkeys(self) -> FrozenSet[str]:
        return self._disallowed_pubkeys

    def export_descriptors(self) -> List[Dict[str, str]]:
        return sorted(
            (
                {
                    "approver_id": app.approver_id,
                    "algorithm": app.algorithm.value,
                    "pubkey_hex": app.pubkey_hex,
                }
                for app in self._approvers.values()
            ),
            key=lambda item: item["approver_id"],
        )

    def with_updated_state(
        self,
        *,
        registered_approvers: Optional[Sequence[RegisteredApprover]] = None,
        min_quorum: Optional[int] = None,
        expected_policy_epoch: Optional[int] = None,
        require_policy_epoch: Optional[bool] = None,
        revoked_approver_ids: Optional[Sequence[str]] = None,
        revoked_pubkeys: Optional[Sequence[str]] = None,
        disallowed_pubkeys: Optional[Sequence[str]] = None,
        require_pq_only: Optional[bool] = None,
    ) -> QuorumIntentVerifier:
        return QuorumIntentVerifier(
            (
                self.registered_approvers
                if registered_approvers is None
                else registered_approvers
            ),
            min_quorum=self.min_quorum if min_quorum is None else min_quorum,
            verifier_id=self.issuer_id,
            expected_policy_epoch=(
                self.expected_policy_epoch
                if expected_policy_epoch is None
                else expected_policy_epoch
            ),
            require_policy_epoch=(
                self.require_policy_epoch
                if require_policy_epoch is None
                else require_policy_epoch
            ),
            revoked_approver_ids=(
                tuple(self._revoked_approver_ids)
                if revoked_approver_ids is None
                else revoked_approver_ids
            ),
            revoked_pubkeys=(
                tuple(self._revoked_pubkeys)
                if revoked_pubkeys is None
                else revoked_pubkeys
            ),
            disallowed_pubkeys=(
                tuple(self._disallowed_pubkeys)
                if disallowed_pubkeys is None
                else disallowed_pubkeys
            ),
            require_pq_only=(
                self.require_pq_only
                if require_pq_only is None
                else require_pq_only
            ),
        )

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
        """Verify M-of-N distinct asymmetric approvers, revocations, epoch, & tx binding."""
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
            or (
                auth_intent.policy_epoch is not None
                and (
                    not is_non_bool_int(auth_intent.policy_epoch)
                    or auth_intent.policy_epoch < 1
                )
            )
        ):
            return self._invalid(
                Phase5DenialReason.INVALID_INTENT_AUTH, trigger_containment=True
            )

        tx_keys = _collect_tx_bitcoin_pubkeys(tx)
        disallowed = self._disallowed_pubkeys | frozenset(tx_keys)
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
        batch = _verify_quorum_signatures(
            auth_intent.signatures,
            commitment,
            approvers_by_id=self._approvers,
            min_quorum=self.min_quorum,
            required_quorum_approvals=auth_intent.intent.required_quorum_approvals,
            disallowed_pubkeys=disallowed,
            revoked_approver_ids=self._revoked_approver_ids,
            revoked_pubkeys=self._revoked_pubkeys,
            registered_pubkeys=self._registered_pubkeys,
            require_pq_only=self.require_pq_only,
        )
        if not batch.ok:
            return self._invalid(
                batch.reason,
                trigger_containment=batch.trigger_containment,
                authenticated=batch.authenticated,
                token=auth_intent if batch.authenticated else None,
            )

        if self.require_policy_epoch:
            if (
                auth_intent.policy_epoch is None
                or auth_intent.policy_epoch != self.expected_policy_epoch
            ):
                return self._invalid(
                    Phase5DenialReason.INTENT_POLICY_EPOCH_STALE,
                    authenticated=True,
                    token=auth_intent,
                )
        elif (
            self.expected_policy_epoch is not None
            and auth_intent.policy_epoch is not None
            and auth_intent.policy_epoch != self.expected_policy_epoch
        ):
            return self._invalid(
                Phase5DenialReason.INTENT_POLICY_EPOCH_STALE,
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
            verified_quorum_count=len(batch.valid_approver_ids),
        )


@dataclass(frozen=True)
class QuorumRecoveryAuthorization:
    """Asymmetric M-of-N recovery authorization bound to state & policy continuity."""

    recovery_id: str
    wallet_id: str
    containment_reason: Optional[str]
    expected_state_seq: int
    expected_containment_epoch: int
    expected_policy_epoch: int
    recovery_nonce: int
    issued_at_ms: int
    expires_at_ms: int
    explicit_authorization: bool = True
    environment_attested_clean: bool = True
    acknowledge_integrity_fault: bool = False
    signatures: Tuple[IntentApprovalSignature, ...] = ()


@dataclass(frozen=True)
class QuorumRecoveryOutcome:
    verified: bool
    reason: str
    trigger_containment: bool
    verified_quorum_count: int
    verified_approver_ids: Tuple[str, ...]
    bump_failed_attempts: bool


def quorum_recovery_commitment_bytes(
    *,
    recovery_id: str,
    wallet_id: str,
    containment_reason: Optional[str],
    expected_state_seq: int,
    expected_containment_epoch: int,
    expected_policy_epoch: int,
    recovery_nonce: int,
    issued_at_ms: int,
    expires_at_ms: int,
    explicit_authorization: bool,
    environment_attested_clean: bool,
    acknowledge_integrity_fault: bool,
) -> bytes:
    """Build canonical recovery commitment bound to wallet, reason, seq, epoch, & nonce."""
    payload = {
        "recovery_id": recovery_id,
        "wallet_id": wallet_id,
        "containment_reason": containment_reason,
        "expected_state_seq": expected_state_seq,
        "expected_containment_epoch": expected_containment_epoch,
        "expected_policy_epoch": expected_policy_epoch,
        "recovery_nonce": recovery_nonce,
        "issued_at_ms": issued_at_ms,
        "expires_at_ms": expires_at_ms,
        "explicit_authorization": explicit_authorization,
        "environment_attested_clean": environment_attested_clean,
        "acknowledge_integrity_fault": acknowledge_integrity_fault,
    }
    return canonical_intent_bytes(PHASE5C_RECOVERY_DOMAIN, payload)


def assemble_quorum_recovery(
    *,
    recovery_id: str,
    wallet_id: str,
    containment_reason: Optional[str],
    expected_state_seq: int,
    expected_containment_epoch: int,
    expected_policy_epoch: int,
    recovery_nonce: int,
    issued_at_ms: int,
    expires_at_ms: int,
    approvers: Sequence[AsymmetricIntentApprover],
    explicit_authorization: bool = True,
    environment_attested_clean: bool = True,
    acknowledge_integrity_fault: bool = False,
) -> QuorumRecoveryAuthorization:
    """Assemble an M_R-of-N_R asymmetric recovery authorization."""
    if not is_non_empty_str(recovery_id) or not is_non_empty_str(wallet_id):
        raise ValueError("recovery_id and wallet_id must be non-empty strings")
    if (
        not is_non_bool_int(expected_state_seq)
        or expected_state_seq < 0
        or not is_non_bool_int(expected_containment_epoch)
        or expected_containment_epoch < 0
        or not is_non_bool_int(expected_policy_epoch)
        or expected_policy_epoch < 1
        or not is_non_bool_int(recovery_nonce)
        or recovery_nonce < 1
        or not is_non_bool_int(issued_at_ms)
        or issued_at_ms < 0
        or not is_non_bool_int(expires_at_ms)
        or expires_at_ms < issued_at_ms
    ):
        raise ValueError("invalid integer bounds for QuorumRecoveryAuthorization")
    commitment = quorum_recovery_commitment_bytes(
        recovery_id=recovery_id,
        wallet_id=wallet_id,
        containment_reason=containment_reason,
        expected_state_seq=expected_state_seq,
        expected_containment_epoch=expected_containment_epoch,
        expected_policy_epoch=expected_policy_epoch,
        recovery_nonce=recovery_nonce,
        issued_at_ms=issued_at_ms,
        expires_at_ms=expires_at_ms,
        explicit_authorization=explicit_authorization,
        environment_attested_clean=environment_attested_clean,
        acknowledge_integrity_fault=acknowledge_integrity_fault,
    )
    sigs = tuple(app.sign_commitment(commitment) for app in approvers)
    return QuorumRecoveryAuthorization(
        recovery_id=recovery_id,
        wallet_id=wallet_id,
        containment_reason=containment_reason,
        expected_state_seq=expected_state_seq,
        expected_containment_epoch=expected_containment_epoch,
        expected_policy_epoch=expected_policy_epoch,
        recovery_nonce=recovery_nonce,
        issued_at_ms=issued_at_ms,
        expires_at_ms=expires_at_ms,
        explicit_authorization=explicit_authorization,
        environment_attested_clean=environment_attested_clean,
        acknowledge_integrity_fault=acknowledge_integrity_fault,
        signatures=sigs,
    )


class QuorumRecoveryVerifier:
    """Public-key-only recovery & administrative quorum verifier in a disjoint domain."""

    def __init__(
        self,
        registered_approvers: Sequence[RegisteredApprover],
        *,
        min_quorum: int = 1,
        verifier_id: str = "ailee-quorum-recovery-verifier/v1",
        revoked_approver_ids: Sequence[str] = (),
        revoked_pubkeys: Sequence[str] = (),
        disallowed_pubkeys: Sequence[str] = (),
        require_pq_only: bool = False,
    ) -> None:
        if not is_non_empty_str(verifier_id):
            raise ValueError("verifier_id must be a non-empty string")
        if type(require_pq_only) is not bool:
            raise ValueError("require_pq_only must be bool")
        by_id, seen_pubkeys = _validate_approver_registry(
            registered_approvers, min_quorum, label="recovery_approver"
        )
        if require_pq_only and any(
            app.algorithm not in POST_QUANTUM_INTENT_ALGORITHMS
            for app in by_id.values()
        ):
            raise ValueError(
                "require_pq_only=True forbids classical Ed25519/secp256k1 recovery approvers"
            )
        r_ids, r_pks, d_pks = _normalize_revoked_sets(
            revoked_approver_ids, revoked_pubkeys, disallowed_pubkeys
        )
        if seen_pubkeys & d_pks:
            raise ValueError(
                "recovery approver pubkeys must remain disjoint from disallowed/intent/Bitcoin keys"
            )
        self._approvers = by_id
        self._registered_pubkeys = seen_pubkeys
        self.min_quorum = min_quorum
        self.issuer_id = verifier_id.strip()
        self.require_pq_only = require_pq_only
        self._revoked_approver_ids = r_ids
        self._revoked_pubkeys = r_pks
        self._disallowed_pubkeys = d_pks

    @property
    def registered_approver_ids(self) -> Tuple[str, ...]:
        return tuple(self._approvers.keys())

    @property
    def registered_approvers(self) -> Tuple[RegisteredApprover, ...]:
        return tuple(self._approvers.values())

    @property
    def registered_pubkeys(self) -> Tuple[str, ...]:
        return tuple(self._registered_pubkeys)

    @property
    def revoked_approver_ids(self) -> FrozenSet[str]:
        return self._revoked_approver_ids

    @property
    def revoked_pubkeys(self) -> FrozenSet[str]:
        return self._revoked_pubkeys

    @property
    def disallowed_pubkeys(self) -> FrozenSet[str]:
        return self._disallowed_pubkeys

    def export_descriptors(self) -> List[Dict[str, str]]:
        return sorted(
            (
                {
                    "approver_id": app.approver_id,
                    "algorithm": app.algorithm.value,
                    "pubkey_hex": app.pubkey_hex,
                }
                for app in self._approvers.values()
            ),
            key=lambda item: item["approver_id"],
        )

    def with_updated_state(
        self,
        *,
        registered_approvers: Optional[Sequence[RegisteredApprover]] = None,
        min_quorum: Optional[int] = None,
        revoked_approver_ids: Optional[Sequence[str]] = None,
        revoked_pubkeys: Optional[Sequence[str]] = None,
        disallowed_pubkeys: Optional[Sequence[str]] = None,
        require_pq_only: Optional[bool] = None,
    ) -> QuorumRecoveryVerifier:
        return QuorumRecoveryVerifier(
            (
                self.registered_approvers
                if registered_approvers is None
                else registered_approvers
            ),
            min_quorum=self.min_quorum if min_quorum is None else min_quorum,
            verifier_id=self.issuer_id,
            revoked_approver_ids=(
                tuple(self._revoked_approver_ids)
                if revoked_approver_ids is None
                else revoked_approver_ids
            ),
            revoked_pubkeys=(
                tuple(self._revoked_pubkeys)
                if revoked_pubkeys is None
                else revoked_pubkeys
            ),
            disallowed_pubkeys=(
                tuple(self._disallowed_pubkeys)
                if disallowed_pubkeys is None
                else disallowed_pubkeys
            ),
            require_pq_only=(
                self.require_pq_only
                if require_pq_only is None
                else require_pq_only
            ),
        )

    def _authenticate_recovery_envelope(
        self,
        auth: object,
        *,
        expected_wallet_id: str,
        last_recovery_nonce: int,
        consumed_recovery_ids: Iterable[str],
        current_time_ms: int,
        extra_disallowed_pubkeys: Sequence[str],
        bump_on_reject: bool,
    ) -> Tuple[Optional[QuorumRecoveryOutcome], Tuple[str, ...]]:
        """Validate structure, signatures, nonces, wallet binding, and freshness cleanly."""
        if (
            not isinstance(auth, QuorumRecoveryAuthorization)
            or type(auth) is not QuorumRecoveryAuthorization
        ):
            return (
                QuorumRecoveryOutcome(
                    verified=False,
                    reason="INVALID_RECOVERY_AUTHORIZATION",
                    trigger_containment=True,
                    verified_quorum_count=0,
                    verified_approver_ids=(),
                    bump_failed_attempts=bump_on_reject,
                ),
                (),
            )
        if (
            not is_non_empty_str(auth.recovery_id)
            or not is_non_empty_str(auth.wallet_id)
            or (
                auth.containment_reason is not None
                and not is_non_empty_str(auth.containment_reason)
            )
            or not is_non_bool_int(auth.expected_state_seq)
            or auth.expected_state_seq < 0
            or not is_non_bool_int(auth.expected_containment_epoch)
            or auth.expected_containment_epoch < 0
            or not is_non_bool_int(auth.expected_policy_epoch)
            or auth.expected_policy_epoch < 1
            or not is_non_bool_int(auth.recovery_nonce)
            or auth.recovery_nonce < 1
            or not is_non_bool_int(auth.issued_at_ms)
            or auth.issued_at_ms < 0
            or not is_non_bool_int(auth.expires_at_ms)
            or auth.expires_at_ms < auth.issued_at_ms
            or type(auth.explicit_authorization) is not bool
            or type(auth.environment_attested_clean) is not bool
            or type(auth.acknowledge_integrity_fault) is not bool
            or type(auth.signatures) is not tuple
        ):
            return (
                QuorumRecoveryOutcome(
                    verified=False,
                    reason="MALFORMED_RECOVERY_AUTHORIZATION",
                    trigger_containment=True,
                    verified_quorum_count=0,
                    verified_approver_ids=(),
                    bump_failed_attempts=bump_on_reject,
                ),
                (),
            )

        commitment = quorum_recovery_commitment_bytes(
            recovery_id=auth.recovery_id,
            wallet_id=auth.wallet_id,
            containment_reason=auth.containment_reason,
            expected_state_seq=auth.expected_state_seq,
            expected_containment_epoch=auth.expected_containment_epoch,
            expected_policy_epoch=auth.expected_policy_epoch,
            recovery_nonce=auth.recovery_nonce,
            issued_at_ms=auth.issued_at_ms,
            expires_at_ms=auth.expires_at_ms,
            explicit_authorization=auth.explicit_authorization,
            environment_attested_clean=auth.environment_attested_clean,
            acknowledge_integrity_fault=auth.acknowledge_integrity_fault,
        )
        disallowed = self._disallowed_pubkeys | frozenset(
            k.strip().lower() for k in extra_disallowed_pubkeys if type(k) is str and k
        )
        batch = _verify_quorum_signatures(
            auth.signatures,
            commitment,
            approvers_by_id=self._approvers,
            min_quorum=self.min_quorum,
            required_quorum_approvals=self.min_quorum,
            disallowed_pubkeys=disallowed,
            revoked_approver_ids=self._revoked_approver_ids,
            revoked_pubkeys=self._revoked_pubkeys,
            registered_pubkeys=self._registered_pubkeys,
            require_pq_only=self.require_pq_only,
        )
        if not batch.ok:
            if batch.reason is Phase5DenialReason.PQ_APPROVER_REQUIRED:
                reason = "PQ_RECOVERY_APPROVER_REQUIRED"
            elif batch.reason is Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT:
                reason = "RECOVERY_SIGNER_NOT_INDEPENDENT"
            elif batch.reason is Phase5DenialReason.INTENT_APPROVER_REVOKED:
                reason = "RECOVERY_APPROVER_REVOKED"
            elif batch.reason is Phase5DenialReason.INTENT_QUORUM_INSUFFICIENT:
                reason = "RECOVERY_QUORUM_INSUFFICIENT"
            else:
                reason = "INVALID_RECOVERY_SIGNATURE"
            return (
                QuorumRecoveryOutcome(
                    verified=False,
                    reason=reason,
                    trigger_containment=batch.trigger_containment,
                    verified_quorum_count=len(batch.valid_approver_ids),
                    verified_approver_ids=batch.valid_approver_ids,
                    bump_failed_attempts=bump_on_reject,
                ),
                (),
            )
        ids = batch.valid_approver_ids

        def _deny(reason_str: str) -> Tuple[QuorumRecoveryOutcome, Tuple[str, ...]]:
            return (
                QuorumRecoveryOutcome(
                    verified=False,
                    reason=reason_str,
                    trigger_containment=False,
                    verified_quorum_count=len(ids),
                    verified_approver_ids=ids,
                    bump_failed_attempts=bump_on_reject,
                ),
                (),
            )

        if not auth.explicit_authorization:
            return _deny("EXPLICIT_AUTHORIZATION_REQUIRED")
        if not auth.environment_attested_clean:
            return _deny("ENVIRONMENT_NOT_ATTESTED_CLEAN")
        if auth.wallet_id != expected_wallet_id:
            return _deny("RECOVERY_WALLET_MISMATCH")
        if (
            auth.recovery_id in set(consumed_recovery_ids)
            or auth.recovery_nonce <= last_recovery_nonce
        ):
            return _deny("RECOVERY_REPLAYED_OR_STALE_NONCE")
        if (
            not is_non_bool_int(current_time_ms)
            or current_time_ms < auth.issued_at_ms
            or current_time_ms > auth.expires_at_ms
        ):
            return _deny("RECOVERY_AUTHORIZATION_EXPIRED")
        return None, ids

    def verify_recovery(
        self,
        auth: object,
        *,
        expected_wallet_id: str,
        expected_reason: Optional[str],
        current_state_seq: int,
        current_containment_epoch: int,
        current_policy_epoch: int,
        last_recovery_nonce: int,
        consumed_recovery_ids: Iterable[str],
        containment_active: bool,
        integrity_compromised: bool,
        current_time_ms: int,
        extra_disallowed_pubkeys: Sequence[str] = (),
    ) -> QuorumRecoveryOutcome:
        err, ids = self._authenticate_recovery_envelope(
            auth,
            expected_wallet_id=expected_wallet_id,
            last_recovery_nonce=last_recovery_nonce,
            consumed_recovery_ids=consumed_recovery_ids,
            current_time_ms=current_time_ms,
            extra_disallowed_pubkeys=extra_disallowed_pubkeys,
            bump_on_reject=containment_active,
        )
        if err is not None:
            return err
        assert isinstance(auth, QuorumRecoveryAuthorization)

        def _fail(
            reason_str: str, *, bump: bool = True
        ) -> QuorumRecoveryOutcome:
            return QuorumRecoveryOutcome(
                verified=False,
                reason=reason_str,
                trigger_containment=False,
                verified_quorum_count=len(ids),
                verified_approver_ids=ids,
                bump_failed_attempts=bump,
            )

        if not containment_active:
            return _fail("CONTAINMENT_NOT_ACTIVE", bump=False)
        if integrity_compromised and not auth.acknowledge_integrity_fault:
            return _fail("INTEGRITY_FAULT_REQUIRES_EXPLICIT_REMEDIATION")
        if auth.containment_reason != expected_reason:
            return _fail("RECOVERY_CONTAINMENT_REASON_MISMATCH")
        if auth.expected_state_seq != current_state_seq:
            return _fail("RECOVERY_STATE_SEQ_MISMATCH")
        if auth.expected_containment_epoch != current_containment_epoch:
            return _fail("RECOVERY_CONTAINMENT_EPOCH_MISMATCH")
        if auth.expected_policy_epoch != current_policy_epoch:
            return _fail("RECOVERY_POLICY_EPOCH_MISMATCH")

        return QuorumRecoveryOutcome(
            verified=True,
            reason="RECOVERY_QUORUM_VERIFIED",
            trigger_containment=False,
            verified_quorum_count=len(ids),
            verified_approver_ids=ids,
            bump_failed_attempts=False,
        )

    def verify_integrity_remediation(
        self,
        auth: object,
        *,
        expected_wallet_id: str,
        current_policy_epoch: int,
        last_recovery_nonce: int,
        consumed_recovery_ids: Iterable[str],
        current_time_ms: int,
        extra_disallowed_pubkeys: Sequence[str] = (),
    ) -> QuorumRecoveryOutcome:
        """Verify quorum authorization for Phase 1 T=1 integrity remediation."""
        err, ids = self._authenticate_recovery_envelope(
            auth,
            expected_wallet_id=expected_wallet_id,
            last_recovery_nonce=last_recovery_nonce,
            consumed_recovery_ids=consumed_recovery_ids,
            current_time_ms=current_time_ms,
            extra_disallowed_pubkeys=extra_disallowed_pubkeys,
            bump_on_reject=False,
        )
        if err is not None:
            return err
        assert isinstance(auth, QuorumRecoveryAuthorization)
        if not auth.acknowledge_integrity_fault:
            return QuorumRecoveryOutcome(
                verified=False,
                reason="INTEGRITY_FAULT_REQUIRES_EXPLICIT_REMEDIATION",
                trigger_containment=False,
                verified_quorum_count=len(ids),
                verified_approver_ids=ids,
                bump_failed_attempts=False,
            )
        if auth.expected_policy_epoch < current_policy_epoch:
            return QuorumRecoveryOutcome(
                verified=False,
                reason="RECOVERY_POLICY_EPOCH_MISMATCH",
                trigger_containment=False,
                verified_quorum_count=len(ids),
                verified_approver_ids=ids,
                bump_failed_attempts=False,
            )
        return QuorumRecoveryOutcome(
            verified=True,
            reason="REMEDIATION_QUORUM_VERIFIED",
            trigger_containment=False,
            verified_quorum_count=len(ids),
            verified_approver_ids=ids,
            bump_failed_attempts=False,
        )


@dataclass(frozen=True)
class PolicyTransitionRequest:
    """Authorized request to rotate/revoke keys, update thresholds, or upgrade policy."""

    transition_id: str
    wallet_id: str
    expected_state_seq: int
    expected_policy_epoch: int
    target_policy_epoch: int
    new_policy: Optional[WalletPolicyConfig] = None
    add_intent_approvers: Tuple[RegisteredApprover, ...] = ()
    revoke_intent_approver_ids: Tuple[str, ...] = ()
    add_recovery_approvers: Tuple[RegisteredApprover, ...] = ()
    revoke_recovery_approver_ids: Tuple[str, ...] = ()
    revoke_pubkeys_hex: Tuple[str, ...] = ()
    new_intent_min_quorum: Optional[int] = None
    new_recovery_min_quorum: Optional[int] = None
    allow_threshold_reduction: bool = False
    reason: str = "governed_policy_transition"
    issued_at_ms: int = 0
    expires_at_ms: int = 0


@dataclass(frozen=True)
class QuorumPolicyTransitionAuthorization:
    """Policy transition request signed by recovery quorum (and optional intent co-auth)."""

    request: PolicyTransitionRequest
    signatures: Tuple[IntentApprovalSignature, ...]
    intent_co_signatures: Tuple[IntentApprovalSignature, ...] = ()


@dataclass(frozen=True)
class PolicyTransitionDecision:
    """Auditable outcome of a Phase 5C policy/lifecycle transition attempt."""

    transitioned: bool
    reason: Phase5DenialReason
    detail: str
    policy_epoch: int
    state_seq: int
    containment_active: bool
    intent_min_quorum: int
    recovery_min_quorum: int
    audit_digest: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "audit_digest",
            canonical_fingerprint(
                "wallet-policy-transition/v1",
                {
                    "transitioned": self.transitioned,
                    "reason": self.reason.value,
                    "detail": self.detail,
                    "policy_epoch": self.policy_epoch,
                    "state_seq": self.state_seq,
                    "containment_active": self.containment_active,
                    "intent_min_quorum": self.intent_min_quorum,
                    "recovery_min_quorum": self.recovery_min_quorum,
                },
            ),
        )


@dataclass(frozen=True)
class PolicyTransitionPlan:
    approved: bool
    reason: Phase5DenialReason
    detail: str
    trigger_containment: bool
    new_policy: WalletPolicyConfig
    next_intent_approvers: Tuple[RegisteredApprover, ...]
    next_intent_min_quorum: int
    next_recovery_approvers: Tuple[RegisteredApprover, ...]
    next_recovery_min_quorum: int
    next_revoked_ids: Tuple[str, ...]
    next_revoked_pubkeys: Tuple[str, ...]


def _serialize_approver_tuple(
    items: Tuple[RegisteredApprover, ...],
) -> List[Dict[str, str]]:
    return [
        {
            "approver_id": item.approver_id,
            "algorithm": item.algorithm.value,
            "pubkey_hex": item.pubkey_hex,
        }
        for item in items
    ]


def _policy_transition_payload(request: PolicyTransitionRequest) -> Dict[str, Any]:
    if not isinstance(request, PolicyTransitionRequest):
        raise TypeError("request must be a PolicyTransitionRequest")
    pol_snap = (
        policy_to_snapshot(request.new_policy)
        if request.new_policy is not None
        else None
    )
    return {
        "transition_id": request.transition_id,
        "wallet_id": request.wallet_id,
        "expected_state_seq": request.expected_state_seq,
        "expected_policy_epoch": request.expected_policy_epoch,
        "target_policy_epoch": request.target_policy_epoch,
        "new_policy": pol_snap,
        "add_intent_approvers": _serialize_approver_tuple(request.add_intent_approvers),
        "revoke_intent_approver_ids": list(request.revoke_intent_approver_ids),
        "add_recovery_approvers": _serialize_approver_tuple(
            request.add_recovery_approvers
        ),
        "revoke_recovery_approver_ids": list(request.revoke_recovery_approver_ids),
        "revoke_pubkeys_hex": [k.strip().lower() for k in request.revoke_pubkeys_hex],
        "new_intent_min_quorum": request.new_intent_min_quorum,
        "new_recovery_min_quorum": request.new_recovery_min_quorum,
        "allow_threshold_reduction": request.allow_threshold_reduction,
        "reason": request.reason,
        "issued_at_ms": request.issued_at_ms,
        "expires_at_ms": request.expires_at_ms,
    }


def quorum_policy_transition_commitment_bytes(
    request: PolicyTransitionRequest,
) -> bytes:
    """Canonical payload signed by recovery/admin quorum for policy & lifecycle updates."""
    return canonical_intent_bytes(
        PHASE5C_POLICY_DOMAIN, _policy_transition_payload(request)
    )


def quorum_policy_coauth_commitment_bytes(
    request: PolicyTransitionRequest,
) -> bytes:
    """Domain-separated payload signed by Domain B intent quorum for policy transitions."""
    return canonical_intent_bytes(
        PHASE6_POLICY_COAUTH_DOMAIN, _policy_transition_payload(request)
    )


def quorum_remediation_coauth_commitment_bytes(
    auth: QuorumRecoveryAuthorization,
    *,
    min_last_tx_nonce_floor: int = 0,
    min_rolling_spent_sats_floor: int = 0,
) -> bytes:
    """Domain-separated payload signed by Domain B intent quorum for T=1 remediation."""
    if not isinstance(auth, QuorumRecoveryAuthorization):
        raise TypeError("auth must be a QuorumRecoveryAuthorization")
    payload = {
        "recovery_id": auth.recovery_id,
        "wallet_id": auth.wallet_id,
        "recovery_nonce": auth.recovery_nonce,
        "containment_reason": auth.containment_reason,
        "expected_state_seq": auth.expected_state_seq,
        "expected_containment_epoch": auth.expected_containment_epoch,
        "expected_policy_epoch": auth.expected_policy_epoch,
        "acknowledge_integrity_fault": auth.acknowledge_integrity_fault,
        "explicit_authorization": auth.explicit_authorization,
        "environment_attested_clean": auth.environment_attested_clean,
        "issued_at_ms": auth.issued_at_ms,
        "expires_at_ms": auth.expires_at_ms,
        "min_last_tx_nonce_floor": min_last_tx_nonce_floor,
        "min_rolling_spent_sats_floor": min_rolling_spent_sats_floor,
    }
    return canonical_intent_bytes(PHASE6_REMEDIATION_COAUTH_DOMAIN, payload)


def assemble_policy_transition(
    *,
    request: PolicyTransitionRequest,
    recovery_approvers: Sequence[AsymmetricIntentApprover],
    intent_approvers: Sequence[AsymmetricIntentApprover] = (),
) -> QuorumPolicyTransitionAuthorization:
    """Assemble a quorum-signed policy/key lifecycle transition (with optional co-auth)."""
    commitment = quorum_policy_transition_commitment_bytes(request)
    sigs = tuple(app.sign_commitment(commitment) for app in recovery_approvers)
    co_sigs: Tuple[IntentApprovalSignature, ...] = ()
    if intent_approvers:
        co_commitment = quorum_policy_coauth_commitment_bytes(request)
        co_sigs = tuple(app.sign_commitment(co_commitment) for app in intent_approvers)
    return QuorumPolicyTransitionAuthorization(
        request=request, signatures=sigs, intent_co_signatures=co_sigs
    )


def assemble_cross_domain_policy_transition(
    *,
    request: PolicyTransitionRequest,
    recovery_approvers: Sequence[AsymmetricIntentApprover],
    intent_approvers: Sequence[AsymmetricIntentApprover],
) -> QuorumPolicyTransitionAuthorization:
    """Assemble a κ >= 2 cross-domain policy transition signed by both R and Domain B."""
    if not intent_approvers:
        raise ValueError("intent_approvers must be non-empty for cross-domain co-auth")
    return assemble_policy_transition(
        request=request,
        recovery_approvers=recovery_approvers,
        intent_approvers=intent_approvers,
    )


def assemble_remediation_coauth(
    *,
    auth: QuorumRecoveryAuthorization,
    intent_approvers: Sequence[AsymmetricIntentApprover],
    min_last_tx_nonce_floor: int = 0,
    min_rolling_spent_sats_floor: int = 0,
) -> Tuple[IntentApprovalSignature, ...]:
    """Assemble Domain B intent co-signatures for T=1 integrity remediation."""
    commitment = quorum_remediation_coauth_commitment_bytes(
        auth,
        min_last_tx_nonce_floor=min_last_tx_nonce_floor,
        min_rolling_spent_sats_floor=min_rolling_spent_sats_floor,
    )
    return tuple(app.sign_commitment(commitment) for app in intent_approvers)


def verify_remediation_coauth(
    auth: QuorumRecoveryAuthorization,
    co_auth_signatures: Sequence[object],
    *,
    intent_verifier: QuorumIntentVerifier,
    recovery_verifier: QuorumRecoveryVerifier,
    known_bitcoin_pubkeys: Iterable[str],
    min_last_tx_nonce_floor: int = 0,
    min_rolling_spent_sats_floor: int = 0,
) -> QuorumRecoveryOutcome:
    """Verify Domain B intent co-signatures over T=1 integrity remediation & floors."""
    if type(co_auth_signatures) not in (tuple, list):
        return QuorumRecoveryOutcome(
            verified=False,
            reason="CROSS_DOMAIN_REMEDIATION_COAUTH_MALFORMED",
            trigger_containment=False,
            verified_quorum_count=0,
            verified_approver_ids=(),
            bump_failed_attempts=False,
        )
    commitment = quorum_remediation_coauth_commitment_bytes(
        auth,
        min_last_tx_nonce_floor=min_last_tx_nonce_floor,
        min_rolling_spent_sats_floor=min_rolling_spent_sats_floor,
    )
    btc_keys = frozenset(
        k.strip().lower() for k in known_bitcoin_pubkeys if type(k) is str and k
    )
    batch = _verify_quorum_signatures(
        co_auth_signatures,
        commitment,
        approvers_by_id=intent_verifier._approvers,
        min_quorum=intent_verifier.min_quorum,
        required_quorum_approvals=intent_verifier.min_quorum,
        disallowed_pubkeys=(
            intent_verifier.disallowed_pubkeys
            | frozenset(recovery_verifier.registered_pubkeys)
            | btc_keys
        ),
        revoked_approver_ids=intent_verifier.revoked_approver_ids,
        revoked_pubkeys=intent_verifier.revoked_pubkeys,
        registered_pubkeys=intent_verifier._registered_pubkeys,
        require_pq_only=intent_verifier.require_pq_only,
    )
    if not batch.ok:
        return QuorumRecoveryOutcome(
            verified=False,
            reason=f"CROSS_DOMAIN_REMEDIATION_COAUTH_FAILED:{batch.detail or 'QUORUM'}",
            trigger_containment=batch.trigger_containment,
            verified_quorum_count=len(batch.valid_approver_ids),
            verified_approver_ids=batch.valid_approver_ids,
            bump_failed_attempts=False,
        )
    return QuorumRecoveryOutcome(
        verified=True,
        reason="REMEDIATION_COAUTH_VERIFIED",
        trigger_containment=False,
        verified_quorum_count=len(batch.valid_approver_ids),
        verified_approver_ids=batch.valid_approver_ids,
        bump_failed_attempts=False,
    )


def plan_authorized_policy_transition(
    auth: object,
    *,
    wallet_id: str,
    current_state_seq: int,
    current_policy_epoch: int,
    current_policy: WalletPolicyConfig,
    intent_verifier: QuorumIntentVerifier,
    recovery_verifier: QuorumRecoveryVerifier,
    min_intent_quorum_floor: int,
    min_recovery_quorum_floor: int,
    consumed_transition_ids: Iterable[str],
    containment_active: bool,
    integrity_compromised: bool,
    known_bitcoin_pubkeys: Iterable[str],
    current_time_ms: int,
    require_cross_domain_coauth: bool = False,
) -> PolicyTransitionPlan:
    """Validate and compute atomic next-epoch policy & approver state."""

    def _reject(
        reason: Phase5DenialReason,
        detail: str,
        *,
        trigger_containment: bool = False,
    ) -> PolicyTransitionPlan:
        return PolicyTransitionPlan(
            approved=False,
            reason=reason,
            detail=detail,
            trigger_containment=trigger_containment,
            new_policy=current_policy,
            next_intent_approvers=intent_verifier.registered_approvers,
            next_intent_min_quorum=intent_verifier.min_quorum,
            next_recovery_approvers=recovery_verifier.registered_approvers,
            next_recovery_min_quorum=recovery_verifier.min_quorum,
            next_revoked_ids=tuple(
                sorted(
                    intent_verifier.revoked_approver_ids
                    | recovery_verifier.revoked_approver_ids
                )
            ),
            next_revoked_pubkeys=tuple(
                sorted(
                    intent_verifier.revoked_pubkeys | recovery_verifier.revoked_pubkeys
                )
            ),
        )

    if (
        not isinstance(auth, QuorumPolicyTransitionAuthorization)
        or type(auth) is not QuorumPolicyTransitionAuthorization
        or not isinstance(auth.request, PolicyTransitionRequest)
        or type(auth.request) is not PolicyTransitionRequest
        or type(auth.signatures) is not tuple
        or type(getattr(auth, "intent_co_signatures", ())) is not tuple
    ):
        return _reject(
            Phase5DenialReason.POLICY_TRANSITION_DENIED,
            "MALFORMED_POLICY_TRANSITION_AUTH",
            trigger_containment=True,
        )

    req = auth.request
    if (
        not is_non_empty_str(req.transition_id)
        or not is_non_empty_str(req.wallet_id)
        or not is_non_bool_int(req.expected_state_seq)
        or req.expected_state_seq < 0
        or not is_non_bool_int(req.expected_policy_epoch)
        or req.expected_policy_epoch < 1
        or not is_non_bool_int(req.target_policy_epoch)
        or req.target_policy_epoch < 1
        or (
            req.new_policy is not None
            and not isinstance(req.new_policy, WalletPolicyConfig)
        )
        or type(req.add_intent_approvers) is not tuple
        or type(req.revoke_intent_approver_ids) is not tuple
        or type(req.add_recovery_approvers) is not tuple
        or type(req.revoke_recovery_approver_ids) is not tuple
        or type(req.revoke_pubkeys_hex) is not tuple
        or (
            req.new_intent_min_quorum is not None
            and not is_non_bool_int(req.new_intent_min_quorum)
        )
        or (
            req.new_recovery_min_quorum is not None
            and not is_non_bool_int(req.new_recovery_min_quorum)
        )
        or type(req.allow_threshold_reduction) is not bool
        or not is_non_bool_int(req.issued_at_ms)
        or req.issued_at_ms < 0
        or not is_non_bool_int(req.expires_at_ms)
        or req.expires_at_ms < req.issued_at_ms
    ):
        return _reject(
            Phase5DenialReason.POLICY_TRANSITION_DENIED,
            "MALFORMED_POLICY_TRANSITION_REQUEST",
            trigger_containment=True,
        )

    if req.new_policy is not None and req.new_policy.allow_geometric_veto:
        return _reject(
            Phase5DenialReason.POLICY_TRANSITION_DENIED,
            "TELEMETRY_VETO_FORBIDDEN",
            trigger_containment=True,
        )

    btc_keys = frozenset(
        k.strip().lower() for k in known_bitcoin_pubkeys if type(k) is str and k
    )
    try:
        if req.new_policy is not None:
            policy_from_snapshot(policy_to_snapshot(req.new_policy))
        commitment = quorum_policy_transition_commitment_bytes(req)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return _reject(
            Phase5DenialReason.POLICY_TRANSITION_DENIED,
            "INVALID_POLICY_TRANSITION_PAYLOAD",
        )
    batch = _verify_quorum_signatures(
        auth.signatures,
        commitment,
        approvers_by_id=recovery_verifier._approvers,
        min_quorum=recovery_verifier.min_quorum,
        required_quorum_approvals=recovery_verifier.min_quorum,
        disallowed_pubkeys=(
            recovery_verifier.disallowed_pubkeys
            | frozenset(intent_verifier.registered_pubkeys)
            | btc_keys
            | frozenset(k.strip().lower() for k in current_policy.enrolled_pq_pubkeys)
            | frozenset(
                k.strip().lower() for k in current_policy.enrolled_classical_pubkeys
            )
        ),
        revoked_approver_ids=recovery_verifier.revoked_approver_ids,
        revoked_pubkeys=recovery_verifier.revoked_pubkeys,
        registered_pubkeys=recovery_verifier._registered_pubkeys,
        require_pq_only=recovery_verifier.require_pq_only,
    )
    if not batch.ok:
        return _reject(
            (
                batch.reason
                if batch.reason
                in (
                    Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT,
                    Phase5DenialReason.INTENT_APPROVER_REVOKED,
                    Phase5DenialReason.PQ_APPROVER_REQUIRED,
                )
                else Phase5DenialReason.POLICY_TRANSITION_DENIED
            ),
            batch.detail or "POLICY_TRANSITION_QUORUM_FAILED",
            trigger_containment=batch.trigger_containment,
        )

    need_coauth = bool(
        require_cross_domain_coauth
        or current_policy.require_cross_domain_policy_transition
    )
    if need_coauth:
        co_commitment = quorum_policy_coauth_commitment_bytes(req)
        co_batch = _verify_quorum_signatures(
            auth.intent_co_signatures,
            co_commitment,
            approvers_by_id=intent_verifier._approvers,
            min_quorum=intent_verifier.min_quorum,
            required_quorum_approvals=intent_verifier.min_quorum,
            disallowed_pubkeys=(
                intent_verifier.disallowed_pubkeys
                | frozenset(recovery_verifier.registered_pubkeys)
                | btc_keys
                | frozenset(k.strip().lower() for k in current_policy.enrolled_pq_pubkeys)
                | frozenset(
                    k.strip().lower()
                    for k in current_policy.enrolled_classical_pubkeys
                )
            ),
            revoked_approver_ids=intent_verifier.revoked_approver_ids,
            revoked_pubkeys=intent_verifier.revoked_pubkeys,
            registered_pubkeys=intent_verifier._registered_pubkeys,
            require_pq_only=intent_verifier.require_pq_only,
        )
        if not co_batch.ok:
            return _reject(
                (
                    co_batch.reason
                    if co_batch.reason
                    in (
                        Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT,
                        Phase5DenialReason.INTENT_APPROVER_REVOKED,
                        Phase5DenialReason.PQ_APPROVER_REQUIRED,
                    )
                    else Phase5DenialReason.POLICY_TRANSITION_DENIED
                ),
                f"CROSS_DOMAIN_INTENT_COAUTH_REQUIRED:{co_batch.detail or 'QUORUM'}",
                trigger_containment=co_batch.trigger_containment,
            )

    if integrity_compromised:
        return _reject(
            Phase5DenialReason.CONTAINMENT_ACTIVE,
            "INTEGRITY_REMEDIATION_REQUIRED_BEFORE_POLICY_TRANSITION",
        )
    if req.wallet_id != wallet_id:
        return _reject(
            Phase5DenialReason.POLICY_TRANSITION_DENIED, "WALLET_ID_MISMATCH"
        )
    if req.transition_id in set(consumed_transition_ids):
        return _reject(
            Phase5DenialReason.POLICY_ROLLBACK_OR_STALE, "TRANSITION_ID_REPLAYED"
        )
    if req.expected_state_seq != current_state_seq:
        return _reject(
            Phase5DenialReason.POLICY_ROLLBACK_OR_STALE, "STATE_SEQ_MISMATCH"
        )
    if (
        req.expected_policy_epoch != current_policy_epoch
        or req.target_policy_epoch != current_policy_epoch + 1
    ):
        return _reject(
            Phase5DenialReason.POLICY_ROLLBACK_OR_STALE,
            "POLICY_EPOCH_NOT_MONOTONIC_NEXT",
        )
    if (
        not is_non_bool_int(current_time_ms)
        or current_time_ms < req.issued_at_ms
        or current_time_ms > req.expires_at_ms
    ):
        return _reject(
            Phase5DenialReason.POLICY_ROLLBACK_OR_STALE, "POLICY_TRANSITION_EXPIRED"
        )

    next_policy = req.new_policy if req.new_policy is not None else current_policy
    if next_policy.min_policy_version < current_policy.min_policy_version:
        return _reject(
            Phase5DenialReason.POLICY_ROLLBACK_OR_STALE,
            "POLICY_VERSION_DOWNGRADE_FORBIDDEN",
        )
    if current_policy.require_pq_approvers and not next_policy.require_pq_approvers:
        return _reject(
            Phase5DenialReason.POLICY_ROLLBACK_OR_STALE,
            "PQ_APPROVERS_CANNOT_BE_DISABLED",
        )
    if (
        current_policy.require_pq_approvers or next_policy.require_pq_approvers
    ) and current_policy.require_pq_hybrid and not next_policy.require_pq_hybrid:
        return _reject(
            Phase5DenialReason.POLICY_ROLLBACK_OR_STALE,
            "PQ_HYBRID_CANNOT_BE_DISABLED",
        )
    if (
        current_policy.require_cross_domain_policy_transition
        and not next_policy.require_cross_domain_policy_transition
    ) or (
        current_policy.require_cross_domain_remediation
        and not next_policy.require_cross_domain_remediation
    ):
        return _reject(
            Phase5DenialReason.POLICY_ROLLBACK_OR_STALE,
            "KAPPA2_CROSS_DOMAIN_LOCK_CANNOT_BE_RELAXED",
        )
    if (containment_active or current_policy.require_pq_approvers) and (
        (
            current_policy.enforce_enrolled_pubkeys
            and not next_policy.enforce_enrolled_pubkeys
        )
        or (
            current_policy.require_hybrid_binding
            and not next_policy.require_hybrid_binding
        )
        or (
            current_policy.require_bound_inputs
            and not next_policy.require_bound_inputs
        )
        or (
            current_policy.require_explicit_eval_time
            and not next_policy.require_explicit_eval_time
        )
    ):
        return _reject(
            Phase5DenialReason.POLICY_ROLLBACK_OR_STALE,
            "CFR_SECURITY_LOCK_CANNOT_BE_RELAXED",
        )
    if containment_active:
        relaxed = (
            next_policy.max_spend_sats > current_policy.max_spend_sats
            or next_policy.daily_velocity_limit_sats
            > current_policy.daily_velocity_limit_sats
            or next_policy.max_fee_sats > current_policy.max_fee_sats
            or next_policy.max_fee_rate_sat_vb > current_policy.max_fee_rate_sat_vb
            or next_policy.max_age_ms > current_policy.max_age_ms
            or (
                current_policy.forbid_address_reuse
                and not next_policy.forbid_address_reuse
            )
            or (
                current_policy.forbid_quantum_exposed_scripts
                and not next_policy.forbid_quantum_exposed_scripts
            )
            or (current_policy.require_pq_hybrid and not next_policy.require_pq_hybrid)
        )
        if relaxed:
            return _reject(
                Phase5DenialReason.POLICY_TRANSITION_DENIED,
                "CONTAINMENT_BLOCKS_POLICY_RELAXATION",
            )

    revoked_ids: Set[str] = set(
        intent_verifier.revoked_approver_ids | recovery_verifier.revoked_approver_ids
    )
    revoked_pks: Set[str] = set(
        intent_verifier.revoked_pubkeys | recovery_verifier.revoked_pubkeys
    )
    intent_map: Dict[str, RegisteredApprover] = {
        a.approver_id: a for a in intent_verifier.registered_approvers
    }
    recovery_map: Dict[str, RegisteredApprover] = {
        a.approver_id: a for a in recovery_verifier.registered_approvers
    }

    for pk_raw in req.revoke_pubkeys_hex:
        if type(pk_raw) is not str or not pk_raw.strip():
            return _reject(
                Phase5DenialReason.POLICY_TRANSITION_DENIED, "INVALID_REVOKED_PUBKEY"
            )
        pk = pk_raw.strip().lower()
        revoked_pks.add(pk)
        for aid, app in list(intent_map.items()):
            if app.pubkey_hex == pk:
                revoked_ids.add(aid)
                intent_map.pop(aid)
        for aid, app in list(recovery_map.items()):
            if app.pubkey_hex == pk:
                revoked_ids.add(aid)
                recovery_map.pop(aid)

    for aid_raw in req.revoke_intent_approver_ids:
        if type(aid_raw) is not str or not aid_raw.strip():
            return _reject(
                Phase5DenialReason.POLICY_TRANSITION_DENIED, "INVALID_REVOKED_ID"
            )
        aid = aid_raw.strip()
        revoked_ids.add(aid)
        removed = intent_map.pop(aid, None)
        if removed is not None:
            revoked_pks.add(removed.pubkey_hex)

    for aid_raw in req.revoke_recovery_approver_ids:
        if type(aid_raw) is not str or not aid_raw.strip():
            return _reject(
                Phase5DenialReason.POLICY_TRANSITION_DENIED, "INVALID_REVOKED_ID"
            )
        aid = aid_raw.strip()
        revoked_ids.add(aid)
        removed = recovery_map.pop(aid, None)
        if removed is not None:
            revoked_pks.add(removed.pubkey_hex)

    for app in req.add_intent_approvers:
        if not isinstance(app, RegisteredApprover):
            return _reject(
                Phase5DenialReason.POLICY_TRANSITION_DENIED, "INVALID_APPROVER_ITEM"
            )
        if app.approver_id in revoked_ids or app.pubkey_hex in revoked_pks:
            return _reject(
                Phase5DenialReason.REVOKED_CREDENTIAL_OR_KEY,
                "CANNOT_REREGISTER_REVOKED_CREDENTIAL_OR_KEY",
            )
        if app.approver_id in intent_map or app.pubkey_hex in {
            a.pubkey_hex for a in intent_map.values()
        }:
            return _reject(
                Phase5DenialReason.POLICY_TRANSITION_DENIED, "DUPLICATE_INTENT_APPROVER"
            )
        if app.pubkey_hex in btc_keys:
            return _reject(
                Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT,
                "BITCOIN_KEY_CANNOT_BE_INTENT_APPROVER",
                trigger_containment=True,
            )
        intent_map[app.approver_id] = app

    for app in req.add_recovery_approvers:
        if not isinstance(app, RegisteredApprover):
            return _reject(
                Phase5DenialReason.POLICY_TRANSITION_DENIED, "INVALID_APPROVER_ITEM"
            )
        if app.approver_id in revoked_ids or app.pubkey_hex in revoked_pks:
            return _reject(
                Phase5DenialReason.REVOKED_CREDENTIAL_OR_KEY,
                "CANNOT_REREGISTER_REVOKED_RECOVERY_CREDENTIAL_OR_KEY",
            )
        if app.approver_id in recovery_map or app.pubkey_hex in {
            a.pubkey_hex for a in recovery_map.values()
        }:
            return _reject(
                Phase5DenialReason.POLICY_TRANSITION_DENIED,
                "DUPLICATE_RECOVERY_APPROVER",
            )
        if app.pubkey_hex in btc_keys:
            return _reject(
                Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT,
                "BITCOIN_KEY_CANNOT_BE_RECOVERY_APPROVER",
                trigger_containment=True,
            )
        recovery_map[app.approver_id] = app

    intent_pubkeys = {a.pubkey_hex for a in intent_map.values()}
    recovery_pubkeys = {a.pubkey_hex for a in recovery_map.values()}
    if intent_pubkeys & recovery_pubkeys or intent_map.keys() & recovery_map.keys():
        return _reject(
            Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT,
            "INTENT_AND_RECOVERY_DOMAINS_MUST_REMAIN_DISJOINT",
            trigger_containment=True,
        )
    if next_policy.require_pq_approvers:
        if any(
            a.algorithm not in POST_QUANTUM_INTENT_ALGORITHMS
            for a in intent_map.values()
        ) or any(
            a.algorithm not in POST_QUANTUM_INTENT_ALGORITHMS
            for a in recovery_map.values()
        ):
            return _reject(
                Phase5DenialReason.PQ_APPROVER_REQUIRED,
                "NEXT_POLICY_REQUIRES_PQ_APPROVERS",
            )
    next_enrolled_pks = {
        k.strip().lower()
        for k in (
            *next_policy.enrolled_pq_pubkeys,
            *next_policy.enrolled_classical_pubkeys,
        )
        if type(k) is str and k.strip()
    }
    if next_enrolled_pks & revoked_pks:
        return _reject(
            Phase5DenialReason.REVOKED_CREDENTIAL_OR_KEY,
            "CANNOT_ENROLL_REVOKED_WALLET_KEY",
        )
    if next_enrolled_pks & (intent_pubkeys | recovery_pubkeys):
        return _reject(
            Phase5DenialReason.INTENT_SIGNER_NOT_INDEPENDENT,
            "ENROLLED_WALLET_KEYS_MUST_REMAIN_DISJOINT_FROM_APPROVERS",
            trigger_containment=True,
        )

    next_i_quorum = (
        req.new_intent_min_quorum
        if req.new_intent_min_quorum is not None
        else intent_verifier.min_quorum
    )
    next_r_quorum = (
        req.new_recovery_min_quorum
        if req.new_recovery_min_quorum is not None
        else recovery_verifier.min_quorum
    )
    if (
        next_i_quorum < min_intent_quorum_floor
        or next_r_quorum < min_recovery_quorum_floor
    ):
        return _reject(
            Phase5DenialReason.UNAUTHORIZED_THRESHOLD_REDUCTION,
            "THRESHOLD_BELOW_POLICY_FLOOR",
        )
    if (
        next_i_quorum < intent_verifier.min_quorum
        or next_r_quorum < recovery_verifier.min_quorum
    ) and (not req.allow_threshold_reduction or containment_active):
        return _reject(
            Phase5DenialReason.UNAUTHORIZED_THRESHOLD_REDUCTION,
            "THRESHOLD_REDUCTION_NOT_AUTHORIZED",
        )
    if not intent_map or next_i_quorum > len(intent_map):
        return _reject(
            Phase5DenialReason.POLICY_TRANSITION_DENIED,
            "INTENT_QUORUM_EXCEEDS_ACTIVE_MEMBERS",
        )
    if not recovery_map or next_r_quorum > len(recovery_map):
        return _reject(
            Phase5DenialReason.POLICY_TRANSITION_DENIED,
            "RECOVERY_QUORUM_EXCEEDS_ACTIVE_MEMBERS",
        )

    return PolicyTransitionPlan(
        approved=True,
        reason=Phase5DenialReason.NONE,
        detail="APPROVED",
        trigger_containment=False,
        new_policy=next_policy,
        next_intent_approvers=tuple(
            sorted(intent_map.values(), key=lambda a: a.approver_id)
        ),
        next_intent_min_quorum=next_i_quorum,
        next_recovery_approvers=tuple(
            sorted(recovery_map.values(), key=lambda a: a.approver_id)
        ),
        next_recovery_min_quorum=next_r_quorum,
        next_revoked_ids=tuple(sorted(revoked_ids)),
        next_revoked_pubkeys=tuple(sorted(revoked_pks)),
    )
