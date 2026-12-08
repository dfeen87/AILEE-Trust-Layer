# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Standards-based Post-Quantum Hybrid Cryptographic Authorization (Phase 3).

Integrates NIST standardized primitives from maintained implementations:
  - ML-DSA (NIST FIPS 204): ML-DSA-44, ML-DSA-65, ML-DSA-87 via `cryptography`
  - SLH-DSA (NIST FIPS 205): SLH-DSA-SHA2-128s/128f via OpenSSL >= 3.5
  - ML-KEM (NIST FIPS 203): ML-KEM-768/1024 via `cryptography` (transport channel ONLY)

Enforces dual authorization V_H(m, sigma_c, sigma_pq) = V_C(m, sigma_c) & V_PQ(m, sigma_pq)
with canonical domain-separated binding over both public keys, network, epoch, and intent.
Wallet-level hybrid verification does NOT alter Bitcoin L1 consensus rules.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Tuple

from .contracts import NetworkMode


class UnsupportedPQCBackendError(RuntimeError):
    """Raised fail-closed when a requested FIPS 203/204/205 backend is unavailable."""


class PQSignatureAlgorithm(str, Enum):
    ML_DSA_44 = "ML-DSA-44"
    ML_DSA_65 = "ML-DSA-65"
    ML_DSA_87 = "ML-DSA-87"
    SLH_DSA_SHA2_128S = "SLH-DSA-SHA2-128s"
    SLH_DSA_SHA2_128F = "SLH-DSA-SHA2-128f"


class MLKEMAlgorithm(str, Enum):
    ML_KEM_768 = "ML-KEM-768"
    ML_KEM_1024 = "ML-KEM-1024"


MLDSA_PUBKEY_SIZES = {
    PQSignatureAlgorithm.ML_DSA_44: 1312,
    PQSignatureAlgorithm.ML_DSA_65: 1952,
    PQSignatureAlgorithm.ML_DSA_87: 2592,
}
MLDSA_SPKI_PREFIXES = {
    PQSignatureAlgorithm.ML_DSA_44: bytes.fromhex(
        "30820532300b06096086480165030403110382052100"
    ),
    PQSignatureAlgorithm.ML_DSA_65: bytes.fromhex(
        "308207b2300b0609608648016503040312038207a100"
    ),
    PQSignatureAlgorithm.ML_DSA_87: bytes.fromhex(
        "30820a32300b060960864801650304031303820a2100"
    ),
}
MAX_PQ_MESSAGE_BYTES = 1_048_576
MAX_PQ_SIGNATURE_BYTES = 65_536
MAX_PQ_PUBKEY_BYTES = 16_384


def expected_mldsa_pubkey_bytes(algorithm: PQSignatureAlgorithm) -> Optional[int]:
    """Return expected raw public key byte size for FIPS 204 ML-DSA variants."""
    return MLDSA_PUBKEY_SIZES.get(algorithm)


def _is_safe_openssl_binary(path_str: str) -> bool:
    p = Path(path_str)
    if not p.is_absolute() or not p.is_file() or not os.access(str(p), os.X_OK):
        return False
    return True


def _find_pqc_openssl() -> Optional[str]:
    """Locate an absolute OpenSSL >= 3.5 binary supporting SLH-DSA."""
    candidates = []
    env_bin = os.environ.get("OPENSSL_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        candidates.append(env_bin)
    for extra in (
        "/usr/local/openssl-3.5/bin/openssl",
        "/usr/local/bin/openssl",
        "/opt/homebrew/opt/openssl@3/bin/openssl",
        "/usr/local/opt/openssl@3/bin/openssl",
        "/Users/donfeeney/miniforge3/bin/openssl",
        "/usr/bin/openssl",
    ):
        if Path(extra).is_file() and extra not in candidates:
            candidates.append(extra)
    which_ssl = shutil.which("openssl")
    if which_ssl and which_ssl not in candidates:
        candidates.append(which_ssl)
    for path in candidates:
        if not _is_safe_openssl_binary(path):
            continue
        try:
            out = subprocess.check_output(
                [path, "list", "-signature-algorithms"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
            if "SLH-DSA-SHA2-128s" in out:
                return path
        except Exception:
            continue
    return None


def _length_prefixed(chunks: Tuple[bytes, ...]) -> bytes:
    """Ambiguity-free length-prefixed canonical binary framing."""
    parts = []
    for chunk in chunks:
        parts.append(len(chunk).to_bytes(4, "big"))
        parts.append(chunk)
    return b"".join(parts)


@dataclass(frozen=True)
class HybridBindingContext:
    network: NetworkMode
    tx_commitment_bytes: bytes
    classical_alg: str
    pq_alg: PQSignatureAlgorithm
    classical_pubkey_bytes: bytes
    pq_pubkey_bytes: bytes
    policy_epoch: int
    intent_digest_hex: str

    def canonical_message(self) -> bytes:
        """Canonical message bound identically to both classical and PQ signatures.

        Includes both public keys, network, algorithm identifiers, epoch, and
        intent digest so signature substitution, downgrade, and cross-protocol
        replay fail verification.
        """
        if self.network not in (NetworkMode.REGTEST, NetworkMode.TESTNET):
            raise ValueError("Hybrid binding permits simulated regtest/testnet only")
        framed = _length_prefixed(
            (
                b"ailee-btc-hybrid-auth/v1",
                self.network.value.encode("ascii"),
                self.tx_commitment_bytes,
                self.classical_alg.encode("ascii"),
                self.pq_alg.value.encode("ascii"),
                hashlib.sha256(self.classical_pubkey_bytes).digest(),
                hashlib.sha256(self.pq_pubkey_bytes).digest(),
                int(self.policy_epoch).to_bytes(8, "big", signed=False),
                self.intent_digest_hex.encode("ascii"),
            )
        )
        return hashlib.sha256(framed).digest()


@dataclass(frozen=True)
class HybridAuthorizationResult:
    authorized: bool
    classical_valid: bool
    pq_valid: bool
    reason: str
    canonical_binding_hex: str
    wallet_local_enforcement_only: bool = True
    prevents_onchain_exposed_key_spend: bool = False


class PQKeyPair:
    """Standards-backed FIPS 204 (ML-DSA) or FIPS 205 (SLH-DSA) signing key."""

    def __init__(
        self,
        algorithm: PQSignatureAlgorithm,
        *,
        openssl_bin: Optional[str] = None,
    ) -> None:
        self.algorithm = algorithm
        self._mldsa_priv: Optional[object] = None
        self._openssl_priv_pem: Optional[bytes] = None
        self._slh_priv_pem: Optional[bytes] = None
        self._slh_pub_pem: Optional[bytes] = None
        self._openssl_bin: Optional[str] = None

        if algorithm in (
            PQSignatureAlgorithm.ML_DSA_44,
            PQSignatureAlgorithm.ML_DSA_65,
            PQSignatureAlgorithm.ML_DSA_87,
        ):
            try:
                from cryptography.hazmat.primitives.asymmetric import mldsa
            except ImportError:
                ssl_bin = (
                    openssl_bin
                    if openssl_bin is not None and _is_safe_openssl_binary(openssl_bin)
                    else _find_pqc_openssl()
                )
                if ssl_bin is None:
                    raise UnsupportedPQCBackendError(
                        "cryptography.hazmat.primitives.asymmetric.mldsa and "
                        "OpenSSL >= 3.5 ML-DSA support unavailable"
                    )
                self._openssl_bin = ssl_bin
                expected_len = MLDSA_PUBKEY_SIZES[algorithm]
                prefix = MLDSA_SPKI_PREFIXES[algorithm]
                with tempfile.TemporaryDirectory() as tmp:
                    priv_p = Path(tmp) / "mldsa_priv.pem"
                    pub_der_p = Path(tmp) / "mldsa_pub.der"
                    subprocess.run(
                        [
                            ssl_bin,
                            "genpkey",
                            "-algorithm",
                            algorithm.value,
                            "-out",
                            str(priv_p),
                        ],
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
                    der_bytes = pub_der_p.read_bytes()
                    if not der_bytes.startswith(prefix) or len(der_bytes) != (
                        len(prefix) + expected_len
                    ):
                        raise UnsupportedPQCBackendError(
                            f"Unexpected SPKI DER layout for {algorithm.value}"
                        )
                    self._openssl_priv_pem = priv_p.read_bytes()
                    self.public_key_bytes = der_bytes[len(prefix) :]
                return
            cls_map = {
                PQSignatureAlgorithm.ML_DSA_44: mldsa.MLDSA44PrivateKey,
                PQSignatureAlgorithm.ML_DSA_65: mldsa.MLDSA65PrivateKey,
                PQSignatureAlgorithm.ML_DSA_87: mldsa.MLDSA87PrivateKey,
            }
            priv = cls_map[algorithm].generate()
            self._mldsa_priv = priv
            self.public_key_bytes: bytes = priv.public_key().public_bytes_raw()
        else:
            ssl_bin = (
                openssl_bin
                if openssl_bin is not None and _is_safe_openssl_binary(openssl_bin)
                else _find_pqc_openssl()
            )
            if ssl_bin is None:
                raise UnsupportedPQCBackendError(
                    "OpenSSL >= 3.5 with SLH-DSA support not found"
                )
            self._openssl_bin = ssl_bin
            with tempfile.TemporaryDirectory() as tmp:
                priv_p = Path(tmp) / "slh_priv.pem"
                pub_p = Path(tmp) / "slh_pub.pem"
                subprocess.run(
                    [
                        ssl_bin,
                        "genpkey",
                        "-algorithm",
                        algorithm.value,
                        "-out",
                        str(priv_p),
                    ],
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
                        "-out",
                        str(pub_p),
                    ],
                    check=True,
                    capture_output=True,
                )
                self._slh_priv_pem = priv_p.read_bytes()
                self._slh_pub_pem = pub_p.read_bytes()
                self.public_key_bytes = self._slh_pub_pem

    def sign(self, message: bytes) -> bytes:
        if self._mldsa_priv is not None:
            return bytes(self._mldsa_priv.sign(message))  # type: ignore[attr-defined]
        priv_pem = self._openssl_priv_pem or self._slh_priv_pem
        assert self._openssl_bin is not None and priv_pem is not None
        with tempfile.TemporaryDirectory() as tmp:
            priv_p = Path(tmp) / "priv.pem"
            msg_p = Path(tmp) / "msg.bin"
            sig_p = Path(tmp) / "sig.bin"
            priv_p.write_bytes(priv_pem)
            msg_p.write_bytes(message)
            subprocess.run(
                [
                    self._openssl_bin,
                    "pkeyutl",
                    "-sign",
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


class StandardsPQVerifier:
    """Fail-closed FIPS 204 / FIPS 205 verifier implementing PQVerifierProtocol."""

    def __init__(self, *, openssl_bin: Optional[str] = None) -> None:
        self._openssl_bin = (
            openssl_bin
            if openssl_bin is not None and _is_safe_openssl_binary(openssl_bin)
            else _find_pqc_openssl()
        )

    def verify(
        self, algorithm: str, message: bytes, pubkey_hex: str, signature_hex: str
    ) -> bool:
        if (
            type(message) is not bytes
            or len(message) > MAX_PQ_MESSAGE_BYTES
            or type(pubkey_hex) is not str
            or type(signature_hex) is not str
        ):
            return False
        try:
            alg = PQSignatureAlgorithm(algorithm)
            pub_bytes = bytes.fromhex(pubkey_hex)
            sig_bytes = bytes.fromhex(signature_hex)
        except ValueError:
            return False
        if (
            not pub_bytes
            or len(pub_bytes) > MAX_PQ_PUBKEY_BYTES
            or not sig_bytes
            or len(sig_bytes) > MAX_PQ_SIGNATURE_BYTES
        ):
            return False

        if alg in (
            PQSignatureAlgorithm.ML_DSA_44,
            PQSignatureAlgorithm.ML_DSA_65,
            PQSignatureAlgorithm.ML_DSA_87,
        ):
            try:
                from cryptography.hazmat.primitives.asymmetric import mldsa

                pub_cls = {
                    PQSignatureAlgorithm.ML_DSA_44: mldsa.MLDSA44PublicKey,
                    PQSignatureAlgorithm.ML_DSA_65: mldsa.MLDSA65PublicKey,
                    PQSignatureAlgorithm.ML_DSA_87: mldsa.MLDSA87PublicKey,
                }[alg]
                pub = pub_cls.from_public_bytes(pub_bytes)
                pub.verify(sig_bytes, message)
                return True
            except ImportError:
                pass
            except Exception:
                return False

            if self._openssl_bin is None or len(pub_bytes) != MLDSA_PUBKEY_SIZES[alg]:
                return False
            try:
                der_bytes = MLDSA_SPKI_PREFIXES[alg] + pub_bytes
                with tempfile.TemporaryDirectory() as tmp:
                    pub_p = Path(tmp) / "pub.der"
                    msg_p = Path(tmp) / "msg.bin"
                    sig_p = Path(tmp) / "sig.bin"
                    pub_p.write_bytes(der_bytes)
                    msg_p.write_bytes(message)
                    sig_p.write_bytes(sig_bytes)
                    proc = subprocess.run(
                        [
                            self._openssl_bin,
                            "pkeyutl",
                            "-verify",
                            "-pubin",
                            "-keyform",
                            "DER",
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

        if self._openssl_bin is None:
            return False
        try:
            with tempfile.TemporaryDirectory() as tmp:
                pub_p = Path(tmp) / "pub.pem"
                msg_p = Path(tmp) / "msg.bin"
                sig_p = Path(tmp) / "sig.bin"
                pub_p.write_bytes(pub_bytes)
                msg_p.write_bytes(message)
                sig_p.write_bytes(sig_bytes)
                proc = subprocess.run(
                    [
                        self._openssl_bin,
                        "pkeyutl",
                        "-verify",
                        "-pubin",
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


class HybridDualAuthorizer:
    """Enforces V_H(m, sigma_c, sigma_pq) = V_C(m, sigma_c) & V_PQ(m, sigma_pq)."""

    def __init__(
        self,
        classical_verify_fn: object,
        pq_verifier: StandardsPQVerifier,
        allowed_pq_algorithms: Tuple[PQSignatureAlgorithm, ...] = (
            PQSignatureAlgorithm.ML_DSA_65,
            PQSignatureAlgorithm.ML_DSA_87,
            PQSignatureAlgorithm.SLH_DSA_SHA2_128S,
            PQSignatureAlgorithm.SLH_DSA_SHA2_128F,
        ),
    ) -> None:
        self._classical_verify_fn = classical_verify_fn
        self._pq_verifier = pq_verifier
        self._allowed_pq = frozenset(allowed_pq_algorithms)

    def verify_hybrid(
        self,
        context: HybridBindingContext,
        classical_sig_hex: str,
        pq_sig_hex: str,
        *,
        claimed_pq_alg: PQSignatureAlgorithm,
    ) -> HybridAuthorizationResult:
        if (
            claimed_pq_alg not in self._allowed_pq
            or claimed_pq_alg is not context.pq_alg
        ):
            return HybridAuthorizationResult(
                authorized=False,
                classical_valid=False,
                pq_valid=False,
                reason="ALGORITHM_DOWNGRADE_OR_MISMATCH",
                canonical_binding_hex="",
            )
        try:
            msg = context.canonical_message()
        except ValueError:
            return HybridAuthorizationResult(
                authorized=False,
                classical_valid=False,
                pq_valid=False,
                reason="INVALID_HYBRID_CONTEXT",
                canonical_binding_hex="",
            )
        msg_hex = msg.hex()

        v_c = bool(
            self._classical_verify_fn(  # type: ignore[operator]
                msg, context.classical_pubkey_bytes.hex(), classical_sig_hex
            )
        )
        v_pq = self._pq_verifier.verify(
            context.pq_alg.value, msg, context.pq_pubkey_bytes.hex(), pq_sig_hex
        )
        if not v_c and not v_pq:
            reason = "BOTH_SIGNATURES_INVALID"
        elif not v_c:
            reason = "CLASSICAL_SIGNATURE_INVALID"
        elif not v_pq:
            reason = "PQ_SIGNATURE_INVALID"
        else:
            reason = "HYBRID_DUAL_AUTHORIZED_LOCAL_ONLY"

        return HybridAuthorizationResult(
            authorized=(v_c and v_pq),
            classical_valid=v_c,
            pq_valid=v_pq,
            reason=reason,
            canonical_binding_hex=msg_hex,
        )


class MLKEMSupportingChannel:
    """FIPS 203 ML-KEM + HKDF-SHA256 + AES-256-GCM transport channel for PSBT/intent.

    Used ONLY to protect supporting wallet-to-cosigner communication channels;
    NEVER a substitute for Bitcoin transaction signatures.
    """

    def __init__(self, algorithm: MLKEMAlgorithm = MLKEMAlgorithm.ML_KEM_768) -> None:
        try:
            from cryptography.hazmat.primitives.asymmetric import mlkem
        except ImportError as exc:
            raise UnsupportedPQCBackendError(
                "cryptography.hazmat.primitives.asymmetric.mlkem unavailable"
            ) from exc
        self.algorithm = algorithm
        cls_map = {
            MLKEMAlgorithm.ML_KEM_768: mlkem.MLKEM768PrivateKey,
            MLKEMAlgorithm.ML_KEM_1024: mlkem.MLKEM1024PrivateKey,
        }
        self._priv = cls_map[algorithm].generate()
        self.encapsulation_key_bytes: bytes = self._priv.public_key().public_bytes_raw()

    def seal_for_recipient(
        self, recipient_ek_bytes: bytes, plaintext: bytes, associated_data: bytes
    ) -> Tuple[bytes, bytes, bytes]:
        """Encapsulate shared secret and AEAD-encrypt payload -> (kem_ct, nonce, aead_ct)."""
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import mlkem
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF

        pub_cls = (
            mlkem.MLKEM768PublicKey
            if self.algorithm is MLKEMAlgorithm.ML_KEM_768
            else mlkem.MLKEM1024PublicKey
        )
        ek = pub_cls.from_public_bytes(recipient_ek_bytes)
        shared_secret, kem_ct = ek.encapsulate()
        aes_key = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=b"ailee-mlkem-psbt-channel/v1",
        ).derive(shared_secret)
        nonce = os.urandom(12)
        aead_ct = AESGCM(aes_key).encrypt(nonce, plaintext, associated_data)
        return kem_ct, nonce, aead_ct

    def open_sealed(
        self, kem_ct: bytes, nonce: bytes, aead_ct: bytes, associated_data: bytes
    ) -> bytes:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF

        shared_secret = self._priv.decapsulate(kem_ct)
        aes_key = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=b"ailee-mlkem-psbt-channel/v1",
        ).derive(shared_secret)
        return AESGCM(aes_key).decrypt(nonce, aead_ct, associated_data)
