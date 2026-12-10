# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Multi-process IPC, cross-runtime verification, and signer custody boundary (Phase 6).

Separates Domain A (wallet host / governor), Domain B (Node.js independent
approval & raw-tx/PSBT verification daemon), isolated Continuity Witness daemons
(AF_UNIX IPC owning separate keys & storage), an isolated Signer Custody daemon
(AF_UNIX IPC boundary matching hardware HSM / enclave interface), and pure Rust +
Node.js + Python unanimous verification (`CrossRuntimeVerifier`).

Software process separation runs on localhost for offline validation. It does NOT
constitute hardware-rooted attestation or independent production custody by itself.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import ssl
import subprocess
import base64
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

from ailee.domains.wallet_governance.contracts import (
    NetworkMode,
    WalletCandidateTx,
    WalletPolicyConfig,
    compute_inputs_commitment_hex,
    compute_outputs_commitment_hex,
)
from ailee.domains.wallet_governance.layers import Secp256k1EcdsaVerifier
from ailee.domains.wallet_governance.persistence import (
    ContinuityCheckpoint,
    ContinuityWitnessProtocol,
    FileContinuityWitness,
    WalletStateIntegrityError,
    policy_to_snapshot,
)
from ailee.domains.wallet_governance.pqc_hybrid import (
    PQKeyPair,
    PQSignatureAlgorithm,
    StandardsPQVerifier,
)
from ailee.domains.wallet_governance.trust_separation import (
    IntentApprovalAlgorithm,
    IntentApprovalSignature,
    PolicyTransitionRequest,
    QuorumAuthenticatedIntent,
    QuorumRecoveryAuthorization,
    RegisteredApprover,
    _verify_asymmetric_signature,
    quorum_intent_commitment_bytes,
)

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[2]
_PACKAGED_NODE_DAEMON_SCRIPT = PACKAGE_DIR / "domain_b_approver_daemon.mjs"
_REPO_NODE_DAEMON_SCRIPT = REPO_ROOT / "scripts" / "domain_b_approver_daemon.mjs"
NODE_DAEMON_SCRIPT = (
    _PACKAGED_NODE_DAEMON_SCRIPT
    if _PACKAGED_NODE_DAEMON_SCRIPT.is_file()
    else _REPO_NODE_DAEMON_SCRIPT
)
SECURE_ENCLAVE_SIGNER_SCRIPT = REPO_ROOT / "scripts" / "phase6_secure_enclave_signer.swift"
AUTH_TOKEN_ENV_VAR = "AILEE_IPC_AUTH_TOKEN_HEX"
RUST_VERIFIER_BIN_ENV_VAR = "AILEE_RUST_VERIFIER_BIN"
NODE_DAEMON_SCRIPT_ENV_VAR = "AILEE_NODE_DAEMON_SCRIPT"


def find_node_daemon_script() -> Optional[Path]:
    """Locate the Domain B Node.js verifier script from env, package, or repo."""
    env_override = os.environ.get(NODE_DAEMON_SCRIPT_ENV_VAR)
    candidates: List[Path] = []
    if env_override:
        candidates.append(Path(env_override).expanduser())
    candidates.extend([_PACKAGED_NODE_DAEMON_SCRIPT, _REPO_NODE_DAEMON_SCRIPT])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def find_rust_verifier_binary() -> Optional[Path]:
    """Locate the compiled Rust `ailee_commitment_check` binary."""
    exe_suffix = ".exe" if os.name == "nt" else ""
    bin_name = f"ailee_commitment_check{exe_suffix}"
    candidates: List[Path] = []
    env_override = os.environ.get(RUST_VERIFIER_BIN_ENV_VAR)
    if env_override:
        candidates.append(Path(env_override).expanduser())
    which_hit = shutil.which("ailee_commitment_check")
    if which_hit:
        candidates.append(Path(which_hit))
    candidates.extend(
        [
            Path(sys.prefix) / "bin" / bin_name,
            PACKAGE_DIR / "bin" / bin_name,
            REPO_ROOT / "target" / "release" / bin_name,
            REPO_ROOT / "target" / "debug" / bin_name,
        ]
    )
    for candidate in candidates:
        if candidate.is_file() and os.access(str(candidate), os.X_OK):
            return candidate
    return None


@dataclass
class _RpcEndpoint:
    socket_path: Optional[Path] = None
    tcp_host: Optional[str] = None
    tcp_port: Optional[int] = None
    ssl_context: Optional[ssl.SSLContext] = None
    auth_token: Optional[bytes] = None
    auth_seq: int = 0

    def next_envelope(self, payload: Dict[str, Any]) -> bytes:
        if self.tcp_host is None:
            return (
                json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
            ).encode("utf-8")
        if self.auth_token is None or len(self.auth_token) != 32:
            raise ValueError("32-byte auth_token is required for TLS+HMAC endpoints")
        self.auth_seq += 1
        seq = self.auth_seq
        payload_json = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        mac = hmac.new(
            self.auth_token,
            f"{seq}:{payload_json}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        envelope = {"payload_json": payload_json, "auth_seq": seq, "auth_mac": mac}
        return (
            json.dumps(envelope, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode("utf-8")


@dataclass(frozen=True)
class EphemeralMtlsBundle:
    """Ephemeral mTLS CA + leaf certs + 32-byte session HMAC key for multi-host/VM IPC."""

    cert_dir: Path
    ca_cert: Path
    server_cert: Path
    server_key: Path
    client_cert: Path
    client_key: Path
    auth_token: bytes

    @property
    def auth_token_hex(self) -> str:
        return self.auth_token.hex()

    def build_client_ssl_context(self, *, server_hostname: Optional[str] = None) -> ssl.SSLContext:
        return build_client_ssl_context(
            ca_path=self.ca_cert,
            client_cert=self.client_cert,
            client_key=self.client_key,
            server_hostname=server_hostname,
        )


def build_client_ssl_context(
    *,
    ca_path: Path,
    client_cert: Path,
    client_key: Path,
    server_hostname: Optional[str] = None,
) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = bool(server_hostname)
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cafile=str(ca_path))
    ctx.load_cert_chain(certfile=str(client_cert), keyfile=str(client_key))
    return ctx


def build_server_ssl_context(
    *, ca_path: Path, server_cert: Path, server_key: Path
) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cafile=str(ca_path))
    ctx.load_cert_chain(certfile=str(server_cert), keyfile=str(server_key))
    return ctx


def create_ephemeral_mtls_bundle(
    cert_dir: Path,
    *,
    san_hosts: Sequence[str] = ("localhost", "host.docker.internal"),
    san_ips: Sequence[str] = ("127.0.0.1",),
) -> EphemeralMtlsBundle:
    """Create temporary CA-signed server/client ECDSA certs and a 32-byte HMAC token."""
    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError("openssl binary is required for mTLS credential generation")
    cert_dir = Path(cert_dir)
    cert_dir.mkdir(parents=True, exist_ok=True)
    ca_key = cert_dir / "ca.key"
    ca_cert = cert_dir / "ca.pem"
    server_key = cert_dir / "server.key"
    server_csr = cert_dir / "server.csr"
    server_cert = cert_dir / "server.pem"
    client_key = cert_dir / "client.key"
    client_csr = cert_dir / "client.csr"
    client_cert = cert_dir / "client.pem"
    ext_cfg = cert_dir / "leaf_ext.cnf"

    san_items = [f"DNS:{h}" for h in san_hosts] + [f"IP:{ip}" for ip in san_ips]
    ext_cfg.write_text(
        "\n".join(
            [
                "basicConstraints=CA:FALSE",
                "keyUsage=digitalSignature,keyEncipherment",
                "extendedKeyUsage=serverAuth,clientAuth",
                f"subjectAltName={','.join(san_items)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-nodes",
            "-days",
            "2",
            "-subj",
            "/CN=ailee-ephemeral-ca",
            "-keyout",
            str(ca_key),
            "-out",
            str(ca_cert),
        ],
        check=True,
        capture_output=True,
        timeout=15,
    )
    for role, key_p, csr_p, cert_p in (
        ("ailee-domain-server", server_key, server_csr, server_cert),
        ("ailee-domain-client", client_key, client_csr, client_cert),
    ):
        subprocess.run(
            [
                openssl,
                "req",
                "-newkey",
                "ec",
                "-pkeyopt",
                "ec_paramgen_curve:prime256v1",
                "-nodes",
                "-subj",
                f"/CN={role}",
                "-keyout",
                str(key_p),
                "-out",
                str(csr_p),
            ],
            check=True,
            capture_output=True,
            timeout=15,
        )
        subprocess.run(
            [
                openssl,
                "x509",
                "-req",
                "-in",
                str(csr_p),
                "-CA",
                str(ca_cert),
                "-CAkey",
                str(ca_key),
                "-CAcreateserial",
                "-out",
                str(cert_p),
                "-days",
                "2",
                "-extfile",
                str(ext_cfg),
            ],
            check=True,
            capture_output=True,
            timeout=15,
        )
    for key_p in (ca_key, server_key, client_key):
        os.chmod(key_p, 0o600)
    return EphemeralMtlsBundle(
        cert_dir=cert_dir,
        ca_cert=ca_cert,
        server_cert=server_cert,
        server_key=server_key,
        client_cert=client_cert,
        client_key=client_key,
        auth_token=secrets.token_bytes(32),
    )


def _send_rpc(
    endpoint: _RpcEndpoint, payload: Dict[str, Any], *, timeout_s: float = 10.0
) -> Dict[str, Any]:
    data = endpoint.next_envelope(payload)
    if endpoint.tcp_host is not None:
        if endpoint.tcp_port is None or endpoint.ssl_context is None:
            raise ValueError("tcp_port and ssl_context are required for TLS RPC")
        raw_sock = socket.create_connection(
            (endpoint.tcp_host, endpoint.tcp_port), timeout=timeout_s
        )
        sock_cm: Any = endpoint.ssl_context.wrap_socket(
            raw_sock, server_hostname=endpoint.tcp_host
        )
        target_label = f"{endpoint.tcp_host}:{endpoint.tcp_port}"
    else:
        if endpoint.socket_path is None:
            raise ValueError("socket_path or tcp endpoint is required")
        sock_cm = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock_cm.settimeout(timeout_s)
        sock_cm.connect(str(endpoint.socket_path))
        target_label = str(endpoint.socket_path)

    with sock_cm as sock:
        sock.sendall(data)
        chunks: List[bytes] = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
            if b"\n" in chunk:
                break
    raw = b"".join(chunks).split(b"\n", 1)[0]
    if not raw:
        raise RuntimeError(f"Empty IPC response from {target_label}")
    return dict(json.loads(raw.decode("utf-8")))


def _unix_rpc(
    socket_path: Path, payload: Dict[str, Any], *, timeout_s: float = 10.0
) -> Dict[str, Any]:
    return _send_rpc(_RpcEndpoint(socket_path=socket_path), payload, timeout_s=timeout_s)


def _wait_for_ready_line(proc: subprocess.Popen[str], timeout_s: float = 10.0) -> Dict[str, Any]:
    assert proc.stdout is not None
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if line:
            parsed = json.loads(line)
            if parsed.get("ready"):
                return dict(parsed)
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr is not None else ""
            raise RuntimeError(f"Daemon exited prematurely ({proc.returncode}): {err}")
        time.sleep(0.02)
    raise TimeoutError("Timed out waiting for daemon startup readiness")


def _checkpoint_to_dict(cp: ContinuityCheckpoint) -> Dict[str, Any]:
    return asdict(cp)


def _checkpoint_from_dict(raw: Dict[str, Any]) -> ContinuityCheckpoint:
    return ContinuityCheckpoint(
        wallet_id=str(raw["wallet_id"]),
        state_seq=int(raw["state_seq"]),
        payload_sha256=str(raw["payload_sha256"]),
        containment_epoch=int(raw["containment_epoch"]),
        policy_epoch=int(raw["policy_epoch"]),
        last_release_nonce=int(raw["last_release_nonce"]),
        last_recovery_nonce=int(raw["last_recovery_nonce"]),
        prohibited_classical_locked=bool(raw["prohibited_classical_locked"]),
        last_tx_nonce=int(raw.get("last_tx_nonce", 0)),
        rolling_spent_sats=int(raw.get("rolling_spent_sats", 0)),
    )


# --- Witness Daemon & ContinuityWitnessProtocol IPC Client ---


class ProcessWitnessClient:
    """ContinuityWitnessProtocol client communicating over AF_UNIX or TLS+HMAC IPC.

    Does NOT hold the witness's HMAC key or access its storage directly.
    """

    def __init__(
        self,
        socket_path: Optional[Path] = None,
        *,
        timeout_s: float = 5.0,
        endpoint: Optional[_RpcEndpoint] = None,
    ) -> None:
        if endpoint is not None:
            self._endpoint = endpoint
            self.socket_path = endpoint.socket_path
        elif socket_path is not None:
            p = Path(socket_path)
            self._endpoint = _RpcEndpoint(socket_path=p)
            self.socket_path = p
        else:
            raise ValueError("socket_path or endpoint is required")
        self._timeout_s = timeout_s

    @classmethod
    def for_tls(
        cls,
        host: str,
        port: int,
        *,
        ssl_context: ssl.SSLContext,
        auth_token: bytes,
        timeout_s: float = 5.0,
    ) -> ProcessWitnessClient:
        return cls(
            timeout_s=timeout_s,
            endpoint=_RpcEndpoint(
                tcp_host=host,
                tcp_port=port,
                ssl_context=ssl_context,
                auth_token=auth_token,
            ),
        )

    def _rpc(self, payload: Dict[str, Any], *, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        return _send_rpc(
            self._endpoint,
            payload,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )

    def exists(self) -> bool:
        resp = self._rpc({"op": "exists"})
        return bool(resp.get("exists", False))

    def read_checkpoint(
        self, wallet_id: str
    ) -> Tuple[Optional[ContinuityCheckpoint], Optional[str]]:
        resp = self._rpc({"op": "read_checkpoint", "wallet_id": wallet_id})
        if not resp.get("ok"):
            return None, str(resp.get("error") or "ipc_witness_unavailable")
        err = resp.get("error")
        cp_raw = resp.get("checkpoint")
        if cp_raw is None:
            return None, err
        return _checkpoint_from_dict(cp_raw), err

    def commit_checkpoint(self, checkpoint: ContinuityCheckpoint) -> None:
        resp = self._rpc(
            {"op": "commit_checkpoint", "checkpoint": _checkpoint_to_dict(checkpoint)}
        )
        if not resp.get("ok"):
            raise WalletStateIntegrityError(
                str(resp.get("error") or "process witness commit failed")
            )

    def remediate_checkpoint(self, checkpoint: ContinuityCheckpoint) -> None:
        resp = self._rpc(
            {"op": "remediate_checkpoint", "checkpoint": _checkpoint_to_dict(checkpoint)}
        )
        if not resp.get("ok"):
            raise WalletStateIntegrityError(
                str(resp.get("error") or "process witness remediation failed")
            )


class ProcessWitnessDaemon:
    """Managed OS subprocess running an isolated FileContinuityWitness server."""

    def __init__(
        self,
        *,
        proc: subprocess.Popen[str],
        socket_path: Optional[Path],
        witness_path: Path,
        tcp_host: Optional[str] = None,
        tcp_port: Optional[int] = None,
        ssl_context: Optional[ssl.SSLContext] = None,
        auth_token: Optional[bytes] = None,
    ) -> None:
        self.proc = proc
        self.socket_path = socket_path
        self.witness_path = witness_path
        self.tcp_host = tcp_host
        self.tcp_port = tcp_port
        self._ssl_context = ssl_context
        self._auth_token = auth_token

    @classmethod
    def start(
        cls,
        *,
        socket_path: Path,
        witness_path: Path,
        integrity_key: bytes,
    ) -> ProcessWitnessDaemon:
        socket_path = Path(socket_path)
        witness_path = Path(witness_path)
        socket_path.parent.mkdir(parents=True, exist_ok=True)
        witness_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__)),
                "--witness-daemon",
                "--socket",
                str(socket_path),
                "--witness-file",
                str(witness_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        assert proc.stdin is not None
        proc.stdin.write(json.dumps({"integrity_key_hex": integrity_key.hex()}) + "\n")
        proc.stdin.flush()
        _wait_for_ready_line(proc)
        return cls(proc=proc, socket_path=socket_path, witness_path=witness_path)

    @classmethod
    def start_tls(
        cls,
        *,
        witness_path: Path,
        integrity_key: bytes,
        tls_bundle: EphemeralMtlsBundle,
        host: str = "127.0.0.1",
        port: int = 0,
        client_ssl_context: Optional[ssl.SSLContext] = None,
    ) -> ProcessWitnessDaemon:
        witness_path = Path(witness_path)
        witness_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        env[AUTH_TOKEN_ENV_VAR] = tls_bundle.auth_token_hex
        proc = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__)),
                "--witness-daemon",
                "--tcp-host",
                host,
                "--tcp-port",
                str(port),
                "--tls-cert",
                str(tls_bundle.server_cert),
                "--tls-key",
                str(tls_bundle.server_key),
                "--tls-ca",
                str(tls_bundle.ca_cert),
                "--witness-file",
                str(witness_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        assert proc.stdin is not None
        proc.stdin.write(json.dumps({"integrity_key_hex": integrity_key.hex()}) + "\n")
        proc.stdin.flush()
        info = _wait_for_ready_line(proc)
        bound_port = int(info["port"])
        ctx = client_ssl_context or tls_bundle.build_client_ssl_context(server_hostname=host)
        return cls(
            proc=proc,
            socket_path=None,
            witness_path=witness_path,
            tcp_host=host,
            tcp_port=bound_port,
            ssl_context=ctx,
            auth_token=tls_bundle.auth_token,
        )

    def client(self) -> ProcessWitnessClient:
        if self.tcp_host is not None and self.tcp_port is not None and self._ssl_context and self._auth_token:
            return ProcessWitnessClient.for_tls(
                self.tcp_host,
                self.tcp_port,
                ssl_context=self._ssl_context,
                auth_token=self._auth_token,
            )
        assert self.socket_path is not None
        return ProcessWitnessClient(self.socket_path)

    def shutdown(self) -> None:
        if self.proc.poll() is None:
            try:
                self.client()._rpc({"op": "shutdown"}, timeout_s=2.0)
            except Exception:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2)

    def __enter__(self) -> ProcessWitnessDaemon:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()


# --- Signer Custody Boundary Interface (#3) ---


@runtime_checkable
class SignerAdapterProtocol(Protocol):
    """Hardware-ready custody boundary: parent submits digests, never reads privkeys."""

    @property
    def key_id(self) -> str: ...

    @property
    def algorithm(self) -> str: ...

    @property
    def public_key_bytes(self) -> bytes: ...

    def sign_digest(self, digest_bytes: bytes) -> bytes: ...

    def attestation_metadata(self) -> Dict[str, Any]: ...


class ProcessIsolatedSigner:
    """Process-isolated signer implementing SignerAdapterProtocol over AF_UNIX or TLS+HMAC IPC."""

    def __init__(
        self,
        *,
        proc: subprocess.Popen[str],
        endpoint: _RpcEndpoint,
        key_id: str,
        algorithm: str,
        public_key_bytes: bytes,
    ) -> None:
        self._proc = proc
        self._endpoint = endpoint
        self.socket_path = endpoint.socket_path
        self._key_id = key_id
        self._algorithm = algorithm
        self._public_key_bytes = public_key_bytes

    @property
    def key_id(self) -> str:
        return self._key_id

    @property
    def algorithm(self) -> str:
        return self._algorithm

    @property
    def public_key_bytes(self) -> bytes:
        return self._public_key_bytes

    @property
    def pubkey_hex(self) -> str:
        return self._public_key_bytes.hex()

    @classmethod
    def start(
        cls,
        *,
        socket_path: Path,
        key_id: str,
        algorithm: str = "secp256k1-ECDSA-SHA256",
    ) -> ProcessIsolatedSigner:
        socket_path = Path(socket_path)
        socket_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__)),
                "--signer-daemon",
                "--socket",
                str(socket_path),
                "--key-id",
                key_id,
                "--algorithm",
                algorithm,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        info = _wait_for_ready_line(proc)
        return cls(
            proc=proc,
            endpoint=_RpcEndpoint(socket_path=socket_path),
            key_id=str(info["key_id"]),
            algorithm=str(info["algorithm"]),
            public_key_bytes=bytes.fromhex(str(info["pubkey_hex"])),
        )

    @classmethod
    def start_tls(
        cls,
        *,
        key_id: str,
        tls_bundle: EphemeralMtlsBundle,
        algorithm: str = "secp256k1-ECDSA-SHA256",
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> ProcessIsolatedSigner:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        env[AUTH_TOKEN_ENV_VAR] = tls_bundle.auth_token_hex
        proc = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__)),
                "--signer-daemon",
                "--tcp-host",
                host,
                "--tcp-port",
                str(port),
                "--tls-cert",
                str(tls_bundle.server_cert),
                "--tls-key",
                str(tls_bundle.server_key),
                "--tls-ca",
                str(tls_bundle.ca_cert),
                "--key-id",
                key_id,
                "--algorithm",
                algorithm,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        info = _wait_for_ready_line(proc)
        endpoint = _RpcEndpoint(
            tcp_host=host,
            tcp_port=int(info["port"]),
            ssl_context=tls_bundle.build_client_ssl_context(server_hostname=host),
            auth_token=tls_bundle.auth_token,
        )
        return cls(
            proc=proc,
            endpoint=endpoint,
            key_id=str(info["key_id"]),
            algorithm=str(info["algorithm"]),
            public_key_bytes=bytes.fromhex(str(info["pubkey_hex"])),
        )

    def sign_digest(self, digest_bytes: bytes) -> bytes:
        resp = _send_rpc(
            self._endpoint,
            {"op": "sign", "message_hex": digest_bytes.hex()},
        )
        if not resp.get("ok"):
            raise RuntimeError(f"Signer IPC failure: {resp.get('error')}")
        return bytes.fromhex(str(resp["signature_hex"]))

    def attestation_metadata(self) -> Dict[str, Any]:
        return _send_rpc(self._endpoint, {"op": "attestation"})

    def shutdown(self) -> None:
        if self._proc.poll() is None:
            try:
                _send_rpc(self._endpoint, {"op": "shutdown"}, timeout_s=2.0)
            except Exception:
                self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2)

    def __enter__(self) -> ProcessIsolatedSigner:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()


class SecureEnclaveP256Signer:
    """Device-local Apple Silicon Secure Enclave SignerAdapterProtocol implementation.

    Executes non-exportable NIST P-256 ECDSA signing via `phase6_secure_enclave_signer.swift`.
    Honest scope: key custody is hardware-rooted only on this macOS Apple Silicon host;
    P-256 does not match Bitcoin L1 secp256k1 or Phase 5C PQ intent algorithms, and no
    CA-chained remote manufacturer attestation is produced by unsigned CLI execution.
    """

    def __init__(
        self,
        *,
        proc: subprocess.Popen[str],
        key_id: str,
        algorithm: str,
        public_key_bytes: bytes,
        public_key_spki_der: bytes,
    ) -> None:
        self._proc = proc
        self._key_id = key_id
        self._algorithm = algorithm
        self._public_key_bytes = public_key_bytes
        self._public_key_spki_der = public_key_spki_der

    @property
    def key_id(self) -> str:
        return self._key_id

    @property
    def algorithm(self) -> str:
        return self._algorithm

    @property
    def public_key_bytes(self) -> bytes:
        return self._public_key_bytes

    @property
    def public_key_spki_der(self) -> bytes:
        return self._public_key_spki_der

    @property
    def pubkey_hex(self) -> str:
        return self._public_key_bytes.hex()

    @classmethod
    def start(
        cls,
        *,
        key_id: str = "apple-secure-enclave-p256",
        swift_bin: Optional[str] = None,
    ) -> SecureEnclaveP256Signer:
        swift = swift_bin or shutil.which("swift")
        if not swift or not SECURE_ENCLAVE_SIGNER_SCRIPT.is_file():
            raise RuntimeError("Swift runtime and phase6_secure_enclave_signer.swift are required")
        proc = subprocess.Popen(
            [swift, str(SECURE_ENCLAVE_SIGNER_SCRIPT), "--key-id", key_id],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        info = _wait_for_ready_line(proc, timeout_s=20.0)
        if not info.get("ready"):
            raise RuntimeError(f"Secure Enclave unavailable: {info}")
        return cls(
            proc=proc,
            key_id=str(info["key_id"]),
            algorithm=str(info["algorithm"]),
            public_key_bytes=bytes.fromhex(str(info["pubkey_hex"])),
            public_key_spki_der=bytes.fromhex(str(info["pubkey_spki_der_hex"])),
        )

    def _pipe_rpc(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr is not None else ""
            raise RuntimeError(f"Secure Enclave signer terminated: {err}")
        return dict(json.loads(line))

    def sign_digest(self, digest_bytes: bytes) -> bytes:
        resp = self._pipe_rpc({"op": "sign", "message_hex": digest_bytes.hex()})
        if not resp.get("ok"):
            raise RuntimeError(f"Secure Enclave signing failure: {resp.get('error')}")
        return bytes.fromhex(str(resp["signature_hex"]))

    def verify_signature(self, digest_bytes: bytes, signature_der: bytes) -> bool:
        """Verify an Apple Secure Enclave P-256 ECDSA-SHA256 DER signature."""
        openssl = shutil.which("openssl")
        if not openssl:
            raise RuntimeError("openssl binary required to verify P-256 SPKI signature")
        with tempfile.TemporaryDirectory(prefix="ailee-se-verify-") as tmpdir:
            td = Path(tmpdir)
            pub_der = td / "pub.der"
            pub_pem = td / "pub.pem"
            msg_bin = td / "msg.bin"
            sig_bin = td / "sig.der"
            pub_der.write_bytes(self._public_key_spki_der)
            msg_bin.write_bytes(digest_bytes)
            sig_bin.write_bytes(signature_der)
            subprocess.run(
                [openssl, "pkey", "-pubin", "-inform", "DER", "-in", str(pub_der), "-out", str(pub_pem)],
                check=True,
                capture_output=True,
                timeout=10,
            )
            res = subprocess.run(
                [openssl, "dgst", "-sha256", "-verify", str(pub_pem), "-signature", str(sig_bin), str(msg_bin)],
                capture_output=True,
                timeout=10,
                check=False,
            )
            return res.returncode == 0

    def attestation_metadata(self) -> Dict[str, Any]:
        return self._pipe_rpc({"op": "attestation"})

    def shutdown(self) -> None:
        if self._proc.poll() is None:
            try:
                self._pipe_rpc({"op": "shutdown"})
            except Exception:
                self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2)

    def __enter__(self) -> SecureEnclaveP256Signer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()


# --- Node.js Domain B Daemon Handle & Client ---


def _tx_to_json(tx: WalletCandidateTx) -> Dict[str, Any]:
    return {
        "network": tx.network.value,
        "action_kind": tx.action_kind.value,
        "request_id": tx.request_id,
        "nonce": tx.nonce,
        "created_at_ms": tx.created_at_ms,
        "policy_version_claimed": tx.policy_version_claimed,
        "fee_sats": tx.fee_sats,
        "tx_vbytes": tx.tx_vbytes,
        "inputs": [
            {
                "txid": i.txid,
                "vout": i.vout,
                "amount_sats": i.amount_sats,
                "script_type": i.script_type.value,
                "pubkey_hex": i.pubkey_hex,
                "address": i.address,
                "already_exposed_on_chain": i.already_exposed_on_chain,
            }
            for i in tx.inputs
        ],
        "outputs": [
            {
                "address": o.address,
                "amount_sats": o.amount_sats,
                "is_change": o.is_change,
                "script_type": o.script_type.value,
            }
            for o in tx.outputs
        ],
        "classical_pubkey_hex": tx.classical_pubkey_hex,
        "pq_algorithm": tx.pq_algorithm,
        "pq_pubkey_hex": tx.pq_pubkey_hex,
    }


def _decode_signatures(raw_list: Sequence[Dict[str, Any]]) -> Tuple[IntentApprovalSignature, ...]:
    return tuple(
        IntentApprovalSignature(
            approver_id=str(item["approver_id"]),
            algorithm=IntentApprovalAlgorithm(str(item["algorithm"])),
            pubkey_hex=str(item["pubkey_hex"]),
            signature_hex=str(item["signature_hex"]),
        )
        for item in raw_list
    )


class DomainBProcessHandle:
    """Manages or connects to an independent Node.js Domain B verification daemon."""

    def __init__(
        self,
        *,
        proc: Optional[subprocess.Popen[str]],
        socket_path: Optional[Path] = None,
        state_dir: Optional[Path] = None,
        endpoint: Optional[_RpcEndpoint] = None,
    ) -> None:
        self.proc = proc
        self._endpoint = endpoint or _RpcEndpoint(socket_path=socket_path)
        self.socket_path = self._endpoint.socket_path
        self.state_dir = state_dir

    def _rpc(self, payload: Dict[str, Any], *, timeout_s: float = 10.0) -> Dict[str, Any]:
        return _send_rpc(self._endpoint, payload, timeout_s=timeout_s)

    @staticmethod
    def _write_daemon_config(
        state_dir: Path,
        *,
        wallet_id: str,
        policy: Optional[WalletPolicyConfig],
        approvers: Sequence[Tuple[str, str]],
        min_quorum: Optional[int],
        policy_epoch: int,
        psbt_execution_only: bool = False,
    ) -> Path:
        state_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = state_dir / "init_config.json"
        if not (state_dir / "domain_b_state.json").exists():
            cfg = {
                "wallet_id": wallet_id,
                "allowed_networks": [n.value for n in policy.allowed_networks]
                if policy
                else ["REGTEST"],
                "policy_epoch": policy_epoch,
                "psbt_execution_only": psbt_execution_only,
                "max_age_ms": policy.max_age_ms if policy else 60_000,
                "min_quorum": min_quorum if min_quorum is not None else len(approvers),
                "max_spend_sats": policy.max_spend_sats if policy else 50_000_000,
                "daily_velocity_limit_sats": policy.daily_velocity_limit_sats
                if policy
                else 100_000_000,
                "max_fee_sats": policy.max_fee_sats if policy else 200_000,
                "max_fee_rate_sat_vb": float(policy.max_fee_rate_sat_vb)
                if policy
                else 150.0,
                "forbid_address_reuse": policy.forbid_address_reuse if policy else True,
                "approvers": [
                    {"approver_id": aid, "algorithm": alg} for aid, alg in approvers
                ],
            }
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return cfg_path

    @classmethod
    def start(
        cls,
        *,
        socket_path: Path,
        state_dir: Path,
        wallet_id: str,
        policy: Optional[WalletPolicyConfig] = None,
        approvers: Sequence[Tuple[str, str]] = (
            ("node-b-1", "ML-DSA-65"),
            ("node-b-2", "ML-DSA-65"),
        ),
        min_quorum: Optional[int] = None,
        policy_epoch: int = 1,
        node_bin: Optional[str] = None,
        psbt_execution_only: bool = False,
    ) -> DomainBProcessHandle:
        node = node_bin or shutil.which("node")
        if not node:
            raise RuntimeError("node runtime is required for DomainBProcessHandle")
        socket_path = Path(socket_path)
        state_dir = Path(state_dir)
        socket_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path = cls._write_daemon_config(
            state_dir,
            wallet_id=wallet_id,
            policy=policy,
            approvers=approvers,
            min_quorum=min_quorum,
            policy_epoch=policy_epoch,
            psbt_execution_only=psbt_execution_only,
        )
        proc = subprocess.Popen(
            [
                node,
                str(NODE_DAEMON_SCRIPT),
                "--daemon",
                "--socket",
                str(socket_path),
                "--state-dir",
                str(state_dir),
                "--config",
                str(cfg_path),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        _wait_for_ready_line(proc)
        return cls(
            proc=proc,
            socket_path=socket_path,
            state_dir=state_dir,
            endpoint=_RpcEndpoint(socket_path=socket_path),
        )

    @classmethod
    def start_tls(
        cls,
        *,
        state_dir: Path,
        wallet_id: str,
        tls_bundle: EphemeralMtlsBundle,
        policy: Optional[WalletPolicyConfig] = None,
        approvers: Sequence[Tuple[str, str]] = (
            ("node-b-1", "ML-DSA-65"),
            ("node-b-2", "ML-DSA-65"),
        ),
        min_quorum: Optional[int] = None,
        policy_epoch: int = 1,
        psbt_execution_only: bool = False,
        host: str = "127.0.0.1",
        port: int = 0,
        node_bin: Optional[str] = None,
    ) -> DomainBProcessHandle:
        node = node_bin or shutil.which("node")
        if not node:
            raise RuntimeError("node runtime is required for DomainBProcessHandle")
        state_dir = Path(state_dir)
        cfg_path = cls._write_daemon_config(
            state_dir,
            wallet_id=wallet_id,
            policy=policy,
            approvers=approvers,
            min_quorum=min_quorum,
            policy_epoch=policy_epoch,
            psbt_execution_only=psbt_execution_only,
        )
        env = dict(os.environ)
        env[AUTH_TOKEN_ENV_VAR] = tls_bundle.auth_token_hex
        proc = subprocess.Popen(
            [
                node,
                str(NODE_DAEMON_SCRIPT),
                "--daemon",
                "--tcp-host",
                host,
                "--tcp-port",
                str(port),
                "--tls-cert",
                str(tls_bundle.server_cert),
                "--tls-key",
                str(tls_bundle.server_key),
                "--tls-ca",
                str(tls_bundle.ca_cert),
                "--state-dir",
                str(state_dir),
                "--config",
                str(cfg_path),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        info = _wait_for_ready_line(proc)
        endpoint = _RpcEndpoint(
            tcp_host=host,
            tcp_port=int(info["port"]),
            ssl_context=tls_bundle.build_client_ssl_context(server_hostname=host),
            auth_token=tls_bundle.auth_token,
        )
        return cls(proc=proc, socket_path=None, state_dir=state_dir, endpoint=endpoint)

    @classmethod
    def connect_tls(
        cls,
        *,
        host: str,
        port: int,
        ssl_context: ssl.SSLContext,
        auth_token: bytes,
    ) -> DomainBProcessHandle:
        return cls(
            proc=None,
            socket_path=None,
            state_dir=None,
            endpoint=_RpcEndpoint(
                tcp_host=host,
                tcp_port=port,
                ssl_context=ssl_context,
                auth_token=auth_token,
            ),
        )

    def status(self) -> Dict[str, Any]:
        return self._rpc({"op": "status"})

    def registered_approvers(self) -> Tuple[RegisteredApprover, ...]:
        st = self.status()
        return tuple(
            RegisteredApprover(
                approver_id=str(item["approver_id"]),
                algorithm=IntentApprovalAlgorithm(str(item["algorithm"])),
                pubkey_hex=str(item["pubkey_hex"]),
            )
            for item in st["approvers"]
        )

    def set_containment(self, active: bool) -> Dict[str, Any]:
        return self._rpc({"op": "set_containment", "active": active})

    def evaluate_intent(
        self,
        *,
        tx: WalletCandidateTx,
        intent_id: str,
        wallet_id: str,
        issued_at_ms: int,
        expires_at_ms: int,
        intent: Any,
        policy_epoch: int,
        raw_tx_hex: Optional[str] = None,
        psbt_base64: Optional[str] = None,
        dry_run: bool = False,
    ) -> Tuple[bool, Optional[QuorumAuthenticatedIntent], str]:
        resp = self._rpc(
            {
                "op": "authorize_intent",
                "intent_id": intent_id,
                "wallet_id": wallet_id,
                "issued_at_ms": issued_at_ms,
                "expires_at_ms": expires_at_ms,
                "policy_epoch": policy_epoch,
                "tx": _tx_to_json(tx),
                "intent": {
                    "request_id": intent.request_id,
                    "expected_recipient_address": intent.expected_recipient_address,
                    "expected_spend_sats": intent.expected_spend_sats,
                    "max_fee_sats": intent.max_fee_sats,
                    "owned_change_addresses": list(intent.owned_change_addresses),
                    "required_quorum_approvals": intent.required_quorum_approvals,
                    "environment_attested_clean": intent.environment_attested_clean,
                    "current_time_ms": intent.current_time_ms,
                    "expected_inputs_digest": intent.expected_inputs_digest,
                    "expected_outputs_digest": intent.expected_outputs_digest,
                },
                "raw_tx_hex": raw_tx_hex,
                "psbt_base64": psbt_base64,
                "dry_run": dry_run,
            },
        )
        if not resp.get("ok"):
            return False, None, str(resp.get("reason") or "DOMAIN_B_DENIED")
        auth = QuorumAuthenticatedIntent(
            intent_id=intent_id,
            wallet_id=wallet_id,
            network=tx.network,
            action_kind=tx.action_kind,
            issued_at_ms=issued_at_ms,
            expires_at_ms=expires_at_ms,
            intent=intent,
            signatures=_decode_signatures(resp["signatures"]),
            policy_epoch=policy_epoch,
        )
        return True, auth, "APPROVED"

    def reserve_psbt_execution(
        self, *, tx: WalletCandidateTx, auth: QuorumAuthenticatedIntent,
        psbt: str, signed_psbt: str, raw_tx_hex: str, challenge: str,
    ) -> Dict[str, Any]:
        """Request a one-use reservation from a dedicated persistent Domain B."""
        intent = auth.intent
        return self._rpc({
            "op": "reserve_psbt_execution",
            "tx": _tx_to_json(tx),
            "intent_id": auth.intent_id,
            "wallet_id": auth.wallet_id,
            "issued_at_ms": auth.issued_at_ms,
            "expires_at_ms": auth.expires_at_ms,
            "policy_epoch": auth.policy_epoch,
            "intent": {
                "request_id": intent.request_id,
                "expected_recipient_address": intent.expected_recipient_address,
                "expected_spend_sats": intent.expected_spend_sats,
                "max_fee_sats": intent.max_fee_sats,
                "owned_change_addresses": list(intent.owned_change_addresses),
                "required_quorum_approvals": intent.required_quorum_approvals,
                "environment_attested_clean": intent.environment_attested_clean,
                "current_time_ms": intent.current_time_ms,
                "expected_inputs_digest": intent.expected_inputs_digest,
                "expected_outputs_digest": intent.expected_outputs_digest,
            },
            "psbt_base64": psbt,
            "signed_psbt_base64": signed_psbt,
            "raw_tx_hex": raw_tx_hex,
            "challenge": challenge,
        }, timeout_s=30.0)

    def request_policy_coauth(
        self,
        request: PolicyTransitionRequest,
        *,
        commit_epoch: bool = True,
    ) -> Tuple[bool, Tuple[IntentApprovalSignature, ...], str]:
        req_dict = {
            "transition_id": request.transition_id,
            "wallet_id": request.wallet_id,
            "expected_state_seq": request.expected_state_seq,
            "expected_policy_epoch": request.expected_policy_epoch,
            "target_policy_epoch": request.target_policy_epoch,
            "new_policy": policy_to_snapshot(request.new_policy)
            if request.new_policy is not None
            else None,
            "add_intent_approvers": [
                {
                    "approver_id": a.approver_id,
                    "algorithm": a.algorithm.value,
                    "pubkey_hex": a.pubkey_hex,
                }
                for a in request.add_intent_approvers
            ],
            "revoke_intent_approver_ids": list(request.revoke_intent_approver_ids),
            "add_recovery_approvers": [
                {
                    "approver_id": a.approver_id,
                    "algorithm": a.algorithm.value,
                    "pubkey_hex": a.pubkey_hex,
                }
                for a in request.add_recovery_approvers
            ],
            "revoke_recovery_approver_ids": list(request.revoke_recovery_approver_ids),
            "revoke_pubkeys_hex": [k.strip().lower() for k in request.revoke_pubkeys_hex],
            "new_intent_min_quorum": request.new_intent_min_quorum,
            "new_recovery_min_quorum": request.new_recovery_min_quorum,
            "allow_threshold_reduction": request.allow_threshold_reduction,
            "reason": request.reason,
            "issued_at_ms": request.issued_at_ms,
            "expires_at_ms": request.expires_at_ms,
        }
        resp = self._rpc(
            {
                "op": "coauth_policy_transition",
                "request": req_dict,
                "commit_epoch": commit_epoch,
            },
        )
        if not resp.get("ok"):
            return False, (), str(resp.get("reason") or "DOMAIN_B_COAUTH_DENIED")
        return True, _decode_signatures(resp["intent_co_signatures"]), "APPROVED"

    def request_remediation_coauth(
        self,
        auth: QuorumRecoveryAuthorization,
        *,
        min_last_tx_nonce_floor: Optional[int] = None,
        min_rolling_spent_sats_floor: Optional[int] = None,
    ) -> Tuple[bool, Tuple[IntentApprovalSignature, ...], int, int, str]:
        payload: Dict[str, Any] = {
            "op": "coauth_remediation",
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
        }
        if min_last_tx_nonce_floor is not None:
            payload["min_last_tx_nonce_floor"] = min_last_tx_nonce_floor
        if min_rolling_spent_sats_floor is not None:
            payload["min_rolling_spent_sats_floor"] = min_rolling_spent_sats_floor
        resp = self._rpc(payload)
        if not resp.get("ok"):
            return False, (), 0, 0, str(resp.get("reason") or "DOMAIN_B_REMEDIATION_DENIED")
        return (
            True,
            _decode_signatures(resp["co_auth_signatures"]),
            int(resp["min_last_tx_nonce_floor"]),
            int(resp["min_rolling_spent_sats_floor"]),
            "APPROVED",
        )

    def shutdown(self) -> None:
        if self.proc is None:
            try:
                self._rpc({"op": "shutdown"}, timeout_s=2.0)
            except Exception:
                pass
            return
        if self.proc.poll() is None:
            try:
                self._rpc({"op": "shutdown"}, timeout_s=2.0)
            except Exception:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2)

    def __enter__(self) -> DomainBProcessHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()


# --- Unanimous Multi-Runtime Verifier (Python + Rust + Node.js) ---


@dataclass(frozen=True)
class CrossRuntimeAgreement:
    agreed: bool
    python_ok: bool
    rust_ok: bool
    node_ok: bool
    tx_commitment_hex: str
    inputs_digest_hex: str
    outputs_digest_hex: str
    hybrid_signing_message_hex: Optional[str]
    violations: Tuple[str, ...]


class CrossRuntimeVerifier:
    """Requires unanimous commitment + signature agreement across Python, Rust, and Node.js."""

    def __init__(
        self,
        *,
        rust_bin: Optional[Path] = None,
        node_bin: Optional[str] = None,
        node_script: Optional[Path] = None,
    ) -> None:
        self._rust_bin = rust_bin or find_rust_verifier_binary()
        self._node_bin = node_bin or shutil.which("node")
        self._node_script = node_script or find_node_daemon_script()
        self._classical_verifier = Secp256k1EcdsaVerifier()
        self._pq_verifier = StandardsPQVerifier()

    def verify_unanimous(
        self,
        *,
        tx: WalletCandidateTx,
        auth_intent: Optional[QuorumAuthenticatedIntent] = None,
        signing_message: Optional[bytes] = None,
        raw_tx_hex: Optional[str] = None,
        psbt_base64: Optional[str] = None,
        signed_psbt_base64: Optional[str] = None,
        require_psbt_evidence: bool = False,
        policy: Optional[WalletPolicyConfig] = None,
        prev_nonce: int = 0,
        rolling_spent_sats: int = 0,
    ) -> CrossRuntimeAgreement:
        violations: List[str] = []

        # 1. Python canonical evaluation
        from ailee.domains.wallet_governance.execution_governor import (
            compute_governed_signing_message,
        )

        py_tx_hex = tx.canonical_message_bytes().hex()
        py_in_hex = compute_inputs_commitment_hex(tx.inputs)
        py_out_hex = compute_outputs_commitment_hex(tx.outputs)
        py_intent_commit_hex: Optional[str] = None
        py_intent_dig_hex: Optional[str] = None
        py_hybrid_hex: Optional[str] = signing_message.hex() if signing_message else None
        python_ok = True
        total_in = sum(i.amount_sats for i in tx.inputs)
        total_out = sum(o.amount_sats for o in tx.outputs)
        if total_in - total_out != tx.fee_sats:
            python_ok = False
            violations.append("py:satoshi_conservation_mismatch")
        if signing_message is not None and policy and policy.require_hybrid_binding and auth_intent is not None:
            expected_msg = compute_governed_signing_message(
                tx,
                auth_intent,
                policy_epoch=auth_intent.policy_epoch or 1,
                require_hybrid_binding=True,
            )
            if signing_message != expected_msg:
                python_ok = False
                violations.append("py:hybrid_signing_message_mismatch")

        tx_sigs_payload: List[Dict[str, str]] = []
        if signing_message is not None:
            if tx.classical_signature_hex:
                if not self._classical_verifier.verify(
                    signing_message, tx.classical_pubkey_hex, tx.classical_signature_hex
                ):
                    python_ok = False
                    violations.append("py:classical_tx_sig_invalid")
                tx_sigs_payload.append(
                    {
                        "label": "classical",
                        "algorithm": "secp256k1-ECDSA-SHA256",
                        "pubkey_hex": tx.classical_pubkey_hex,
                        "signature_hex": tx.classical_signature_hex,
                    }
                )
            if tx.pq_algorithm and tx.pq_pubkey_hex and tx.pq_signature_hex:
                if not self._pq_verifier.verify(
                    tx.pq_algorithm, signing_message, tx.pq_pubkey_hex, tx.pq_signature_hex
                ):
                    python_ok = False
                    violations.append("py:pq_tx_sig_invalid")
                tx_sigs_payload.append(
                    {
                        "label": "pq",
                        "algorithm": tx.pq_algorithm,
                        "pubkey_hex": tx.pq_pubkey_hex,
                        "signature_hex": tx.pq_signature_hex,
                    }
                )

        intent_env_payload: Optional[Dict[str, Any]] = None
        intent_sigs_payload: List[Dict[str, str]] = []
        if auth_intent is not None:
            commit_bytes = quorum_intent_commitment_bytes(
                intent_id=auth_intent.intent_id,
                wallet_id=auth_intent.wallet_id,
                network=auth_intent.network,
                action_kind=auth_intent.action_kind,
                issued_at_ms=auth_intent.issued_at_ms,
                expires_at_ms=auth_intent.expires_at_ms,
                intent=auth_intent.intent,
                policy_epoch=auth_intent.policy_epoch,
            )
            py_intent_commit_hex = commit_bytes.hex()
            py_intent_dig_hex = hashlib.sha256(commit_bytes).hexdigest()
            for s in auth_intent.signatures:
                if not _verify_asymmetric_signature(
                    s.algorithm, s.pubkey_hex, commit_bytes, s.signature_hex
                ):
                    python_ok = False
                    violations.append(f"py:intent_sig_invalid:{s.approver_id}")
                intent_sigs_payload.append(
                    {
                        "approver_id": s.approver_id,
                        "algorithm": s.algorithm.value,
                        "pubkey_hex": s.pubkey_hex,
                        "signature_hex": s.signature_hex,
                    }
                )
            intent_env_payload = {
                "intent_id": auth_intent.intent_id,
                "wallet_id": auth_intent.wallet_id,
                "issued_at_ms": auth_intent.issued_at_ms,
                "expires_at_ms": auth_intent.expires_at_ms,
                "policy_epoch": auth_intent.policy_epoch,
                "intent": {
                    "request_id": auth_intent.intent.request_id,
                    "expected_recipient_address": auth_intent.intent.expected_recipient_address,
                    "expected_spend_sats": auth_intent.intent.expected_spend_sats,
                    "max_fee_sats": auth_intent.intent.max_fee_sats,
                    "owned_change_addresses": list(auth_intent.intent.owned_change_addresses),
                    "required_quorum_approvals": auth_intent.intent.required_quorum_approvals,
                    "environment_attested_clean": auth_intent.intent.environment_attested_clean,
                    "current_time_ms": auth_intent.intent.current_time_ms,
                    "expected_inputs_digest": auth_intent.intent.expected_inputs_digest,
                    "expected_outputs_digest": auth_intent.intent.expected_outputs_digest,
                },
            }

        expected_digests = {
            "tx_commitment_hex": py_tx_hex,
            "inputs_digest_hex": py_in_hex,
            "outputs_digest_hex": py_out_hex,
            "intent_commitment_hex": py_intent_commit_hex,
            "intent_digest_hex": py_intent_dig_hex,
            "hybrid_signing_message_hex": py_hybrid_hex
            if policy and policy.require_hybrid_binding and auth_intent is not None
            else None,
        }
        # A-03: require independent evidence of both PSBTs and the finalized
        # artifact. Legacy non-adapter research calls remain compatible.
        artifact_expected: Optional[Dict[str, str]] = None
        artifact_request: Dict[str, Any] = {}
        if require_psbt_evidence:
            from .psbt_adapter import _finalized_tx_evidence, psbt_request_id
            try:
                if (psbt_base64 is None or signed_psbt_base64 is None
                        or raw_tx_hex is None or auth_intent is None):
                    raise ValueError("missing_artifacts_or_intent")
                bound = psbt_request_id(psbt_base64)
                final_txid, final_sha256 = _finalized_tx_evidence(raw_tx_hex)
                if (bound != tx.request_id or bound != auth_intent.intent.request_id
                        or bound != psbt_request_id(signed_psbt_base64)
                        or bound != "ailee-psbt/v1:" + final_txid):
                    raise ValueError("artifact_request_binding_mismatch")
                artifact_expected = {
                    "bitcoin_txid": final_txid,
                    "finalized_sha256": final_sha256,
                }
                artifact_request = {
                    "require_psbt_evidence": True,
                    "psbt_hex": base64.b64decode(psbt_base64, validate=True).hex(),
                    "signed_psbt_hex": base64.b64decode(signed_psbt_base64, validate=True).hex(),
                    "raw_tx_hex": raw_tx_hex,
                }
            except (ValueError, TypeError, OverflowError):
                python_ok = False
                violations.append("py:psbt_artifact_binding_failed")

        policy_bounds: Dict[str, Any] = {
            "prev_nonce": prev_nonce,
            "rolling_spent_sats": rolling_spent_sats,
        }
        if policy is not None:
            policy_bounds.update(
                {
                    "max_spend_sats": policy.max_spend_sats,
                    "daily_velocity_limit_sats": policy.daily_velocity_limit_sats,
                    "max_fee_sats": policy.max_fee_sats,
                    "max_fee_rate_sat_vb": float(policy.max_fee_rate_sat_vb),
                    "require_hybrid_binding": policy.require_hybrid_binding,
                }
            )

        # 2. Pure Rust verifier
        rust_ok = False
        if self._rust_bin is None:
            violations.append("rust:binary_missing")
        else:
            rust_req = {
                "tx": _tx_to_json(tx),
                "intent_envelope": intent_env_payload,
                "policy_bounds": policy_bounds,
                "expected": expected_digests,
                **artifact_request,
            }
            proc = subprocess.run(
                [str(self._rust_bin)],
                input=json.dumps(rust_req),
                text=True,
                capture_output=True,
                timeout=10,
            )
            try:
                r_out = json.loads(proc.stdout)
                rust_ok = bool(proc.returncode == 0 and r_out.get("ok") is True)
                if require_psbt_evidence and (
                    artifact_expected is None or
                    any(r_out.get(k) != v for k, v in artifact_expected.items())
                ):
                    rust_ok = False
                    violations.append("rust:missing_or_mismatched_artifact_evidence")
                for v in r_out.get("violations", ()):
                    violations.append(f"rust:{v}")
            except Exception as exc:
                violations.append(f"rust:parse_error:{exc}")

        # 3. Node.js verifier
        node_ok = False
        if self._node_bin is None or self._node_script is None or not self._node_script.is_file():
            violations.append("node:runtime_or_script_missing")
        else:
            node_req = {
                "tx": _tx_to_json(tx),
                "intent_envelope": intent_env_payload,
                "intent_signatures": intent_sigs_payload,
                "tx_signatures": tx_sigs_payload,
                "signing_message_hex": py_hybrid_hex,
                "require_hybrid_binding": bool(
                    policy and policy.require_hybrid_binding and auth_intent is not None
                ),
                "raw_tx_hex": raw_tx_hex,
                "psbt_base64": psbt_base64,
                "signed_psbt_base64": signed_psbt_base64,
                "require_psbt_evidence": require_psbt_evidence,
                "expected": expected_digests,
            }
            proc = subprocess.run(
                [self._node_bin, str(self._node_script), "--verify-only"],
                input=json.dumps(node_req),
                text=True,
                capture_output=True,
                timeout=15,
            )
            try:
                n_out = json.loads(proc.stdout)
                node_ok = bool(proc.returncode == 0 and n_out.get("ok") is True)
                if require_psbt_evidence and (
                    artifact_expected is None or
                    any(n_out.get(k) != v for k, v in artifact_expected.items())
                ):
                    node_ok = False
                    violations.append("node:missing_or_mismatched_artifact_evidence")
                for v in n_out.get("violations", ()):
                    violations.append(f"node:{v}")
            except Exception as exc:
                violations.append(f"node:parse_error:{exc}")

        agreed = bool(python_ok and rust_ok and node_ok and not violations)
        return CrossRuntimeAgreement(
            agreed=agreed,
            python_ok=python_ok,
            rust_ok=rust_ok,
            node_ok=node_ok,
            tx_commitment_hex=py_tx_hex,
            inputs_digest_hex=py_in_hex,
            outputs_digest_hex=py_out_hex,
            hybrid_signing_message_hex=py_hybrid_hex,
            violations=tuple(violations),
        )


# --- Daemon Entrypoints (`python -m ... --witness-daemon | --signer-daemon`) ---


def _decode_authenticated_envelope(
    line: str, auth_token: Optional[bytes], last_seq: int
) -> Tuple[Dict[str, Any], int]:
    if auth_token is None:
        return dict(json.loads(line)), last_seq
    env = json.loads(line)
    payload_json = env.get("payload_json")
    seq = env.get("auth_seq")
    mac_hex = env.get("auth_mac")
    if (
        not isinstance(payload_json, str)
        or not isinstance(seq, int)
        or isinstance(seq, bool)
        or seq <= last_seq
        or not isinstance(mac_hex, str)
        or len(mac_hex) != 64
    ):
        raise ValueError("IPC_AUTH_FAILED")
    expected = hmac.new(
        auth_token, f"{seq}:{payload_json}".encode("utf-8"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(mac_hex.lower(), expected):
        raise ValueError("IPC_AUTH_FAILED")
    return dict(json.loads(payload_json)), seq


def _serve_json_rpc_loop(
    *,
    handler: Callable[[Dict[str, Any]], Tuple[Dict[str, Any], bool]],
    ready_payload: Dict[str, Any],
    socket_path: Optional[Path] = None,
    tcp_host: Optional[str] = None,
    tcp_port: Optional[int] = None,
    tls_cert: Optional[Path] = None,
    tls_key: Optional[Path] = None,
    tls_ca: Optional[Path] = None,
) -> None:
    is_tcp = tcp_host is not None
    auth_token: Optional[bytes] = None
    ssl_ctx: Optional[ssl.SSLContext] = None
    if is_tcp:
        token_hex = os.environ.get(AUTH_TOKEN_ENV_VAR, "").strip()
        if len(token_hex) != 64:
            raise ValueError(f"{AUTH_TOKEN_ENV_VAR} (32-byte hex) is required for TCP/TLS daemon")
        auth_token = bytes.fromhex(token_hex)
        if not (tls_cert and tls_key and tls_ca):
            raise ValueError("tls_cert, tls_key, and tls_ca are required for TCP/TLS daemon")
        ssl_ctx = build_server_ssl_context(
            ca_path=tls_ca, server_cert=tls_cert, server_key=tls_key
        )
        raw_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        raw_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        raw_sock.bind((str(tcp_host), 0 if tcp_port is None else int(tcp_port)))
        raw_sock.listen(16)
        bound_host, bound_port = raw_sock.getsockname()[:2]
        ready_msg = {
            **ready_payload,
            "transport": "tls+hmac",
            "host": bound_host,
            "port": bound_port,
        }
    else:
        assert socket_path is not None
        if socket_path.exists():
            socket_path.unlink()
        raw_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        raw_sock.bind(str(socket_path))
        os.chmod(socket_path, 0o600)
        raw_sock.listen(16)
        ready_msg = {**ready_payload, "transport": "af_unix"}

    print(json.dumps(ready_msg), flush=True)
    last_seq = 0
    try:
        while True:
            conn_raw, _ = raw_sock.accept()
            if ssl_ctx is not None:
                try:
                    conn_cm: Any = ssl_ctx.wrap_socket(conn_raw, server_side=True)
                except ssl.SSLError:
                    conn_raw.close()
                    continue
            else:
                conn_cm = conn_raw
            with conn_cm as conn:
                raw = b""
                while True:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    raw += chunk
                    if b"\n" in chunk:
                        break
                line = raw.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                should_shutdown = False
                try:
                    req, last_seq = _decode_authenticated_envelope(line, auth_token, last_seq)
                    resp, should_shutdown = handler(req)
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                if should_shutdown:
                    return
    finally:
        raw_sock.close()
        if not is_tcp and socket_path is not None and socket_path.exists():
            socket_path.unlink()


def _serve_witness_daemon(
    socket_path: Optional[Path],
    witness_file: Path,
    *,
    tcp_host: Optional[str] = None,
    tcp_port: Optional[int] = None,
    tls_cert: Optional[Path] = None,
    tls_key: Optional[Path] = None,
    tls_ca: Optional[Path] = None,
    env_integrity_key_hex: Optional[str] = None,
) -> None:
    if env_integrity_key_hex is not None:
        key_bytes = bytes.fromhex(env_integrity_key_hex.strip())
    else:
        cfg_line = sys.stdin.readline()
        cfg = json.loads(cfg_line)
        key_bytes = bytes.fromhex(str(cfg["integrity_key_hex"]))
    witness = FileContinuityWitness(witness_file, key_bytes)

    def _handle(req: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        op = req.get("op")
        if op == "exists":
            return {"ok": True, "exists": witness.exists()}, False
        if op == "read_checkpoint":
            cp, err = witness.read_checkpoint(str(req["wallet_id"]))
            return {
                "ok": True,
                "checkpoint": _checkpoint_to_dict(cp) if cp else None,
                "error": err,
            }, False
        if op == "commit_checkpoint":
            cp = _checkpoint_from_dict(req["checkpoint"])
            witness.commit_checkpoint(cp)
            return {"ok": True}, False
        if op == "remediate_checkpoint":
            cp = _checkpoint_from_dict(req["checkpoint"])
            witness.remediate_checkpoint(cp)
            return {"ok": True}, False
        if op == "shutdown":
            return {"ok": True}, True
        return {"ok": False, "error": f"unknown_op:{op}"}, False

    _serve_json_rpc_loop(
        handler=_handle,
        ready_payload={"ready": True, "pid": os.getpid()},
        socket_path=socket_path,
        tcp_host=tcp_host,
        tcp_port=tcp_port,
        tls_cert=tls_cert,
        tls_key=tls_key,
        tls_ca=tls_ca,
    )


def _serve_signer_daemon(
    socket_path: Optional[Path],
    key_id: str,
    algorithm: str,
    *,
    tcp_host: Optional[str] = None,
    tcp_port: Optional[int] = None,
    tls_cert: Optional[Path] = None,
    tls_key: Optional[Path] = None,
    tls_ca: Optional[Path] = None,
) -> None:
    if algorithm == "secp256k1-ECDSA-SHA256":
        try:
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import ec

            priv_ec = ec.generate_private_key(ec.SECP256K1())
            pub_bytes = priv_ec.public_key().public_bytes(
                serialization.Encoding.X962,
                serialization.PublicFormat.CompressedPoint,
            )

            def _sign_fn(msg: bytes) -> bytes:
                return bytes(priv_ec.sign(msg, ec.ECDSA(hashes.SHA256())))
        except ImportError:
            import ecdsa  # type: ignore[import-untyped]

            sk = ecdsa.SigningKey.generate(curve=ecdsa.SECP256k1)
            pub_bytes = sk.verifying_key.to_string("compressed")

            def _sign_fn(msg: bytes) -> bytes:
                return bytes(
                    sk.sign_deterministic(
                        msg,
                        hashfunc=hashlib.sha256,
                        sigencode=ecdsa.util.sigencode_der,
                    )
                )
    else:
        kp = PQKeyPair(PQSignatureAlgorithm(algorithm))
        pub_bytes = kp.public_key_bytes
        _sign_fn = kp.sign

    def _handle(req: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        op = req.get("op")
        if op == "sign":
            sig = _sign_fn(bytes.fromhex(str(req["message_hex"])))
            return {"ok": True, "signature_hex": sig.hex()}, False
        if op == "attestation":
            return {
                "ok": True,
                "key_id": key_id,
                "algorithm": algorithm,
                "hardware_rooted": False,
                "attestation_type": "software_process_isolation_only",
                "hsm_protocol_compatible": True,
                "pid": os.getpid(),
            }, False
        if op == "shutdown":
            return {"ok": True}, True
        return {"ok": False, "error": f"unknown_op:{op}"}, False

    _serve_json_rpc_loop(
        handler=_handle,
        ready_payload={
            "ready": True,
            "pid": os.getpid(),
            "key_id": key_id,
            "algorithm": algorithm,
            "pubkey_hex": pub_bytes.hex(),
        },
        socket_path=socket_path,
        tcp_host=tcp_host,
        tcp_port=tcp_port,
        tls_cert=tls_cert,
        tls_key=tls_key,
        tls_ca=tls_ca,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AILEE Phase 6 IPC Daemons")
    parser.add_argument("--witness-daemon", action="store_true")
    parser.add_argument("--signer-daemon", action="store_true")
    parser.add_argument("--socket")
    parser.add_argument("--tcp-host")
    parser.add_argument("--tcp-port", type=int)
    parser.add_argument("--tls-cert")
    parser.add_argument("--tls-key")
    parser.add_argument("--tls-ca")
    parser.add_argument("--witness-file")
    parser.add_argument("--key-id")
    parser.add_argument("--algorithm", default="secp256k1-ECDSA-SHA256")
    args = parser.parse_args(list(argv) if argv is not None else None)

    sock_path = Path(args.socket) if args.socket else None
    tls_cert = Path(args.tls_cert) if args.tls_cert else None
    tls_key = Path(args.tls_key) if args.tls_key else None
    tls_ca = Path(args.tls_ca) if args.tls_ca else None
    if sock_path is None and args.tcp_host is None:
        raise ValueError("--socket or --tcp-host is required")

    if args.witness_daemon:
        if not args.witness_file:
            raise ValueError("--witness-file required for --witness-daemon")
        _serve_witness_daemon(
            sock_path,
            Path(args.witness_file),
            tcp_host=args.tcp_host,
            tcp_port=args.tcp_port,
            tls_cert=tls_cert,
            tls_key=tls_key,
            tls_ca=tls_ca,
            env_integrity_key_hex=os.environ.get("AILEE_WITNESS_INTEGRITY_KEY_HEX"),
        )
        return 0
    if args.signer_daemon:
        if not args.key_id:
            raise ValueError("--key-id required for --signer-daemon")
        _serve_signer_daemon(
            sock_path,
            args.key_id,
            args.algorithm,
            tcp_host=args.tcp_host,
            tcp_port=args.tcp_port,
            tls_cert=tls_cert,
            tls_key=tls_key,
            tls_ca=tls_ca,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
