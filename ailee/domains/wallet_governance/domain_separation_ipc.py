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
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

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

REPO_ROOT = Path(__file__).resolve().parents[3]
NODE_DAEMON_SCRIPT = REPO_ROOT / "scripts" / "domain_b_approver_daemon.mjs"


def find_rust_verifier_binary() -> Optional[Path]:
    for candidate in (
        REPO_ROOT / "target" / "release" / "ailee_commitment_check",
        REPO_ROOT / "target" / "debug" / "ailee_commitment_check",
    ):
        if candidate.is_file() and os.access(str(candidate), os.X_OK):
            return candidate
    return None


def _unix_rpc(
    socket_path: Path, payload: Dict[str, Any], *, timeout_s: float = 10.0
) -> Dict[str, Any]:
    data = (json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout_s)
        sock.connect(str(socket_path))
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
        raise RuntimeError(f"Empty IPC response from {socket_path}")
    return dict(json.loads(raw.decode("utf-8")))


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
    """ContinuityWitnessProtocol client communicating over AF_UNIX IPC.

    Does NOT hold the witness's HMAC key or access its storage directly.
    """

    def __init__(self, socket_path: Path, *, timeout_s: float = 5.0) -> None:
        self.socket_path = Path(socket_path)
        self._timeout_s = timeout_s

    def exists(self) -> bool:
        resp = _unix_rpc(self.socket_path, {"op": "exists"}, timeout_s=self._timeout_s)
        return bool(resp.get("exists", False))

    def read_checkpoint(
        self, wallet_id: str
    ) -> Tuple[Optional[ContinuityCheckpoint], Optional[str]]:
        resp = _unix_rpc(
            self.socket_path,
            {"op": "read_checkpoint", "wallet_id": wallet_id},
            timeout_s=self._timeout_s,
        )
        if not resp.get("ok"):
            return None, str(resp.get("error") or "ipc_witness_unavailable")
        err = resp.get("error")
        cp_raw = resp.get("checkpoint")
        if cp_raw is None:
            return None, err
        return _checkpoint_from_dict(cp_raw), err

    def commit_checkpoint(self, checkpoint: ContinuityCheckpoint) -> None:
        resp = _unix_rpc(
            self.socket_path,
            {"op": "commit_checkpoint", "checkpoint": _checkpoint_to_dict(checkpoint)},
            timeout_s=self._timeout_s,
        )
        if not resp.get("ok"):
            raise WalletStateIntegrityError(
                str(resp.get("error") or "process witness commit failed")
            )

    def remediate_checkpoint(self, checkpoint: ContinuityCheckpoint) -> None:
        resp = _unix_rpc(
            self.socket_path,
            {"op": "remediate_checkpoint", "checkpoint": _checkpoint_to_dict(checkpoint)},
            timeout_s=self._timeout_s,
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
        socket_path: Path,
        witness_path: Path,
    ) -> None:
        self.proc = proc
        self.socket_path = socket_path
        self.witness_path = witness_path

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

    def client(self) -> ProcessWitnessClient:
        return ProcessWitnessClient(self.socket_path)

    def shutdown(self) -> None:
        if self.proc.poll() is None:
            try:
                _unix_rpc(self.socket_path, {"op": "shutdown"}, timeout_s=2.0)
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
    """Process-isolated signer implementing SignerAdapterProtocol over AF_UNIX IPC."""

    def __init__(
        self,
        *,
        proc: subprocess.Popen[str],
        socket_path: Path,
        key_id: str,
        algorithm: str,
        public_key_bytes: bytes,
    ) -> None:
        self._proc = proc
        self.socket_path = socket_path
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
            socket_path=socket_path,
            key_id=str(info["key_id"]),
            algorithm=str(info["algorithm"]),
            public_key_bytes=bytes.fromhex(str(info["pubkey_hex"])),
        )

    def sign_digest(self, digest_bytes: bytes) -> bytes:
        resp = _unix_rpc(
            self.socket_path,
            {"op": "sign", "message_hex": digest_bytes.hex()},
        )
        if not resp.get("ok"):
            raise RuntimeError(f"Signer IPC failure: {resp.get('error')}")
        return bytes.fromhex(str(resp["signature_hex"]))

    def attestation_metadata(self) -> Dict[str, Any]:
        return _unix_rpc(self.socket_path, {"op": "attestation"})

    def shutdown(self) -> None:
        if self._proc.poll() is None:
            try:
                _unix_rpc(self.socket_path, {"op": "shutdown"}, timeout_s=2.0)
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
    """Manages an independent Node.js Domain B approval/verification daemon."""

    def __init__(
        self,
        *,
        proc: subprocess.Popen[str],
        socket_path: Path,
        state_dir: Path,
    ) -> None:
        self.proc = proc
        self.socket_path = socket_path
        self.state_dir = state_dir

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
    ) -> DomainBProcessHandle:
        node = node_bin or shutil.which("node")
        if not node:
            raise RuntimeError("node runtime is required for DomainBProcessHandle")
        socket_path = Path(socket_path)
        state_dir = Path(state_dir)
        socket_path.parent.mkdir(parents=True, exist_ok=True)
        state_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = state_dir / "init_config.json"
        if not (state_dir / "domain_b_state.json").exists():
            cfg = {
                "wallet_id": wallet_id,
                "allowed_networks": [n.value for n in policy.allowed_networks]
                if policy
                else ["REGTEST"],
                "policy_epoch": policy_epoch,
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
        return cls(proc=proc, socket_path=socket_path, state_dir=state_dir)

    def status(self) -> Dict[str, Any]:
        return _unix_rpc(self.socket_path, {"op": "status"})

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
        return _unix_rpc(self.socket_path, {"op": "set_containment", "active": active})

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
        resp = _unix_rpc(
            self.socket_path,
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
        resp = _unix_rpc(
            self.socket_path,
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
        resp = _unix_rpc(self.socket_path, payload)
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
        if self.proc.poll() is None:
            try:
                _unix_rpc(self.socket_path, {"op": "shutdown"}, timeout_s=2.0)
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
    ) -> None:
        self._rust_bin = rust_bin or find_rust_verifier_binary()
        self._node_bin = node_bin or shutil.which("node")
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
                rust_ok = bool(proc.returncode == 0 and r_out.get("ok"))
                for v in r_out.get("violations", ()):
                    violations.append(f"rust:{v}")
            except Exception as exc:
                violations.append(f"rust:parse_error:{exc}")

        # 3. Node.js verifier
        node_ok = False
        if self._node_bin is None or not NODE_DAEMON_SCRIPT.is_file():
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
                "expected": expected_digests,
            }
            proc = subprocess.run(
                [self._node_bin, str(NODE_DAEMON_SCRIPT), "--verify-only"],
                input=json.dumps(node_req),
                text=True,
                capture_output=True,
                timeout=15,
            )
            try:
                n_out = json.loads(proc.stdout)
                node_ok = bool(proc.returncode == 0 and n_out.get("ok"))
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


def _serve_witness_daemon(socket_path: Path, witness_file: Path) -> None:
    cfg_line = sys.stdin.readline()
    cfg = json.loads(cfg_line)
    key_bytes = bytes.fromhex(str(cfg["integrity_key_hex"]))
    witness = FileContinuityWitness(witness_file, key_bytes)

    if socket_path.exists():
        socket_path.unlink()
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(socket_path))
    os.chmod(socket_path, 0o600)
    sock.listen(16)
    print(json.dumps({"ready": True, "pid": os.getpid()}), flush=True)

    try:
        while True:
            conn, _ = sock.accept()
            with conn:
                raw = b""
                while True:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    raw += chunk
                    if b"\n" in chunk:
                        break
                line = raw.split(b"\n", 1)[0].decode("utf-8").strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                    op = req.get("op")
                    if op == "exists":
                        resp: Dict[str, Any] = {"ok": True, "exists": witness.exists()}
                    elif op == "read_checkpoint":
                        cp, err = witness.read_checkpoint(str(req["wallet_id"]))
                        resp = {
                            "ok": True,
                            "checkpoint": _checkpoint_to_dict(cp) if cp else None,
                            "error": err,
                        }
                    elif op == "commit_checkpoint":
                        cp = _checkpoint_from_dict(req["checkpoint"])
                        witness.commit_checkpoint(cp)
                        resp = {"ok": True}
                    elif op == "remediate_checkpoint":
                        cp = _checkpoint_from_dict(req["checkpoint"])
                        witness.remediate_checkpoint(cp)
                        resp = {"ok": True}
                    elif op == "shutdown":
                        conn.sendall((json.dumps({"ok": True}) + "\n").encode("utf-8"))
                        return
                    else:
                        resp = {"ok": False, "error": f"unknown_op:{op}"}
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
    finally:
        sock.close()
        if socket_path.exists():
            socket_path.unlink()


def _serve_signer_daemon(socket_path: Path, key_id: str, algorithm: str) -> None:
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

    if socket_path.exists():
        socket_path.unlink()
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(socket_path))
    os.chmod(socket_path, 0o600)
    sock.listen(16)
    print(
        json.dumps(
            {
                "ready": True,
                "pid": os.getpid(),
                "key_id": key_id,
                "algorithm": algorithm,
                "pubkey_hex": pub_bytes.hex(),
            }
        ),
        flush=True,
    )
    try:
        while True:
            conn, _ = sock.accept()
            with conn:
                raw = b""
                while True:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    raw += chunk
                    if b"\n" in chunk:
                        break
                line = raw.split(b"\n", 1)[0].decode("utf-8").strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                    op = req.get("op")
                    if op == "sign":
                        sig = _sign_fn(bytes.fromhex(str(req["message_hex"])))
                        resp: Dict[str, Any] = {"ok": True, "signature_hex": sig.hex()}
                    elif op == "attestation":
                        resp = {
                            "ok": True,
                            "key_id": key_id,
                            "algorithm": algorithm,
                            "hardware_rooted": False,
                            "attestation_type": "software_process_isolation_only",
                            "hsm_protocol_compatible": True,
                            "pid": os.getpid(),
                        }
                    elif op == "shutdown":
                        conn.sendall((json.dumps({"ok": True}) + "\n").encode("utf-8"))
                        return
                    else:
                        resp = {"ok": False, "error": f"unknown_op:{op}"}
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
    finally:
        sock.close()
        if socket_path.exists():
            socket_path.unlink()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AILEE Phase 6 IPC Daemons")
    parser.add_argument("--witness-daemon", action="store_true")
    parser.add_argument("--signer-daemon", action="store_true")
    parser.add_argument("--socket", required=True)
    parser.add_argument("--witness-file")
    parser.add_argument("--key-id")
    parser.add_argument("--algorithm", default="secp256k1-ECDSA-SHA256")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.witness_daemon:
        if not args.witness_file:
            raise ValueError("--witness-file required for --witness-daemon")
        _serve_witness_daemon(Path(args.socket), Path(args.witness_file))
        return 0
    if args.signer_daemon:
        if not args.key_id:
            raise ValueError("--key-id required for --signer-daemon")
        _serve_signer_daemon(Path(args.socket), args.key_id, args.algorithm)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
