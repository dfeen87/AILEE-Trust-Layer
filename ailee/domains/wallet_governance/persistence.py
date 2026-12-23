# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Atomic-staging persistence & sequence simulator for offline wallet governance.

Provides WAL-staged, MAC-authenticated state persistence across restarts for:
  - IndependentContainmentGuard (latch, epoch, release nonce monotonic anti-replay)
  - WalletLedgerState (seen request IDs, exposed pubkeys, used addresses, nonce, velocity)
  - QuantumMigrationStateMachine (migration state, prohibited-classical anti-rollback)

Fail-closed guarantees:
  - Missing, truncated, corrupted, rolled-back, or cross-inconsistent state keeps
    execution unconditionally blocked (CONTAINED).
  - Interrupted state writes (pending WAL or leftover temp files) fail closed
    into CONTAINED across restarts.
  - Clearing containment requires explicit authorization, clean environment
    attestation, a non-replayed MAC-authenticated ContainmentReleaseToken bound
    to the active containment epoch, and explicit integrity remediation when state
    integrity was compromised.
  - Directory flushing (``os.fsync`` on parent directory) is best-effort where
    supported by the OS/filesystem; simulated write interruptions verify process-
    level fail-closed behavior and do not prove hardware or real power-cut
    durability.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
import json
import math
import os
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = None  # type: ignore[assignment]

from .contracts import (
    IntentRecord,
    NetworkMode,
    WalletCandidateTx,
    WalletDenialReason,
    WalletExecutionOutcome,
    WalletGovernanceDecision,
    WalletPolicyConfig,
    canonical_fingerprint,
)
from .layers import (
    BoundedCandidateCoordinator,
    ClassicalVerifier,
    ContainmentReleaseToken,
    GeometricWalletObserver,
    IndependentContainmentGuard,
    PQVerifierProtocol,
    WalletGovernancePipeline,
    WalletLedgerState,
)
from .migration import (
    MigrationState,
    MigrationTransitionDecision,
    MigrationTransitionEvidence,
    QuantumMigrationStateMachine,
)
from .pqc_hybrid import (
    MAX_PQ_PUBKEY_BYTES,
    PQSignatureAlgorithm,
    expected_mldsa_pubkey_bytes,
)

PERSISTENCE_SCHEMA_ID = "ailee/wallet-governance-state/v1"
ANCHOR_SCHEMA_ID = "ailee/wallet-governance-anchor/v1"
WAL_SCHEMA_ID = "ailee/wallet-governance-wal/v1"
WITNESS_SCHEMA_ID = "ailee/wallet-continuity-witness/v1"

STATE_FILENAME = "wallet_state.json"
ANCHOR_FILENAME = "wallet_state.anchor.json"
WAL_FILENAME = "wallet_state.wal.json"
GENESIS_PREV_DIGEST = "0" * 64

_STATE_DIR_LOCKS: Dict[Path, threading.RLock] = {}
_STATE_DIR_FLOCK_DEPTH: Dict[Path, int] = {}
_STATE_DIR_LOCKS_GUARD = threading.Lock()


def _get_dir_lock(target_dir: Path) -> threading.RLock:
    resolved = target_dir.resolve()
    with _STATE_DIR_LOCKS_GUARD:
        lock = _STATE_DIR_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _STATE_DIR_LOCKS[resolved] = lock
        return lock


@contextmanager
def _acquire_dir_lock(state_dir: Path) -> Iterator[None]:
    """Serialize multi-thread / multi-handle access on one state directory."""
    resolved = state_dir.resolve()
    dir_lock = _get_dir_lock(resolved)
    with dir_lock:
        depth = _STATE_DIR_FLOCK_DEPTH.get(resolved, 0)
        lock_fd: Optional[int] = None
        if depth == 0 and _fcntl is not None and resolved.parent.is_dir():
            lock_path = resolved.parent / f".{resolved.name}.ailee.lock"
            try:
                lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                _fcntl.flock(lock_fd, _fcntl.LOCK_EX)
            except OSError:
                if lock_fd is not None:
                    try:
                        os.close(lock_fd)
                    except OSError:
                        pass
                # A failed POSIX lock must not silently become a thread-only lock.
                raise
        _STATE_DIR_FLOCK_DEPTH[resolved] = depth + 1
        try:
            yield
        finally:
            remaining = _STATE_DIR_FLOCK_DEPTH.get(resolved, 1) - 1
            if remaining <= 0:
                _STATE_DIR_FLOCK_DEPTH.pop(resolved, None)
            else:
                _STATE_DIR_FLOCK_DEPTH[resolved] = remaining
            if lock_fd is not None and _fcntl is not None:
                try:
                    _fcntl.flock(lock_fd, _fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(lock_fd)
                except OSError:
                    pass


@dataclass(frozen=True)
class ContinuityCheckpoint:
    """External rollback-detection checkpoint held outside primary state_dir."""

    wallet_id: str
    state_seq: int
    payload_sha256: str
    containment_epoch: int
    policy_epoch: int
    last_release_nonce: int
    last_recovery_nonce: int
    prohibited_classical_locked: bool
    last_tx_nonce: int = 0
    rolling_spent_sats: int = 0


@runtime_checkable
class ContinuityWitnessProtocol(Protocol):
    """Protocol for independent rollback-anchor / continuity witnesses."""

    def exists(self) -> bool: ...

    def read_checkpoint(
        self, wallet_id: str
    ) -> Tuple[Optional[ContinuityCheckpoint], Optional[str]]: ...

    def commit_checkpoint(self, checkpoint: ContinuityCheckpoint) -> None: ...


def _is_non_monotonic_checkpoint(
    existing: ContinuityCheckpoint, checkpoint: ContinuityCheckpoint
) -> bool:
    return (
        checkpoint.state_seq < existing.state_seq
        or (checkpoint.state_seq == existing.state_seq and checkpoint != existing)
        or checkpoint.containment_epoch < existing.containment_epoch
        or checkpoint.policy_epoch < existing.policy_epoch
        or checkpoint.last_release_nonce < existing.last_release_nonce
        or checkpoint.last_recovery_nonce < existing.last_recovery_nonce
        or checkpoint.last_tx_nonce < existing.last_tx_nonce
        or checkpoint.rolling_spent_sats < existing.rolling_spent_sats
        or (
            existing.prohibited_classical_locked
            and not checkpoint.prohibited_classical_locked
        )
    )


class FileContinuityWitness:
    """Out-of-directory MAC-authenticated monotonic continuity witness."""

    def __init__(self, witness_path: Path, integrity_key: bytes) -> None:
        if type(integrity_key) is not bytes or len(integrity_key) == 0:
            raise ValueError("integrity_key must be non-empty bytes")
        self.witness_path = Path(witness_path)
        self._integrity_key = integrity_key

    def exists(self) -> bool:
        if self.witness_path.is_file():
            return True
        parent = self.witness_path.parent
        if parent.is_dir():
            prefix = f".{self.witness_path.name}.tmp."
            return any(p.name.startswith(prefix) for p in parent.iterdir())
        return False

    def read_checkpoint(
        self, wallet_id: str
    ) -> Tuple[Optional[ContinuityCheckpoint], Optional[str]]:
        parent = self.witness_path.parent
        with _acquire_dir_lock(self.witness_path):
            if parent.is_dir():
                prefix = f".{self.witness_path.name}.tmp."
                if any(p.name.startswith(prefix) for p in parent.iterdir()):
                    return None, "interrupted_external_witness_write"
            if not self.witness_path.is_file():
                return None, None
            try:
                raw = self.witness_path.read_bytes()
                data = json.loads(raw.decode("utf-8"))
            except Exception:
                return None, "corrupted_external_witness"
            if not isinstance(data, dict):
                return None, "corrupted_external_witness"
            if (
                data.get("schema_id") != WITNESS_SCHEMA_ID
                or data.get("wallet_id") != wallet_id
            ):
                return None, "corrupted_external_witness"
            mac_hex = data.get("mac_hex")
            if not _is_hex64(mac_hex):
                return None, "corrupted_external_witness"
            body = {k: v for k, v in data.items() if k != "mac_hex"}
            expected = _compute_mac(
                self._integrity_key, "ailee-wallet-witness-mac/v1", body
            )
            if not hmac.compare_digest(expected, str(mac_hex).lower()):
                return None, "corrupted_external_witness"
            seq = data.get("state_seq")
            digest = data.get("payload_sha256")
            c_epoch = data.get("containment_epoch")
            p_epoch = data.get("policy_epoch")
            rel_nonce = data.get("last_release_nonce")
            rec_nonce = data.get("last_recovery_nonce")
            locked = data.get("prohibited_classical_locked")
            tx_nonce = data.get("last_tx_nonce", 0)
            rolling_spent = data.get("rolling_spent_sats", 0)
            if (
                type(seq) is not int
                or seq < 1
                or not _is_hex64(digest)
                or type(c_epoch) is not int
                or c_epoch < 0
                or type(p_epoch) is not int
                or p_epoch < 1
                or type(rel_nonce) is not int
                or rel_nonce < 0
                or type(rec_nonce) is not int
                or rec_nonce < 0
                or type(locked) is not bool
                or type(tx_nonce) is not int
                or tx_nonce < 0
                or type(rolling_spent) is not int
                or rolling_spent < 0
            ):
                return None, "corrupted_external_witness"
            return (
                ContinuityCheckpoint(
                    wallet_id=wallet_id,
                    state_seq=seq,
                    payload_sha256=str(digest).lower(),
                    containment_epoch=c_epoch,
                    policy_epoch=p_epoch,
                    last_release_nonce=rel_nonce,
                    last_recovery_nonce=rec_nonce,
                    prohibited_classical_locked=locked,
                    last_tx_nonce=tx_nonce,
                    rolling_spent_sats=rolling_spent,
                ),
                None,
            )

    def commit_checkpoint(self, checkpoint: ContinuityCheckpoint) -> None:
        parent = self.witness_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        with _acquire_dir_lock(self.witness_path):
            existing, err = self.read_checkpoint(checkpoint.wallet_id)
            if err is not None:
                raise WalletStateIntegrityError(
                    f"cannot overwrite damaged external witness: {err}"
                )
            if existing is not None:
                if _is_non_monotonic_checkpoint(existing, checkpoint):
                    raise WalletStateIntegrityError(
                        "external witness refused non-monotonic checkpoint regression"
                    )
            self._write_checkpoint_unlocked(checkpoint)

    def _write_checkpoint_unlocked(self, checkpoint: ContinuityCheckpoint) -> None:
        parent = self.witness_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        body = {
            "schema_id": WITNESS_SCHEMA_ID,
            "wallet_id": checkpoint.wallet_id,
            "state_seq": checkpoint.state_seq,
            "payload_sha256": checkpoint.payload_sha256.lower(),
            "containment_epoch": checkpoint.containment_epoch,
            "policy_epoch": checkpoint.policy_epoch,
            "last_release_nonce": checkpoint.last_release_nonce,
            "last_recovery_nonce": checkpoint.last_recovery_nonce,
            "prohibited_classical_locked": checkpoint.prohibited_classical_locked,
            "last_tx_nonce": checkpoint.last_tx_nonce,
            "rolling_spent_sats": checkpoint.rolling_spent_sats,
        }
        mac_hex = _compute_mac(
            self._integrity_key, "ailee-wallet-witness-mac/v1", body
        )
        _atomic_write_bytes(
            self.witness_path,
            _canonical_json_bytes({**body, "mac_hex": mac_hex}) + b"\n",
        )

    def remediate_checkpoint(self, checkpoint: ContinuityCheckpoint) -> None:
        """Replace a damaged/stale witness ONLY during quorum-authenticated remediation.

        If a readable checkpoint still exists, strict monotonicity MUST still hold.
        """
        parent = self.witness_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        with _acquire_dir_lock(self.witness_path):
            existing, _ = self.read_checkpoint(checkpoint.wallet_id)
            if existing is not None and _is_non_monotonic_checkpoint(existing, checkpoint):
                raise WalletStateIntegrityError(
                    "remediation refused non-monotonic witness checkpoint regression"
                )
            self._write_checkpoint_unlocked(checkpoint)


class QuorumContinuityWitness:
    """Threshold M-of-N witness tolerating up to (N - M) witness corruptions/outages."""

    def __init__(
        self,
        witnesses: Sequence[ContinuityWitnessProtocol],
        *,
        min_quorum: int = 2,
    ) -> None:
        items = tuple(witnesses)
        if len(items) < 2:
            raise ValueError("QuorumContinuityWitness requires at least 2 witnesses")
        if type(min_quorum) is not int or min_quorum < 1 or min_quorum > len(items):
            raise ValueError("min_quorum must satisfy 1 <= min_quorum <= len(witnesses)")
        # Enforce distinct paths and integrity keys when FileContinuityWitness instances are supplied
        file_witnesses = [
            w for w in items if isinstance(w, FileContinuityWitness)
        ]
        paths = [w.witness_path.resolve() for w in file_witnesses]
        if len(set(paths)) != len(paths):
            raise ValueError("QuorumContinuityWitness paths must be distinct")
        keys = [w._integrity_key for w in file_witnesses]
        if len(set(keys)) != len(keys):
            raise ValueError("QuorumContinuityWitness integrity keys must be distinct")
        self._witnesses = items
        self.min_quorum = min_quorum

    @property
    def witnesses(self) -> Tuple[ContinuityWitnessProtocol, ...]:
        return self._witnesses

    def exists(self) -> bool:
        return any(w.exists() for w in self._witnesses)

    def read_checkpoint(
        self, wallet_id: str
    ) -> Tuple[Optional[ContinuityCheckpoint], Optional[str]]:
        counts: Dict[ContinuityCheckpoint, int] = {}
        any_none = 0
        any_err = False
        for w in self._witnesses:
            try:
                cp, err = w.read_checkpoint(wallet_id)
            except Exception:
                any_err = True
                continue
            if err is not None:
                any_err = True
                continue
            if cp is None:
                any_none += 1
            else:
                counts[cp] = counts.get(cp, 0) + 1

        if counts:
            quorum_cps = [cp for cp, cnt in counts.items() if cnt >= self.min_quorum]
            if len(quorum_cps) == 1:
                best = quorum_cps[0]
                # Reject if any surviving readable witness holds a strictly newer sequence
                for other in counts:
                    if other.state_seq > best.state_seq:
                        return None, "quorum_witness_behind_newer_peer"
                return best, None
            return None, "quorum_witness_insufficient_agreement"
        if any_err:
            return None, "quorum_witness_fault"
        if any_none == len(self._witnesses):
            return None, None
        return None, "quorum_witness_fault"

    def _commit_with_fn(
        self, checkpoint: ContinuityCheckpoint, *, remediate: bool
    ) -> None:
        # Check healthy peers first so we never advance onto a witness quorum behind a newer peer
        for w in self._witnesses:
            try:
                existing, _ = w.read_checkpoint(checkpoint.wallet_id)
            except Exception:
                existing = None
            if existing is not None and _is_non_monotonic_checkpoint(existing, checkpoint):
                raise WalletStateIntegrityError(
                    "quorum witness refused non-monotonic checkpoint regression"
                )
        successes = 0
        for w in self._witnesses:
            try:
                if remediate and hasattr(w, "remediate_checkpoint"):
                    w.remediate_checkpoint(checkpoint)  # type: ignore[attr-defined]
                else:
                    w.commit_checkpoint(checkpoint)
                successes += 1
            except Exception:
                continue
        if successes < self.min_quorum:
            raise WalletStateIntegrityError(
                f"quorum witness commit failed ({successes}/{self.min_quorum})"
            )

    def commit_checkpoint(self, checkpoint: ContinuityCheckpoint) -> None:
        self._commit_with_fn(checkpoint, remediate=False)

    def remediate_checkpoint(self, checkpoint: ContinuityCheckpoint) -> None:
        self._commit_with_fn(checkpoint, remediate=True)


class WalletStateIntegrityError(RuntimeError):
    """Raised when initializing over existing or corrupted wallet state."""


@dataclass(frozen=True)
class RecoveryRequest:
    """Explicit operator recovery request for a contained offline wallet."""

    token: Optional[ContainmentReleaseToken]
    environment_attested_clean: bool = True
    explicit_authorization: bool = True
    acknowledge_integrity_fault: bool = False
    reason: str = "operator_authorized_recovery"


@dataclass(frozen=True)
class RecoveryDecision:
    """Auditable outcome of a containment recovery attempt."""

    recovered: bool
    containment_active: bool
    reason: str
    containment_epoch: int
    last_release_nonce: int
    integrity_compromised: bool
    audit_digest: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "audit_digest",
            canonical_fingerprint(
                "wallet-containment-recovery/v1",
                {
                    "recovered": self.recovered,
                    "containment_active": self.containment_active,
                    "reason": self.reason,
                    "containment_epoch": self.containment_epoch,
                    "last_release_nonce": self.last_release_nonce,
                    "integrity_compromised": self.integrity_compromised,
                },
            ),
        )


@dataclass(frozen=True)
class PersistedWalletStatus:
    """Read-only diagnostic snapshot of persisted wallet governance state."""

    wallet_id: str
    initialized: bool
    containment_active: bool
    containment_reason: Optional[str]
    containment_epoch: int
    consecutive_rejections: int
    last_release_nonce: int
    failed_recovery_attempts: int
    integrity_compromised: bool
    state_seq: int
    last_nonce: int
    rolling_spent_sats: int
    migration_state: MigrationState
    prohibited_classical_locked: bool
    state_digest: Optional[str]
    policy_epoch: int = 1
    last_recovery_nonce: int = 0
    prev_state_digest: Optional[str] = None
    witness_verified: Optional[bool] = None


def _canonical_json_bytes(payload: object) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compute_mac(integrity_key: bytes, domain: str, payload: object) -> str:
    return hmac.new(
        integrity_key,
        _canonical_json_bytes([domain, payload]),
        hashlib.sha256,
    ).hexdigest()


def _is_non_bool_int(value: object) -> bool:
    return type(value) is int


def _is_hex64(value: object) -> bool:
    if type(value) is not str or len(value) != 64:
        return False
    try:
        bytes.fromhex(value)
        return True
    except ValueError:
        return False


def _is_str_list(value: object) -> bool:
    return isinstance(value, list) and all(
        type(item) is str and len(item) > 0 for item in value
    )


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Write data via temp file + file fsync + os.replace, with best-effort dir sync.

    On interrupted write / I/O failure, intentionally leaves the staging file
    on disk rather than erasing interruption evidence so restarts fail closed.
    Directory flushing is best-effort (OSError ignored where unsupported) and
    does not establish durability across a real power cut.
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.tmp.",
        dir=str(target_path.parent),
    )
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_name, target_path)

    # Best-effort directory flush only; does not prove real power-cut durability.
    try:
        dir_fd = os.open(str(target_path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _find_temp_artifacts(state_dir: Path) -> List[Path]:
    if not state_dir.is_dir():
        return []
    artifacts: List[Path] = []
    for entry in sorted(state_dir.iterdir()):
        name = entry.name
        if ".tmp." in name or name.endswith(".tmp"):
            artifacts.append(entry)
    return artifacts


def _cleanup_temp_artifacts(state_dir: Path) -> None:
    for path in _find_temp_artifacts(state_dir):
        try:
            if path.is_file() or path.is_symlink():
                path.unlink()
        except OSError:
            pass


@dataclass(frozen=True)
class _LoadedRecoveryHints:
    containment_epoch: int = 0
    last_release_nonce: int = 0
    prohibited_classical_locked: bool = False
    state_seq: int = 0
    policy_epoch: int = 1
    last_recovery_nonce: int = 0
    has_governance_state: bool = False


@dataclass(frozen=True)
class _ValidatedBundle:
    state_seq: int
    payload_sha256: str
    ledger: WalletLedgerState
    containment_latched: bool
    containment_reason: Optional[str]
    consecutive_rejections: int
    containment_epoch: int
    last_release_nonce: int
    integrity_compromised: bool
    failed_recovery_attempts: int
    migration_state: MigrationState
    prohibited_classical_locked: bool
    governance_state: Optional[Dict[str, Any]] = None


def policy_to_snapshot(policy: WalletPolicyConfig) -> Dict[str, Any]:
    """Serialize WalletPolicyConfig into a deterministic JSON-compatible dict."""
    if not isinstance(policy, WalletPolicyConfig):
        raise TypeError("policy must be a WalletPolicyConfig")
    if policy.allow_geometric_veto:
        raise ValueError("Phase 5 policy snapshot requires allow_geometric_veto=False")
    return {
        "allowed_networks": [net.value for net in policy.allowed_networks],
        "min_policy_version": policy.min_policy_version,
        "forbid_address_reuse": policy.forbid_address_reuse,
        "forbid_quantum_exposed_scripts": policy.forbid_quantum_exposed_scripts,
        "max_spend_sats": policy.max_spend_sats,
        "daily_velocity_limit_sats": policy.daily_velocity_limit_sats,
        "max_fee_sats": policy.max_fee_sats,
        "max_fee_rate_sat_vb": float(policy.max_fee_rate_sat_vb),
        "max_age_ms": policy.max_age_ms,
        "require_pq_hybrid": policy.require_pq_hybrid,
        "allow_geometric_veto": policy.allow_geometric_veto,
        "max_regeneration_attempts": policy.max_regeneration_attempts,
        "nominal_spend_baseline_sats": policy.nominal_spend_baseline_sats,
        "nominal_fee_rate_baseline_sat_vb": float(
            policy.nominal_fee_rate_baseline_sat_vb
        ),
        "require_pq_approvers": policy.require_pq_approvers,
        "enforce_enrolled_pubkeys": policy.enforce_enrolled_pubkeys,
        "enrolled_pq_pubkeys": sorted(
            {k.strip().lower() for k in policy.enrolled_pq_pubkeys if k.strip()}
        ),
        "enrolled_classical_pubkeys": sorted(
            {k.strip().lower() for k in policy.enrolled_classical_pubkeys if k.strip()}
        ),
        "require_hybrid_binding": policy.require_hybrid_binding,
        "require_bound_inputs": policy.require_bound_inputs,
        "require_explicit_eval_time": policy.require_explicit_eval_time,
        "require_cross_domain_policy_transition": policy.require_cross_domain_policy_transition,
        "require_cross_domain_remediation": policy.require_cross_domain_remediation,
    }


def policy_from_snapshot(raw: object) -> WalletPolicyConfig:
    """Validate and reconstruct WalletPolicyConfig from a persisted snapshot."""
    if not isinstance(raw, dict):
        raise ValueError("policy_snapshot must be a dict")
    nets_raw = raw.get("allowed_networks")
    if not _is_str_list(nets_raw) or not nets_raw:
        raise ValueError("policy_snapshot.allowed_networks invalid")
    networks = tuple(NetworkMode(str(n)) for n in nets_raw)
    if any(n not in (NetworkMode.REGTEST, NetworkMode.TESTNET) for n in networks):
        raise ValueError("policy_snapshot.allowed_networks must be simulated networks")

    int_fields = (
        "min_policy_version",
        "max_spend_sats",
        "daily_velocity_limit_sats",
        "max_fee_sats",
        "max_age_ms",
        "max_regeneration_attempts",
        "nominal_spend_baseline_sats",
    )
    for key in int_fields:
        val = raw.get(key)
        if type(val) is not int or val < 1:
            raise ValueError(f"policy_snapshot.{key} must be int >= 1")

    bool_fields = (
        "forbid_address_reuse",
        "forbid_quantum_exposed_scripts",
        "require_pq_hybrid",
        "allow_geometric_veto",
    )
    for key in bool_fields:
        if type(raw.get(key)) is not bool:
            raise ValueError(f"policy_snapshot.{key} must be bool")
    if raw["allow_geometric_veto"] is not False:
        raise ValueError("policy_snapshot.allow_geometric_veto must be False")

    fee_rate = raw.get("max_fee_rate_sat_vb")
    nom_rate = raw.get("nominal_fee_rate_baseline_sat_vb")
    if (
        isinstance(fee_rate, bool)
        or not isinstance(fee_rate, (int, float))
        or not math.isfinite(float(fee_rate))
        or float(fee_rate) <= 0.0
    ):
        raise ValueError("policy_snapshot.max_fee_rate_sat_vb must be positive number")
    if (
        isinstance(nom_rate, bool)
        or not isinstance(nom_rate, (int, float))
        or not math.isfinite(float(nom_rate))
        or float(nom_rate) <= 0.0
    ):
        raise ValueError(
            "policy_snapshot.nominal_fee_rate_baseline_sat_vb must be positive number"
        )

    optional_bool_fields = (
        "require_pq_approvers",
        "enforce_enrolled_pubkeys",
        "require_hybrid_binding",
        "require_bound_inputs",
        "require_explicit_eval_time",
        "require_cross_domain_policy_transition",
        "require_cross_domain_remediation",
    )
    opt_bools: Dict[str, bool] = {}
    for key in optional_bool_fields:
        if key in raw:
            if type(raw[key]) is not bool:
                raise ValueError(f"policy_snapshot.{key} must be bool")
            opt_bools[key] = raw[key]
        else:
            opt_bools[key] = False

    enrolled_pq: Tuple[str, ...] = ()
    if "enrolled_pq_pubkeys" in raw:
        norm_pq = _normalize_str_set_list(raw["enrolled_pq_pubkeys"], lowercase=True)
        if norm_pq is None:
            raise ValueError("policy_snapshot.enrolled_pq_pubkeys invalid")
        enrolled_pq = tuple(norm_pq)
    enrolled_c: Tuple[str, ...] = ()
    if "enrolled_classical_pubkeys" in raw:
        norm_c = _normalize_str_set_list(
            raw["enrolled_classical_pubkeys"], lowercase=True
        )
        if norm_c is None:
            raise ValueError("policy_snapshot.enrolled_classical_pubkeys invalid")
        enrolled_c = tuple(norm_c)

    return WalletPolicyConfig(
        allowed_networks=networks,
        min_policy_version=raw["min_policy_version"],
        forbid_address_reuse=raw["forbid_address_reuse"],
        forbid_quantum_exposed_scripts=raw["forbid_quantum_exposed_scripts"],
        max_spend_sats=raw["max_spend_sats"],
        daily_velocity_limit_sats=raw["daily_velocity_limit_sats"],
        max_fee_sats=raw["max_fee_sats"],
        max_fee_rate_sat_vb=float(fee_rate),
        max_age_ms=raw["max_age_ms"],
        require_pq_hybrid=raw["require_pq_hybrid"],
        allow_geometric_veto=False,
        max_regeneration_attempts=raw["max_regeneration_attempts"],
        nominal_spend_baseline_sats=raw["nominal_spend_baseline_sats"],
        nominal_fee_rate_baseline_sat_vb=float(nom_rate),
        require_pq_approvers=opt_bools["require_pq_approvers"],
        enforce_enrolled_pubkeys=opt_bools["enforce_enrolled_pubkeys"],
        enrolled_pq_pubkeys=enrolled_pq,
        enrolled_classical_pubkeys=enrolled_c,
        require_hybrid_binding=opt_bools["require_hybrid_binding"],
        require_bound_inputs=opt_bools["require_bound_inputs"],
        require_explicit_eval_time=opt_bools["require_explicit_eval_time"],
        require_cross_domain_policy_transition=opt_bools[
            "require_cross_domain_policy_transition"
        ],
        require_cross_domain_remediation=opt_bools[
            "require_cross_domain_remediation"
        ],
    )


def _normalize_str_set_list(
    raw: object, *, lowercase: bool = False
) -> Optional[List[str]]:
    if not isinstance(raw, list):
        return None
    seen: set[str] = set()
    for item in raw:
        if type(item) is not str:
            return None
        clean = item.strip()
        if not clean:
            return None
        if lowercase:
            clean = clean.lower()
        seen.add(clean)
    return sorted(seen)


def _parse_normalized_approvers(
    raw: object,
) -> Optional[Tuple[List[Dict[str, str]], Dict[str, str], set[str]]]:
    if not isinstance(raw, list) or not raw:
        return None
    by_id: Dict[str, str] = {}
    pubkeys: set[str] = set()
    entries: List[Dict[str, str]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            return None
        if set(entry.keys()) != {"approver_id", "algorithm", "pubkey_hex"}:
            return None
        aid = entry.get("approver_id")
        alg = entry.get("algorithm")
        pub = entry.get("pubkey_hex")
        if type(aid) is not str or not aid.strip():
            return None
        clean_id = aid.strip()
        allowed_algs = {
            "Ed25519",
            "secp256k1-ECDSA-SHA256",
            *(a.value for a in PQSignatureAlgorithm),
        }
        if alg not in allowed_algs or type(pub) is not str:
            return None
        clean_pub = pub.strip().lower()
        try:
            pub_bytes = bytes.fromhex(clean_pub)
        except ValueError:
            return None
        if alg == "Ed25519" and len(pub_bytes) != 32:
            return None
        elif alg == "secp256k1-ECDSA-SHA256" and (
            len(pub_bytes) != 33 or pub_bytes[0] not in (0x02, 0x03)
        ):
            return None
        elif alg in (
            PQSignatureAlgorithm.ML_DSA_44.value,
            PQSignatureAlgorithm.ML_DSA_65.value,
            PQSignatureAlgorithm.ML_DSA_87.value,
        ):
            exp_len = expected_mldsa_pubkey_bytes(PQSignatureAlgorithm(alg))
            if exp_len is None or len(pub_bytes) != exp_len:
                return None
        elif alg in (
            PQSignatureAlgorithm.SLH_DSA_SHA2_128S.value,
            PQSignatureAlgorithm.SLH_DSA_SHA2_128F.value,
        ):
            if not pub_bytes or len(pub_bytes) > MAX_PQ_PUBKEY_BYTES:
                return None
        if clean_id in by_id or clean_pub in pubkeys:
            return None
        by_id[clean_id] = clean_pub
        pubkeys.add(clean_pub)
        entries.append(
            {
                "approver_id": clean_id,
                "algorithm": alg,
                "pubkey_hex": clean_pub,
            }
        )
    entries.sort(key=lambda item: item["approver_id"])
    return entries, by_id, pubkeys


def normalize_governance_state(raw: object) -> Optional[Dict[str, Any]]:
    """Validate and canonicalize persisted Phase 5C governance state."""
    if not isinstance(raw, dict):
        return None
    required_keys = {
        "policy_epoch",
        "prev_payload_sha256",
        "last_recovery_nonce",
        "consumed_intent_ids",
        "consumed_recovery_ids",
        "consumed_transition_ids",
        "intent_min_quorum",
        "min_intent_quorum_floor",
        "intent_approvers",
        "recovery_min_quorum",
        "min_recovery_quorum_floor",
        "recovery_approvers",
        "revoked_approver_ids",
        "revoked_pubkeys",
        "known_bitcoin_pubkeys",
        "policy_snapshot",
    }
    optional_keys = {"monotonic_eval_time_ms"}
    raw_keys = set(raw.keys())
    if not required_keys.issubset(raw_keys) or not raw_keys.issubset(
        required_keys | optional_keys
    ):
        return None

    policy_epoch = raw["policy_epoch"]
    prev_sha = raw["prev_payload_sha256"]
    last_rec_nonce = raw["last_recovery_nonce"]
    i_quorum = raw["intent_min_quorum"]
    i_floor = raw["min_intent_quorum_floor"]
    r_quorum = raw["recovery_min_quorum"]
    r_floor = raw["min_recovery_quorum_floor"]
    if (
        not _is_non_bool_int(policy_epoch)
        or policy_epoch < 1
        or not _is_hex64(prev_sha)
        or not _is_non_bool_int(last_rec_nonce)
        or last_rec_nonce < 0
        or not _is_non_bool_int(i_floor)
        or i_floor < 1
        or not _is_non_bool_int(i_quorum)
        or i_quorum < i_floor
        or not _is_non_bool_int(r_floor)
        or r_floor < 1
        or not _is_non_bool_int(r_quorum)
        or r_quorum < r_floor
    ):
        return None

    c_intents = _normalize_str_set_list(raw["consumed_intent_ids"])
    c_recs = _normalize_str_set_list(raw["consumed_recovery_ids"])
    c_trans = _normalize_str_set_list(raw["consumed_transition_ids"])
    rev_ids = _normalize_str_set_list(raw["revoked_approver_ids"])
    rev_pks = _normalize_str_set_list(raw["revoked_pubkeys"], lowercase=True)
    btc_pks = _normalize_str_set_list(raw["known_bitcoin_pubkeys"], lowercase=True)
    if (
        c_intents is None
        or c_recs is None
        or c_trans is None
        or rev_ids is None
        or rev_pks is None
        or btc_pks is None
    ):
        return None

    parsed_intent = _parse_normalized_approvers(raw["intent_approvers"])
    parsed_recovery = _parse_normalized_approvers(raw["recovery_approvers"])
    if parsed_intent is None or parsed_recovery is None:
        return None
    i_entries, i_by_id, i_pks = parsed_intent
    r_entries, r_by_id, r_pks = parsed_recovery

    if i_quorum > len(i_entries) or r_quorum > len(r_entries):
        return None
    if i_pks & r_pks:
        return None
    if set(i_by_id) & set(r_by_id):
        return None
    rev_id_set = set(rev_ids)
    rev_pk_set = set(rev_pks)
    btc_pk_set = set(btc_pks)
    if (set(i_by_id.keys()) | set(r_by_id.keys())) & rev_id_set:
        return None
    if (i_pks | r_pks) & (rev_pk_set | btc_pk_set):
        return None

    try:
        policy_cfg = policy_from_snapshot(raw["policy_snapshot"])
        clean_policy_snap = policy_to_snapshot(policy_cfg)
    except Exception:
        return None

    out_gov: Dict[str, Any] = {
        "policy_epoch": policy_epoch,
        "prev_payload_sha256": str(prev_sha).lower(),
        "last_recovery_nonce": last_rec_nonce,
        "consumed_intent_ids": c_intents,
        "consumed_recovery_ids": c_recs,
        "consumed_transition_ids": c_trans,
        "intent_min_quorum": i_quorum,
        "min_intent_quorum_floor": i_floor,
        "intent_approvers": i_entries,
        "recovery_min_quorum": r_quorum,
        "min_recovery_quorum_floor": r_floor,
        "recovery_approvers": r_entries,
        "revoked_approver_ids": rev_ids,
        "revoked_pubkeys": rev_pks,
        "known_bitcoin_pubkeys": btc_pks,
        "policy_snapshot": clean_policy_snap,
    }
    if "monotonic_eval_time_ms" in raw:
        mono_ts = raw["monotonic_eval_time_ms"]
        if not _is_non_bool_int(mono_ts) or mono_ts < 0:
            return None
        out_gov["monotonic_eval_time_ms"] = mono_ts
    return out_gov


class WalletStateStore:
    """MAC-authenticated, WAL-protected atomic persistence store."""

    def __init__(
        self,
        state_dir: Path,
        wallet_id: str,
        integrity_key: bytes,
    ) -> None:
        if type(wallet_id) is not str or not wallet_id.strip():
            raise ValueError("wallet_id must be a non-empty string")
        if type(integrity_key) is not bytes or len(integrity_key) == 0:
            raise ValueError("integrity_key must be non-empty bytes")
        self.state_dir = Path(state_dir)
        self.wallet_id = wallet_id
        self._integrity_key = integrity_key

    @property
    def state_path(self) -> Path:
        return self.state_dir / STATE_FILENAME

    @property
    def anchor_path(self) -> Path:
        return self.state_dir / ANCHOR_FILENAME

    @property
    def wal_path(self) -> Path:
        return self.state_dir / WAL_FILENAME

    def has_any_artifacts(self) -> bool:
        if not self.state_dir.exists():
            return False
        return (
            self.state_path.exists()
            or self.anchor_path.exists()
            or self.wal_path.exists()
            or bool(_find_temp_artifacts(self.state_dir))
        )

    def _build_state_envelope(
        self,
        *,
        state_seq: int,
        ledger: WalletLedgerState,
        containment: IndependentContainmentGuard,
        migration: QuantumMigrationStateMachine,
        governance_state: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bytes, str]:
        body: Dict[str, Any] = {
            "schema_id": PERSISTENCE_SCHEMA_ID,
            "wallet_id": self.wallet_id,
            "state_seq": state_seq,
            "ledger": {
                "exposed_pubkeys": sorted(ledger.exposed_pubkeys),
                "used_addresses": sorted(ledger.used_addresses),
                "seen_request_ids": sorted(ledger.seen_request_ids),
                "last_nonce": ledger.last_nonce,
                "rolling_spent_sats": ledger.rolling_spent_sats,
            },
            "containment": {
                "latched": containment.active,
                "reason": containment.trigger_reason,
                "consecutive_rejections": containment.consecutive_rejections,
                "containment_epoch": containment.containment_epoch,
                "last_release_nonce": containment.last_release_nonce,
                "integrity_compromised": containment.integrity_compromised,
                "failed_recovery_attempts": containment.failed_recovery_attempts,
            },
            "migration": {
                "state": migration.state.value,
                "prohibited_classical_locked": migration.prohibited_classical_locked,
            },
        }
        if governance_state is not None:
            clean_gov = normalize_governance_state(governance_state)
            if clean_gov is None:
                raise ValueError("invalid Phase 5C governance_state for persistence")
            body["governance_state"] = clean_gov
        payload_sha256 = _sha256_hex(_canonical_json_bytes(body))
        mac_hex = _compute_mac(
            self._integrity_key,
            "ailee-wallet-state-mac/v1",
            {"payload_sha256": payload_sha256},
        )
        envelope = {
            **body,
            "payload_sha256": payload_sha256,
            "mac_hex": mac_hex,
        }
        return _canonical_json_bytes(envelope) + b"\n", payload_sha256

    def _build_anchor_bytes(
        self,
        *,
        committed_seq: int,
        committed_digest: str,
        containment: IndependentContainmentGuard,
        migration: QuantumMigrationStateMachine,
        governance_state: Optional[Dict[str, Any]] = None,
    ) -> bytes:
        body: Dict[str, Any] = {
            "schema_id": ANCHOR_SCHEMA_ID,
            "wallet_id": self.wallet_id,
            "committed_seq": committed_seq,
            "committed_digest": committed_digest,
            "containment_epoch": containment.containment_epoch,
            "last_release_nonce": containment.last_release_nonce,
            "prohibited_classical_locked": migration.prohibited_classical_locked,
        }
        if governance_state is not None:
            clean_gov = normalize_governance_state(governance_state)
            if clean_gov is None:
                raise ValueError("invalid Phase 5C governance_state for anchor")
            body["governance_digest"] = _sha256_hex(_canonical_json_bytes(clean_gov))
            body["policy_epoch"] = clean_gov["policy_epoch"]
            body["last_recovery_nonce"] = clean_gov["last_recovery_nonce"]
            body["prev_payload_sha256"] = clean_gov["prev_payload_sha256"]
        mac_hex = _compute_mac(self._integrity_key, "ailee-wallet-anchor-mac/v1", body)
        return _canonical_json_bytes({**body, "mac_hex": mac_hex}) + b"\n"

    def _build_wal_bytes(
        self,
        *,
        status: str,
        target_seq: int,
        target_digest: str,
    ) -> bytes:
        body = {
            "schema_id": WAL_SCHEMA_ID,
            "wallet_id": self.wallet_id,
            "status": status,
            "committed_seq": target_seq,
            "committed_digest": target_digest,
        }
        mac_hex = _compute_mac(self._integrity_key, "ailee-wallet-wal-mac/v1", body)
        return _canonical_json_bytes({**body, "mac_hex": mac_hex}) + b"\n"

    def commit_atomic(
        self,
        *,
        state_seq: int,
        ledger: WalletLedgerState,
        containment: IndependentContainmentGuard,
        migration: QuantumMigrationStateMachine,
        cleanup_stale_temps: bool = False,
        governance_state: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Persist state via WAL -> primary -> anchor -> WAL-committed sequence."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        clean_gov: Optional[Dict[str, Any]] = None
        if governance_state is not None:
            clean_gov = normalize_governance_state(governance_state)
            if clean_gov is None:
                raise ValueError("invalid Phase 5C governance_state for commit")
        state_bytes, payload_sha256 = self._build_state_envelope(
            state_seq=state_seq,
            ledger=ledger,
            containment=containment,
            migration=migration,
            governance_state=clean_gov,
        )
        anchor_bytes = self._build_anchor_bytes(
            committed_seq=state_seq,
            committed_digest=payload_sha256,
            containment=containment,
            migration=migration,
            governance_state=clean_gov,
        )
        wal_pending = self._build_wal_bytes(
            status="PENDING",
            target_seq=state_seq,
            target_digest=payload_sha256,
        )
        wal_committed = self._build_wal_bytes(
            status="COMMITTED",
            target_seq=state_seq,
            target_digest=payload_sha256,
        )

        # 1. Write-ahead intent sentinel
        _atomic_write_bytes(self.wal_path, wal_pending)
        # 2. Primary state snapshot
        _atomic_write_bytes(self.state_path, state_bytes)
        # 3. Monotonic anchor
        _atomic_write_bytes(self.anchor_path, anchor_bytes)
        # 4. Finalize WAL status
        _atomic_write_bytes(self.wal_path, wal_committed)

        if cleanup_stale_temps:
            _cleanup_temp_artifacts(self.state_dir)
        return payload_sha256

    def _read_verified_json(
        self,
        path: Path,
        *,
        expected_schema: str,
        mac_domain: str,
        mac_fields_fn: Optional[Callable[[Dict[str, Any]], object]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not path.is_file():
            return None
        try:
            raw = path.read_bytes()
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        if data.get("schema_id") != expected_schema:
            return None
        if data.get("wallet_id") != self.wallet_id:
            return None
        mac_hex = data.get("mac_hex")
        if not _is_hex64(mac_hex):
            return None
        body = {k: v for k, v in data.items() if k not in ("mac_hex", "payload_sha256")}
        mac_input = mac_fields_fn(data) if mac_fields_fn is not None else body
        expected_mac = _compute_mac(self._integrity_key, mac_domain, mac_input)
        if not hmac.compare_digest(expected_mac, str(mac_hex).lower()):
            return None
        return data

    def _extract_hints(self) -> _LoadedRecoveryHints:
        epoch = 0
        rel_nonce = 0
        locked = False
        seq = 0
        pol_epoch = 1
        rec_nonce = 0
        has_gov = False

        anchor = self._read_verified_json(
            self.anchor_path,
            expected_schema=ANCHOR_SCHEMA_ID,
            mac_domain="ailee-wallet-anchor-mac/v1",
        )
        if anchor is not None:
            a_epoch = anchor.get("containment_epoch")
            a_rel = anchor.get("last_release_nonce")
            a_seq = anchor.get("committed_seq")
            a_pol = anchor.get("policy_epoch")
            a_rec = anchor.get("last_recovery_nonce")
            if isinstance(a_epoch, int) and type(a_epoch) is int:
                epoch = max(epoch, a_epoch)
            if isinstance(a_rel, int) and type(a_rel) is int:
                rel_nonce = max(rel_nonce, a_rel)
            if anchor.get("prohibited_classical_locked") is True:
                locked = True
            if isinstance(a_seq, int) and type(a_seq) is int:
                seq = max(seq, a_seq)
            if type(a_pol) is int and a_pol >= 1:
                pol_epoch = max(pol_epoch, a_pol)
                has_gov = True
            if type(a_rec) is int and a_rec >= 0:
                rec_nonce = max(rec_nonce, a_rec)

        state_data = self._read_verified_json(
            self.state_path,
            expected_schema=PERSISTENCE_SCHEMA_ID,
            mac_domain="ailee-wallet-state-mac/v1",
            mac_fields_fn=lambda d: {"payload_sha256": d.get("payload_sha256")},
        )
        if state_data is not None:
            body = {
                k: v
                for k, v in state_data.items()
                if k not in ("mac_hex", "payload_sha256")
            }
            if state_data.get("payload_sha256") == _sha256_hex(
                _canonical_json_bytes(body)
            ):
                cont = state_data.get("containment")
                mig = state_data.get("migration")
                gov = state_data.get("governance_state")
                if isinstance(cont, dict):
                    c_epoch = cont.get("containment_epoch")
                    c_rel = cont.get("last_release_nonce")
                    if isinstance(c_epoch, int) and type(c_epoch) is int:
                        epoch = max(epoch, c_epoch)
                    if isinstance(c_rel, int) and type(c_rel) is int:
                        rel_nonce = max(rel_nonce, c_rel)
                if (
                    isinstance(mig, dict)
                    and mig.get("prohibited_classical_locked") is True
                ):
                    locked = True
                s_seq = state_data.get("state_seq")
                if isinstance(s_seq, int) and type(s_seq) is int:
                    seq = max(seq, s_seq)
                if isinstance(gov, dict):
                    has_gov = True
                    g_pol = gov.get("policy_epoch")
                    g_rec = gov.get("last_recovery_nonce")
                    if type(g_pol) is int and g_pol >= 1:
                        pol_epoch = max(pol_epoch, g_pol)
                    if type(g_rec) is int and g_rec >= 0:
                        rec_nonce = max(rec_nonce, g_rec)

        return _LoadedRecoveryHints(
            containment_epoch=epoch,
            last_release_nonce=rel_nonce,
            prohibited_classical_locked=locked,
            state_seq=seq,
            policy_epoch=pol_epoch,
            last_recovery_nonce=rec_nonce,
            has_governance_state=has_gov,
        )

    def load_and_validate(
        self,
    ) -> Tuple[Optional[_ValidatedBundle], Optional[str], _LoadedRecoveryHints]:
        """Load and cross-validate WAL, anchor, and primary state files.

        Returns (bundle, None, hints) when intact, or (None, failure_reason, hints)
        when missing, interrupted, corrupted, rolled back, or semantically inconsistent.
        """
        hints = self._extract_hints()

        if not self.state_dir.is_dir():
            return None, "missing_state_directory", hints

        if _find_temp_artifacts(self.state_dir):
            return None, "interrupted_state_write_temp_artifact", hints

        if not self.wal_path.exists():
            if self.state_path.exists() or self.anchor_path.exists():
                return None, "missing_wal_sentinel", hints
            return None, "missing_persisted_state", hints

        wal_data = self._read_verified_json(
            self.wal_path,
            expected_schema=WAL_SCHEMA_ID,
            mac_domain="ailee-wallet-wal-mac/v1",
        )
        if wal_data is None:
            return None, "corrupted_wal_state", hints
        if wal_data.get("status") != "COMMITTED":
            return None, "interrupted_state_write_wal_pending", hints

        if not self.anchor_path.exists():
            return None, "missing_state_anchor", hints
        anchor_data = self._read_verified_json(
            self.anchor_path,
            expected_schema=ANCHOR_SCHEMA_ID,
            mac_domain="ailee-wallet-anchor-mac/v1",
        )
        if anchor_data is None:
            return None, "corrupted_state_anchor", hints

        if not self.state_path.exists():
            return None, "missing_persisted_state", hints
        state_data = self._read_verified_json(
            self.state_path,
            expected_schema=PERSISTENCE_SCHEMA_ID,
            mac_domain="ailee-wallet-state-mac/v1",
            mac_fields_fn=lambda d: {"payload_sha256": d.get("payload_sha256")},
        )
        if state_data is None:
            return None, "corrupted_persisted_state", hints

        # Verify canonical payload SHA-256 independently of HMAC check
        state_body = {
            k: v
            for k, v in state_data.items()
            if k not in ("mac_hex", "payload_sha256")
        }
        computed_sha = _sha256_hex(_canonical_json_bytes(state_body))
        payload_sha = state_data.get("payload_sha256")
        if not _is_hex64(payload_sha) or not hmac.compare_digest(
            computed_sha, str(payload_sha).lower()
        ):
            return None, "corrupted_persisted_state", hints

        # Cross-file sequence and digest consistency (prevents state rollback)
        state_seq = state_data.get("state_seq")
        anchor_seq = anchor_data.get("committed_seq")
        wal_seq = wal_data.get("committed_seq")
        anchor_digest = anchor_data.get("committed_digest")
        wal_digest = wal_data.get("committed_digest")
        if (
            not (isinstance(state_seq, int) and type(state_seq) is int)
            or state_seq < 1
            or state_seq != anchor_seq
            or state_seq != wal_seq
            or payload_sha != anchor_digest
            or payload_sha != wal_digest
        ):
            return None, "inconsistent_persisted_state_or_rollback", hints

        # Validate anchor scalar fields
        if (
            not _is_non_bool_int(anchor_data.get("containment_epoch"))
            or anchor_data["containment_epoch"] < 0
            or not _is_non_bool_int(anchor_data.get("last_release_nonce"))
            or anchor_data["last_release_nonce"] < 0
            or type(anchor_data.get("prohibited_classical_locked")) is not bool
        ):
            return None, "corrupted_state_anchor", hints

        # Validate ledger structure & types
        ledger_raw = state_data.get("ledger")
        cont_raw = state_data.get("containment")
        mig_raw = state_data.get("migration")
        if (
            not isinstance(ledger_raw, dict)
            or not isinstance(cont_raw, dict)
            or not isinstance(mig_raw, dict)
        ):
            return None, "inconsistent_persisted_state_structure", hints

        if (
            not _is_str_list(ledger_raw.get("exposed_pubkeys"))
            or not _is_str_list(ledger_raw.get("used_addresses"))
            or not _is_str_list(ledger_raw.get("seen_request_ids"))
            or not _is_non_bool_int(ledger_raw.get("last_nonce"))
            or ledger_raw["last_nonce"] < 0
            or not _is_non_bool_int(ledger_raw.get("rolling_spent_sats"))
            or ledger_raw["rolling_spent_sats"] < 0
        ):
            return None, "inconsistent_ledger_state", hints

        # Validate containment fields & semantic invariants
        latched = cont_raw.get("latched")
        reason = cont_raw.get("reason")
        consecutive_rej = cont_raw.get("consecutive_rejections")
        cont_epoch = cont_raw.get("containment_epoch")
        last_rel_nonce = cont_raw.get("last_release_nonce")
        integrity_comp = cont_raw.get("integrity_compromised")
        failed_rec = cont_raw.get("failed_recovery_attempts")
        if (
            not isinstance(latched, bool)
            or not (isinstance(consecutive_rej, int) and type(consecutive_rej) is int)
            or consecutive_rej < 0
            or not (isinstance(cont_epoch, int) and type(cont_epoch) is int)
            or cont_epoch < 0
            or not (isinstance(last_rel_nonce, int) and type(last_rel_nonce) is int)
            or last_rel_nonce < 0
            or not isinstance(integrity_comp, bool)
            or not (isinstance(failed_rec, int) and type(failed_rec) is int)
            or failed_rec < 0
        ):
            return None, "inconsistent_containment_state", hints

        if latched and (type(reason) is not str or not reason.strip()):
            return None, "inconsistent_containment_reason", hints
        if not latched and reason is not None:
            return None, "inconsistent_containment_reason", hints
        if not latched and consecutive_rej >= 3:
            return None, "inconsistent_rejection_threshold", hints
        if latched and cont_epoch < 1:
            return None, "inconsistent_containment_epoch", hints
        if integrity_comp and not latched:
            return None, "inconsistent_integrity_latch", hints
        if (
            cont_epoch != anchor_data["containment_epoch"]
            or last_rel_nonce != anchor_data["last_release_nonce"]
        ):
            return None, "inconsistent_containment_anchor_state", hints

        # Validate migration fields & cross-component consistency
        mig_state_str = mig_raw.get("state")
        mig_locked = mig_raw.get("prohibited_classical_locked")
        if type(mig_state_str) is not str or type(mig_locked) is not bool:
            return None, "inconsistent_migration_state", hints
        try:
            mig_state = MigrationState(mig_state_str)
        except ValueError:
            return None, "inconsistent_migration_state", hints

        if latched and mig_state is not MigrationState.CONTAINMENT:
            return None, "inconsistent_containment_migration_state", hints
        if not latched and mig_state is MigrationState.CONTAINMENT:
            return None, "inconsistent_containment_migration_state", hints
        if mig_locked and mig_state is MigrationState.CLASSICAL_OPERATION:
            return None, "inconsistent_prohibited_classical_lock", hints
        if mig_locked != anchor_data["prohibited_classical_locked"]:
            return None, "inconsistent_migration_anchor_state", hints

        # Cross-validate optional Phase 5C governance_state against anchor
        anchor_has_gov = any(
            k in anchor_data
            for k in (
                "governance_digest",
                "policy_epoch",
                "last_recovery_nonce",
                "prev_payload_sha256",
            )
        )
        state_has_gov = "governance_state" in state_data
        clean_gov: Optional[Dict[str, Any]] = None
        if anchor_has_gov != state_has_gov:
            return None, "inconsistent_governance_anchor_state", hints
        if state_has_gov:
            clean_gov = normalize_governance_state(state_data["governance_state"])
            if clean_gov is None:
                return None, "inconsistent_governance_state", hints
            expected_gov_digest = _sha256_hex(_canonical_json_bytes(clean_gov))
            if (
                anchor_data.get("governance_digest") != expected_gov_digest
                or anchor_data.get("policy_epoch") != clean_gov["policy_epoch"]
                or anchor_data.get("last_recovery_nonce")
                != clean_gov["last_recovery_nonce"]
                or anchor_data.get("prev_payload_sha256")
                != clean_gov["prev_payload_sha256"]
            ):
                return None, "inconsistent_governance_anchor_state", hints

        ledger = WalletLedgerState(
            exposed_pubkeys=set(ledger_raw["exposed_pubkeys"]),
            used_addresses=set(ledger_raw["used_addresses"]),
            seen_request_ids=set(ledger_raw["seen_request_ids"]),
            last_nonce=ledger_raw["last_nonce"],
            rolling_spent_sats=ledger_raw["rolling_spent_sats"],
        )
        return (
            _ValidatedBundle(
                state_seq=state_seq,
                payload_sha256=str(payload_sha),
                ledger=ledger,
                containment_latched=latched,
                containment_reason=reason,
                consecutive_rejections=consecutive_rej,
                containment_epoch=cont_epoch,
                last_release_nonce=last_rel_nonce,
                integrity_compromised=integrity_comp,
                failed_recovery_attempts=failed_rec,
                migration_state=mig_state,
                prohibited_classical_locked=mig_locked,
                governance_state=clean_gov,
            ),
            None,
            hints,
        )


def _build_witness_checkpoint(
    *,
    wallet_id: str,
    state_seq: int,
    payload_sha256: str,
    containment: IndependentContainmentGuard,
    migration: QuantumMigrationStateMachine,
    governance_state: Optional[Dict[str, Any]],
    last_tx_nonce: int = 0,
    rolling_spent_sats: int = 0,
) -> ContinuityCheckpoint:
    pol_epoch = (
        int(governance_state["policy_epoch"])
        if isinstance(governance_state, dict)
        else 1
    )
    rec_nonce = (
        int(governance_state["last_recovery_nonce"])
        if isinstance(governance_state, dict)
        else 0
    )
    return ContinuityCheckpoint(
        wallet_id=wallet_id,
        state_seq=state_seq,
        payload_sha256=payload_sha256.lower(),
        containment_epoch=containment.containment_epoch,
        policy_epoch=pol_epoch,
        last_release_nonce=containment.last_release_nonce,
        last_recovery_nonce=rec_nonce,
        prohibited_classical_locked=migration.prohibited_classical_locked,
        last_tx_nonce=last_tx_nonce,
        rolling_spent_sats=rolling_spent_sats,
    )


def _check_witness_consistency(
    bundle: _ValidatedBundle,
    cp: ContinuityCheckpoint,
) -> Optional[str]:
    gov = bundle.governance_state
    b_pol = int(gov["policy_epoch"]) if isinstance(gov, dict) else 1
    b_rec = int(gov["last_recovery_nonce"]) if isinstance(gov, dict) else 0
    if (
        bundle.state_seq < cp.state_seq
        or bundle.containment_epoch < cp.containment_epoch
        or b_pol < cp.policy_epoch
        or bundle.last_release_nonce < cp.last_release_nonce
        or b_rec < cp.last_recovery_nonce
        or bundle.ledger.last_nonce < cp.last_tx_nonce
        or bundle.ledger.rolling_spent_sats < cp.rolling_spent_sats
        or (cp.prohibited_classical_locked and not bundle.prohibited_classical_locked)
    ):
        return "external_witness_state_rollback"
    if (
        bundle.state_seq > cp.state_seq
        or b_pol != cp.policy_epoch
        or b_rec != cp.last_recovery_nonce
        or bundle.containment_epoch != cp.containment_epoch
        or bundle.last_release_nonce != cp.last_release_nonce
        or bundle.ledger.last_nonce != cp.last_tx_nonce
        or bundle.ledger.rolling_spent_sats != cp.rolling_spent_sats
        or bundle.prohibited_classical_locked != cp.prohibited_classical_locked
    ):
        return "external_witness_sequence_divergence"
    if not hmac.compare_digest(
        bundle.payload_sha256.lower(), cp.payload_sha256.lower()
    ):
        return "external_witness_digest_mismatch"
    return None


class PersistentWalletSimulator:
    """Offline regtest/testnet wallet governance simulator with persisted containment.

    Coordinates WalletGovernancePipeline, BoundedCandidateCoordinator,
    QuantumMigrationStateMachine, and WalletStateStore with fail-closed staging
    across restarts, simulated write interruptions, missing/inconsistent state,
    and repeated recovery requests.
    """

    def __init__(
        self,
        *,
        store: WalletStateStore,
        policy: WalletPolicyConfig,
        ledger: WalletLedgerState,
        containment: IndependentContainmentGuard,
        migration: QuantumMigrationStateMachine,
        classical_verifier: ClassicalVerifier,
        geometric_observer: Optional[GeometricWalletObserver] = None,
        pq_verifier: Optional[PQVerifierProtocol] = None,
        state_seq: int,
        committed_digest: Optional[str],
        initialized: bool,
        witness: Optional[ContinuityWitnessProtocol] = None,
        witness_required: bool = False,
        governance_state: Optional[Dict[str, Any]] = None,
        initial_policy_epoch: int = 1,
        initial_last_recovery_nonce: int = 0,
        witness_verified: Optional[bool] = None,
    ) -> None:
        self.store = store
        self.policy = policy
        self.ledger = ledger
        self.containment = containment
        self.migration = migration
        self.classical_verifier = classical_verifier
        self.geometric_observer = geometric_observer or GeometricWalletObserver()
        self.pq_verifier = pq_verifier
        self._state_seq = state_seq
        self._committed_digest = committed_digest
        self._initialized = initialized
        self._witness = witness
        self._witness_required = witness_required
        self._governance_state: Optional[Dict[str, Any]] = (
            json.loads(json.dumps(governance_state))
            if governance_state is not None
            else None
        )
        self._phase5c_required = governance_state is not None
        self._fallback_policy_epoch = max(1, initial_policy_epoch)
        self._fallback_last_recovery_nonce = max(0, initial_last_recovery_nonce)
        self._witness_verified = witness_verified
        self._op_lock = threading.RLock()

    @contextmanager
    def _lock_context(self) -> Iterator[None]:
        with _acquire_dir_lock(self.store.state_dir):
            with self._op_lock:
                yield

    @classmethod
    def initialize(
        cls,
        state_dir: Path,
        *,
        classical_verifier: ClassicalVerifier,
        wallet_id: str = "offline-regtest-wallet-1",
        policy: Optional[WalletPolicyConfig] = None,
        geometric_observer: Optional[GeometricWalletObserver] = None,
        pq_verifier: Optional[PQVerifierProtocol] = None,
        authority_secret: bytes = b"ailee-independent-containment-secret",
        integrity_key: Optional[bytes] = None,
        enforce_migration_geometry: bool = True,
        exist_ok: bool = False,
        witness: Optional[ContinuityWitnessProtocol] = None,
        require_witness: bool = False,
        initial_governance_state: Optional[Dict[str, Any]] = None,
    ) -> PersistentWalletSimulator:
        """Create and durably commit a fresh offline wallet state directory."""
        if require_witness and witness is None:
            raise ValueError("require_witness=True requires a witness instance")
        eff_integrity_key = (
            integrity_key
            if integrity_key is not None
            else hashlib.sha256(
                b"ailee-state-store-key/v1:" + authority_secret
            ).digest()
        )
        store = WalletStateStore(state_dir, wallet_id, eff_integrity_key)
        # The lock lives beside the state directory, including on first creation.
        Path(state_dir).parent.mkdir(parents=True, exist_ok=True)
        with _acquire_dir_lock(state_dir):
            if witness is not None:
                existing_cp, cp_err = witness.read_checkpoint(wallet_id)
                if cp_err is not None or existing_cp is not None:
                    if not exist_ok:
                        raise WalletStateIntegrityError(
                            "external continuity witness already contains checkpoint/fault; use open()"
                        )
                    return cls.open(
                        state_dir,
                        classical_verifier=classical_verifier,
                        wallet_id=wallet_id,
                        policy=policy,
                        geometric_observer=geometric_observer,
                        pq_verifier=pq_verifier,
                        authority_secret=authority_secret,
                        integrity_key=eff_integrity_key,
                        enforce_migration_geometry=enforce_migration_geometry,
                        witness=witness,
                        require_witness=require_witness,
                    )
            if store.has_any_artifacts():
                if not exist_ok:
                    raise WalletStateIntegrityError(
                        "wallet state directory already contains artifacts; use open()"
                    )
                return cls.open(
                    state_dir,
                    classical_verifier=classical_verifier,
                    wallet_id=wallet_id,
                    policy=policy,
                    geometric_observer=geometric_observer,
                    pq_verifier=pq_verifier,
                    authority_secret=authority_secret,
                    integrity_key=eff_integrity_key,
                    enforce_migration_geometry=enforce_migration_geometry,
                    witness=witness,
                    require_witness=require_witness,
                )

            eff_policy = policy or WalletPolicyConfig()
            clean_gov: Optional[Dict[str, Any]] = None
            if initial_governance_state is not None:
                seeded = {
                    **initial_governance_state,
                    "prev_payload_sha256": GENESIS_PREV_DIGEST,
                    "policy_snapshot": policy_to_snapshot(eff_policy),
                }
                clean_gov = normalize_governance_state(seeded)
                if clean_gov is None:
                    raise ValueError("invalid initial_governance_state")

            ledger = WalletLedgerState()
            containment = IndependentContainmentGuard(authority_secret=authority_secret)
            migration = QuantumMigrationStateMachine(
                containment,
                enforce_geometric_constraint=enforce_migration_geometry,
            )
            digest = store.commit_atomic(
                state_seq=1,
                ledger=ledger,
                containment=containment,
                migration=migration,
                governance_state=clean_gov,
            )
            witness_ok: Optional[bool] = None
            if witness is not None:
                cp = _build_witness_checkpoint(
                    wallet_id=wallet_id,
                    state_seq=1,
                    payload_sha256=digest,
                    containment=containment,
                    migration=migration,
                    governance_state=clean_gov,
                    last_tx_nonce=ledger.last_nonce,
                    rolling_spent_sats=ledger.rolling_spent_sats,
                )
                witness.commit_checkpoint(cp)
                witness_ok = True
            return cls(
                store=store,
                policy=eff_policy,
                ledger=ledger,
                containment=containment,
                migration=migration,
                classical_verifier=classical_verifier,
                geometric_observer=geometric_observer,
                pq_verifier=pq_verifier,
                state_seq=1,
                committed_digest=digest,
                initialized=True,
                witness=witness,
                witness_required=require_witness,
                governance_state=clean_gov,
                witness_verified=witness_ok,
            )

    @classmethod
    def open(
        cls,
        state_dir: Path,
        *,
        classical_verifier: ClassicalVerifier,
        wallet_id: str = "offline-regtest-wallet-1",
        policy: Optional[WalletPolicyConfig] = None,
        geometric_observer: Optional[GeometricWalletObserver] = None,
        pq_verifier: Optional[PQVerifierProtocol] = None,
        authority_secret: bytes = b"ailee-independent-containment-secret",
        integrity_key: Optional[bytes] = None,
        enforce_migration_geometry: bool = True,
        witness: Optional[ContinuityWitnessProtocol] = None,
        require_witness: bool = False,
    ) -> PersistentWalletSimulator:
        """Re-open an existing offline wallet across a process restart.

        Never creates an unlatched clean wallet if state is missing, corrupted,
        interrupted mid-write, rolled back against external witness, or inconsistent;
        instead enters fail-closed CONTAINED.
        """
        if require_witness and witness is None:
            raise ValueError("require_witness=True requires a witness instance")
        eff_integrity_key = (
            integrity_key
            if integrity_key is not None
            else hashlib.sha256(
                b"ailee-state-store-key/v1:" + authority_secret
            ).digest()
        )
        store = WalletStateStore(state_dir, wallet_id, eff_integrity_key)
        with _acquire_dir_lock(state_dir):
            eff_policy = policy or WalletPolicyConfig()
            bundle, failure_reason, hints = store.load_and_validate()

            witness_cp: Optional[ContinuityCheckpoint] = None
            witness_err: Optional[str] = None
            witness_ok: Optional[bool] = None
            if witness is not None:
                witness_cp, witness_err = witness.read_checkpoint(wallet_id)
                if witness_err is not None:
                    witness_ok = False
                    if failure_reason is None:
                        failure_reason = witness_err
                elif witness_cp is None and require_witness:
                    witness_ok = False
                    if failure_reason is None:
                        failure_reason = "missing_external_witness"
                elif bundle is not None and witness_cp is not None:
                    mismatch = _check_witness_consistency(bundle, witness_cp)
                    if mismatch is not None:
                        witness_ok = False
                        failure_reason = mismatch
                    else:
                        witness_ok = True

            containment = IndependentContainmentGuard(authority_secret=authority_secret)
            migration = QuantumMigrationStateMachine(
                containment,
                enforce_geometric_constraint=enforce_migration_geometry,
            )

            if bundle is not None and (witness is None or witness_ok is not False):
                restored_policy = eff_policy
                if bundle.governance_state is not None:
                    restored_policy = policy_from_snapshot(
                        bundle.governance_state["policy_snapshot"]
                    )
                containment.restore_persisted_state(
                    latched=bundle.containment_latched,
                    reason=bundle.containment_reason,
                    consecutive_rejections=bundle.consecutive_rejections,
                    containment_epoch=bundle.containment_epoch,
                    last_release_nonce=bundle.last_release_nonce,
                    integrity_compromised=bundle.integrity_compromised,
                    failed_recovery_attempts=bundle.failed_recovery_attempts,
                )
                migration.restore_persisted_state(
                    state=bundle.migration_state,
                    prohibited_classical_locked=bundle.prohibited_classical_locked,
                )
                return cls(
                    store=store,
                    policy=restored_policy,
                    ledger=bundle.ledger,
                    containment=containment,
                    migration=migration,
                    classical_verifier=classical_verifier,
                    geometric_observer=geometric_observer,
                    pq_verifier=pq_verifier,
                    state_seq=bundle.state_seq,
                    committed_digest=bundle.payload_sha256,
                    initialized=True,
                    witness=witness,
                    witness_required=require_witness,
                    governance_state=bundle.governance_state,
                    initial_policy_epoch=(
                        bundle.governance_state["policy_epoch"]
                        if bundle.governance_state is not None
                        else 1
                    ),
                    initial_last_recovery_nonce=(
                        bundle.governance_state["last_recovery_nonce"]
                        if bundle.governance_state is not None
                        else 0
                    ),
                    witness_verified=witness_ok,
                )

            # Fail closed on missing, interrupted, corrupted, rolled-back, or inconsistent state.
            max_c_epoch = max(
                hints.containment_epoch,
                bundle.containment_epoch if bundle is not None else 0,
                witness_cp.containment_epoch if witness_cp is not None else 0,
                0,
            )
            max_rel = max(
                hints.last_release_nonce,
                bundle.last_release_nonce if bundle is not None else 0,
                witness_cp.last_release_nonce if witness_cp is not None else 0,
                0,
            )
            max_seq = max(
                hints.state_seq,
                bundle.state_seq if bundle is not None else 0,
                witness_cp.state_seq if witness_cp is not None else 0,
                0,
            )
            b_pol = (
                bundle.governance_state["policy_epoch"]
                if bundle is not None and bundle.governance_state is not None
                else 1
            )
            b_rec = (
                bundle.governance_state["last_recovery_nonce"]
                if bundle is not None and bundle.governance_state is not None
                else 0
            )
            max_pol = max(
                hints.policy_epoch,
                b_pol,
                witness_cp.policy_epoch if witness_cp is not None else 1,
                1,
            )
            max_rec = max(
                hints.last_recovery_nonce,
                b_rec,
                witness_cp.last_recovery_nonce if witness_cp is not None else 0,
                0,
            )
            max_tx_nonce = max(
                bundle.ledger.last_nonce if bundle is not None else 0,
                witness_cp.last_tx_nonce if witness_cp is not None else 0,
                0,
            )
            max_rolling_spent = max(
                bundle.ledger.rolling_spent_sats if bundle is not None else 0,
                witness_cp.rolling_spent_sats if witness_cp is not None else 0,
                0,
            )
            reason_label = failure_reason or "unknown_state_integrity_failure"
            containment.restore_persisted_state(
                latched=True,
                reason=reason_label,
                consecutive_rejections=0,
                containment_epoch=max_c_epoch + 1,
                last_release_nonce=max_rel,
                integrity_compromised=True,
                failed_recovery_attempts=0,
            )
            # Conservatively lock classical rollback when persisted migration lock is lost or set.
            migration.restore_persisted_state(
                state=MigrationState.CONTAINMENT,
                prohibited_classical_locked=True,
            )
            return cls(
                store=store,
                policy=eff_policy,
                ledger=WalletLedgerState(
                    last_nonce=max_tx_nonce,
                    rolling_spent_sats=max_rolling_spent,
                ),
                containment=containment,
                migration=migration,
                classical_verifier=classical_verifier,
                geometric_observer=geometric_observer,
                pq_verifier=pq_verifier,
                state_seq=max_seq,
                committed_digest=None,
                initialized=False,
                witness=witness,
                witness_required=require_witness,
                governance_state=None,
                initial_policy_epoch=max_pol,
                initial_last_recovery_nonce=max_rec,
                witness_verified=(False if witness is not None else None),
            )

    def status(self) -> PersistedWalletStatus:
        with self._lock_context():
            gov = self._governance_state
            pol_epoch = (
                int(gov["policy_epoch"])
                if isinstance(gov, dict)
                else self._fallback_policy_epoch
            )
            rec_nonce = (
                int(gov["last_recovery_nonce"])
                if isinstance(gov, dict)
                else self._fallback_last_recovery_nonce
            )
            prev_digest = (
                str(gov["prev_payload_sha256"]) if isinstance(gov, dict) else None
            )
            return PersistedWalletStatus(
                wallet_id=self.store.wallet_id,
                initialized=self._initialized,
                containment_active=self.containment.active,
                containment_reason=self.containment.trigger_reason,
                containment_epoch=self.containment.containment_epoch,
                consecutive_rejections=self.containment.consecutive_rejections,
                last_release_nonce=self.containment.last_release_nonce,
                failed_recovery_attempts=self.containment.failed_recovery_attempts,
                integrity_compromised=self.containment.integrity_compromised,
                state_seq=self._state_seq,
                last_nonce=self.ledger.last_nonce,
                rolling_spent_sats=self.ledger.rolling_spent_sats,
                migration_state=self.migration.state,
                prohibited_classical_locked=self.migration.prohibited_classical_locked,
                state_digest=self._committed_digest,
                policy_epoch=pol_epoch,
                last_recovery_nonce=rec_nonce,
                prev_state_digest=prev_digest,
                witness_verified=self._witness_verified,
            )

    def governance_state_copy(self) -> Optional[Dict[str, Any]]:
        """Return a deep copy of persisted Phase 5C governance state if present."""
        with self._lock_context():
            if self._governance_state is None:
                return None
            return json.loads(json.dumps(self._governance_state))

    def _latch_integrity_fault(self, reason: str) -> None:
        self.containment.trigger(reason, integrity_compromised=True)
        self.migration.state = MigrationState.CONTAINMENT
        self._initialized = False
        self._committed_digest = None
        if self._witness is not None:
            self._witness_verified = False

    def _verify_store_continuity(self, *, allow_contained: bool = False) -> bool:
        """Detect out-of-band deletion, corruption, witness mismatch, or rollback mid-session."""
        if self.containment.active and not allow_contained:
            return False
        if self._phase5c_required and self._governance_state is None:
            self._latch_integrity_fault("missing_phase5c_governance_state")
            return False
        if self._phase5c_required and (
            not self._witness_required or self._witness is None
        ):
            self._latch_integrity_fault("independent_witness_required")
            return False
        if not self._initialized or self._committed_digest is None:
            if not self.containment.active:
                self._latch_integrity_fault("uninitialized_or_missing_state_continuity")
            return False
        bundle, failure_reason, _ = self.store.load_and_validate()
        if bundle is None:
            self._latch_integrity_fault(
                f"runtime_state_fault:{failure_reason or 'invalid_state'}"
            )
            return False
        if (
            bundle.state_seq != self._state_seq
            or bundle.payload_sha256 != self._committed_digest
        ):
            self._latch_integrity_fault("runtime_state_rollback_or_divergence")
            return False
        if self._witness is not None:
            try:
                cp, cp_err = self._witness.read_checkpoint(self.store.wallet_id)
            except Exception:
                self._latch_integrity_fault("runtime_witness_unavailable")
                return False
            if cp_err is not None:
                self._latch_integrity_fault(f"runtime_witness_fault:{cp_err}")
                return False
            if cp is None:
                if self._witness_required:
                    self._latch_integrity_fault(
                        "runtime_witness_fault:missing_external_witness"
                    )
                    return False
            else:
                mismatch = _check_witness_consistency(bundle, cp)
                if mismatch is not None:
                    self._latch_integrity_fault(f"runtime_witness_fault:{mismatch}")
                    return False
                self._witness_verified = True
        return True

    def _persist_staged(
        self,
        *,
        staged_ledger: WalletLedgerState,
        staged_containment: IndependentContainmentGuard,
        staged_migration: QuantumMigrationStateMachine,
        cleanup_stale_temps: bool = False,
        staged_governance: Optional[Dict[str, Any]] = None,
        staged_policy: Optional[WalletPolicyConfig] = None,
    ) -> bool:
        if staged_containment.active:
            staged_migration.state = MigrationState.CONTAINMENT
        eff_gov: Optional[Dict[str, Any]] = None
        src_gov = (
            staged_governance
            if staged_governance is not None
            else self._governance_state
        )
        if src_gov is not None:
            eff_policy = staged_policy if staged_policy is not None else self.policy
            prev_digest = self._committed_digest or GENESIS_PREV_DIGEST
            eff_gov = normalize_governance_state(
                {
                    **src_gov,
                    "prev_payload_sha256": prev_digest,
                    "policy_snapshot": policy_to_snapshot(eff_policy),
                }
            )
            if eff_gov is None:
                self._latch_integrity_fault("invalid_staged_governance_state")
                return False

        next_seq = self._state_seq + 1
        try:
            new_digest = self.store.commit_atomic(
                state_seq=next_seq,
                ledger=staged_ledger,
                containment=staged_containment,
                migration=staged_migration,
                cleanup_stale_temps=cleanup_stale_temps,
                governance_state=eff_gov,
            )
            if self._witness is not None:
                cp = _build_witness_checkpoint(
                    wallet_id=self.store.wallet_id,
                    state_seq=next_seq,
                    payload_sha256=new_digest,
                    containment=staged_containment,
                    migration=staged_migration,
                    governance_state=eff_gov,
                    last_tx_nonce=staged_ledger.last_nonce,
                    rolling_spent_sats=staged_ledger.rolling_spent_sats,
                )
                self._witness.commit_checkpoint(cp)
                self._witness_verified = True
        except Exception:
            self._latch_integrity_fault("interrupted_state_write")
            return False

        self.ledger.restore_from(staged_ledger)
        self.containment.restore_from(staged_containment)
        self.migration.restore_from(staged_migration)
        if staged_policy is not None:
            self.policy = staged_policy
        if eff_gov is not None:
            self._governance_state = eff_gov
            self._fallback_policy_epoch = int(eff_gov["policy_epoch"])
            self._fallback_last_recovery_nonce = int(eff_gov["last_recovery_nonce"])
        self._state_seq = next_seq
        self._committed_digest = new_digest
        self._initialized = True
        return True

    def _contained_decision(self) -> WalletGovernanceDecision:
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

    def evaluate_tx(
        self,
        tx: WalletCandidateTx,
        intent: IntentRecord,
    ) -> WalletGovernanceDecision:
        """Evaluate a legacy simulator transaction; Phase 5C requires its governor."""
        with self._lock_context():
            if self._phase5c_required:
                raise WalletStateIntegrityError("Phase 5C requires governed evaluation")
            return self._evaluate_governed_tx(tx, intent)

    def _evaluate_governed_tx(
        self,
        tx: WalletCandidateTx,
        intent: IntentRecord,
        *,
        staged_governance: Optional[Dict[str, Any]] = None,
        signing_message_override: Optional[bytes] = None,
        revoked_pubkeys: FrozenSet[str] = frozenset(),
    ) -> WalletGovernanceDecision:
        """Evaluate a candidate transaction with durable pre-commit persistence."""
        with self._lock_context():
            if not self._verify_store_continuity():
                return self._contained_decision()

            staged_ledger = self.ledger.clone()
            staged_containment = self.containment.clone()
            staged_migration = self.migration.clone(staged_containment)
            staged_pipe = WalletGovernancePipeline(
                self.policy,
                staged_ledger,
                staged_containment,
                self.classical_verifier,
                self.geometric_observer,
                self.pq_verifier,
            )
            decision = staged_pipe.evaluate(
                tx,
                intent,
                signing_message_override=signing_message_override,
                revoked_pubkeys=revoked_pubkeys,
            )

            # Commit governance_state updates (e.g. consumed_intent_ids) only when authorized
            next_gov = (
                staged_governance
                if decision.execution_authorized and staged_governance is not None
                else self._governance_state
            )
            if not self._persist_staged(
                staged_ledger=staged_ledger,
                staged_containment=staged_containment,
                staged_migration=staged_migration,
                staged_governance=next_gov,
            ):
                return self._contained_decision()
            return decision

    def process_with_bounded_regen(
        self,
        generator_fn: Callable[[int], WalletCandidateTx],
        intent: IntentRecord,
    ) -> Tuple[WalletGovernanceDecision, int]:
        """Run bounded non-secret regeneration while persisting every step."""
        with self._lock_context():
            max_attempts = max(1, self.policy.max_regeneration_attempts)
            last_decision: Optional[WalletGovernanceDecision] = None
            for attempt in range(max_attempts):
                candidate = generator_fn(attempt)
                decision = self.evaluate_tx(candidate, intent)
                last_decision = decision
                if decision.execution_authorized:
                    return decision, attempt + 1
                if decision.outcome is not WalletExecutionOutcome.REJECTED_GEOMETRIC:
                    return decision, attempt + 1
            assert last_decision is not None
            return last_decision, max_attempts

    def transition_migration(
        self, ev: MigrationTransitionEvidence
    ) -> MigrationTransitionDecision:
        """Execute a migration state transition with durable persistence."""
        with self._lock_context():
            from_state = self.migration.state
            if not self._verify_store_continuity(allow_contained=True):
                if not self.containment.active:
                    return MigrationTransitionDecision(
                        executed=False,
                        from_state=from_state,
                        to_state=MigrationState.CONTAINMENT,
                        reason="CONTAINMENT_BLOCKS_TRANSITION",
                        geometric_admissible=None,
                        containment_active=True,
                    )

            if self.containment.active and not (
                not self._phase5c_required
                and ev.target_state is MigrationState.EXPOSURE_ASSESSMENT
                and ev.containment_release_token is not None
            ):
                if self.migration.state is not MigrationState.CONTAINMENT:
                    self.migration.state = MigrationState.CONTAINMENT
                return MigrationTransitionDecision(
                    executed=False,
                    from_state=from_state,
                    to_state=MigrationState.CONTAINMENT,
                    reason="CONTAINMENT_BLOCKS_TRANSITION",
                    geometric_admissible=None,
                    containment_active=True,
                )

            staged_ledger = self.ledger.clone()
            staged_containment = self.containment.clone()
            staged_migration = self.migration.clone(staged_containment)
            decision = staged_migration.transition(ev)

            if not decision.executed and (
                not self._initialized or self.containment.integrity_compromised
            ):
                self.containment.restore_from(staged_containment)
                return decision

            cleanup_temps = (
                decision.executed and from_state is MigrationState.CONTAINMENT
            )
            if not self._persist_staged(
                staged_ledger=staged_ledger,
                staged_containment=staged_containment,
                staged_migration=staged_migration,
                cleanup_stale_temps=cleanup_temps,
            ):
                return MigrationTransitionDecision(
                    executed=False,
                    from_state=from_state,
                    to_state=MigrationState.CONTAINMENT,
                    reason="INTERRUPTED_STATE_WRITE",
                    geometric_admissible=None,
                    containment_active=True,
                )
            return decision

    def issue_release_token(
        self,
        authority_id: str,
        nonce: int,
        *,
        integrity_remediation: bool = False,
    ) -> ContainmentReleaseToken:
        """Issue an independent-authority release token bound to the current epoch."""
        with self._lock_context():
            if self._phase5c_required:
                raise WalletStateIntegrityError(
                    "Phase 5C requires independent recovery quorum"
                )
            return self.containment.issue_release_token(
                authority_id,
                nonce,
                containment_epoch=self.containment.containment_epoch,
                explicit_authorization=True,
                integrity_remediation=integrity_remediation,
            )

    def _persist_failed_recovery_audit(
        self, staged_containment: IndependentContainmentGuard
    ) -> None:
        if not self._initialized or self.containment.integrity_compromised:
            # Never overwrite missing/corrupted/pending disk evidence before remediation.
            self.containment.restore_from(staged_containment)
            return
        if not self._verify_store_continuity(allow_contained=True):
            return
        self._persist_staged(
            staged_ledger=self.ledger.clone(),
            staged_containment=staged_containment,
            staged_migration=self.migration.clone(staged_containment),
        )

    def _recovery_decision(self, *, recovered: bool, reason: str) -> RecoveryDecision:
        return RecoveryDecision(
            recovered=recovered,
            containment_active=self.containment.active,
            reason=reason,
            containment_epoch=self.containment.containment_epoch,
            last_release_nonce=self.containment.last_release_nonce,
            integrity_compromised=self.containment.integrity_compromised,
        )

    def _reject_recovery(
        self,
        staged_containment: IndependentContainmentGuard,
        reason: str,
        *,
        bump_attempts: bool = True,
    ) -> RecoveryDecision:
        if bump_attempts:
            staged_containment.restore_persisted_state(
                latched=staged_containment.active,
                reason=staged_containment.trigger_reason,
                consecutive_rejections=staged_containment.consecutive_rejections,
                containment_epoch=staged_containment.containment_epoch,
                last_release_nonce=staged_containment.last_release_nonce,
                integrity_compromised=staged_containment.integrity_compromised,
                failed_recovery_attempts=(
                    staged_containment.failed_recovery_attempts + 1
                ),
            )
        self._persist_failed_recovery_audit(staged_containment)
        return self._recovery_decision(recovered=False, reason=reason)

    def recover_containment(self, request: RecoveryRequest) -> RecoveryDecision:
        """Clear containment ONLY upon explicit, authenticated, non-replayed authority."""
        with self._lock_context():
            if self._phase5c_required:
                return self._recovery_decision(
                    recovered=False, reason="INDEPENDENT_RECOVERY_QUORUM_REQUIRED"
                )
            if type(request) is not RecoveryRequest:
                return self._recovery_decision(
                    recovered=False, reason="INVALID_RECOVERY_REQUEST"
                )

            if self._initialized and self._committed_digest is not None:
                self._verify_store_continuity(allow_contained=True)

            staged_containment = self.containment.clone()

            if not self.containment.active:
                # Repeated recovery attempt when not contained cannot succeed; validate token too.
                if request.token is not None:
                    staged_containment.clear_with_authority(
                        request.token,
                        acknowledge_integrity_fault=request.acknowledge_integrity_fault,
                    )
                    if staged_containment.active:
                        # Forged token against unlatched guard latched containment -> persist!
                        self._persist_staged(
                            staged_ledger=self.ledger.clone(),
                            staged_containment=staged_containment,
                            staged_migration=self.migration.clone(staged_containment),
                        )
                        return self._recovery_decision(
                            recovered=False, reason="FORGED_RECOVERY_TOKEN_CONTAINED"
                        )
                return self._recovery_decision(
                    recovered=False, reason="CONTAINMENT_NOT_ACTIVE"
                )

            if not request.explicit_authorization:
                return self._reject_recovery(
                    staged_containment, "EXPLICIT_AUTHORIZATION_REQUIRED"
                )
            if not request.environment_attested_clean:
                return self._reject_recovery(
                    staged_containment, "ENVIRONMENT_NOT_ATTESTED_CLEAN"
                )
            if request.token is None:
                return self._reject_recovery(
                    staged_containment, "MISSING_RELEASE_TOKEN"
                )
            if (
                self.containment.integrity_compromised
                and not request.acknowledge_integrity_fault
            ):
                return self._reject_recovery(
                    staged_containment, "INTEGRITY_FAULT_REQUIRES_EXPLICIT_REMEDIATION"
                )

            cleared = staged_containment.clear_with_authority(
                request.token,
                acknowledge_integrity_fault=request.acknowledge_integrity_fault,
            )
            if not cleared:
                return self._reject_recovery(
                    staged_containment,
                    "INVALID_OR_REPLAYED_RELEASE_TOKEN",
                    bump_attempts=False,
                )

            staged_ledger = self.ledger.clone()
            staged_migration = self.migration.clone(staged_containment)
            if staged_migration.state is MigrationState.CONTAINMENT:
                staged_migration.state = MigrationState.EXPOSURE_ASSESSMENT

            if not self._persist_staged(
                staged_ledger=staged_ledger,
                staged_containment=staged_containment,
                staged_migration=staged_migration,
                cleanup_stale_temps=True,
            ):
                return self._recovery_decision(
                    recovered=False, reason="RECOVERY_PERSISTENCE_FAILED"
                )

            return self._recovery_decision(
                recovered=True, reason="CONTAINMENT_CLEARED_BY_EXPLICIT_AUTHORIZATION"
            )

    def record_quorum_failed_recovery_audit(
        self, *, bump_attempts: bool = True
    ) -> RecoveryDecision:
        """Audit a failed Phase 5C quorum recovery attempt without releasing containment."""
        with self._lock_context():
            staged_containment = self.containment.clone()
            if bump_attempts:
                staged_containment.restore_persisted_state(
                    latched=staged_containment.active,
                    reason=staged_containment.trigger_reason,
                    consecutive_rejections=staged_containment.consecutive_rejections,
                    containment_epoch=staged_containment.containment_epoch,
                    last_release_nonce=staged_containment.last_release_nonce,
                    integrity_compromised=staged_containment.integrity_compromised,
                    failed_recovery_attempts=(
                        staged_containment.failed_recovery_attempts + 1
                    ),
                )
            self._persist_failed_recovery_audit(staged_containment)
            return self._recovery_decision(
                recovered=False, reason="RECOVERY_QUORUM_AUDIT_RECORDED"
            )

    def _remediate_governed_integrity(
        self,
        *,
        authority_id: str,
        min_state_seq_floor: int,
        min_containment_epoch_floor: int,
        min_policy_epoch_floor: int,
        min_recovery_nonce_floor: int,
        staged_governance: Dict[str, Any],
        staged_policy: Optional[WalletPolicyConfig] = None,
        preserve_prohibited_classical_lock: bool = True,
        replacement_witness: Optional[ContinuityWitnessProtocol] = None,
        min_last_tx_nonce_floor: int = 0,
        min_rolling_spent_sats_floor: int = 0,
    ) -> RecoveryDecision:
        """Heal T=1 store/witness integrity fault while keeping K=1 containment latched.

        Executes Phase 1 of two-phase remediation under an off-host recovery quorum:
        monotonically advances sequence/epochs above every surviving store, hint, and
        witness record, preserves all revocations and prohibited-classical locks, re-seals
        store and witness atomically, and leaves containment ACTIVE until an explicit
        Phase 2 recover_with_quorum clears K=1 -> 0.
        """
        with self._lock_context():
            bundle, _, hints = self.store.load_and_validate()
            witness_cp: Optional[ContinuityCheckpoint] = None
            target_witness = replacement_witness or self._witness
            if target_witness is not None:
                try:
                    witness_cp, _ = target_witness.read_checkpoint(self.store.wallet_id)
                except Exception:
                    witness_cp = None

            max_seq = max(
                self._state_seq,
                hints.state_seq,
                bundle.state_seq if bundle is not None else 0,
                witness_cp.state_seq if witness_cp is not None else 0,
                min_state_seq_floor,
                0,
            )
            max_c_epoch = max(
                self.containment.containment_epoch,
                hints.containment_epoch,
                bundle.containment_epoch if bundle is not None else 0,
                witness_cp.containment_epoch if witness_cp is not None else 0,
                min_containment_epoch_floor,
                0,
            )
            max_p_epoch = max(
                int(staged_governance["policy_epoch"]),
                hints.policy_epoch,
                witness_cp.policy_epoch if witness_cp is not None else 1,
                min_policy_epoch_floor,
                1,
            )
            max_rel = max(
                self.containment.last_release_nonce,
                hints.last_release_nonce,
                bundle.last_release_nonce if bundle is not None else 0,
                witness_cp.last_release_nonce if witness_cp is not None else 0,
                0,
            )
            max_rec = max(
                int(staged_governance["last_recovery_nonce"]),
                hints.last_recovery_nonce,
                witness_cp.last_recovery_nonce if witness_cp is not None else 0,
                min_recovery_nonce_floor,
                0,
            )
            locked = bool(
                preserve_prohibited_classical_lock
                or self.migration.prohibited_classical_locked
                or (bundle is not None and bundle.prohibited_classical_locked)
                or (witness_cp is not None and witness_cp.prohibited_classical_locked)
            )

            max_tx_nonce = max(
                self.ledger.last_nonce,
                bundle.ledger.last_nonce if bundle is not None else 0,
                witness_cp.last_tx_nonce if witness_cp is not None else 0,
                min_last_tx_nonce_floor,
                0,
            )
            max_rolling_spent = max(
                self.ledger.rolling_spent_sats,
                bundle.ledger.rolling_spent_sats if bundle is not None else 0,
                witness_cp.rolling_spent_sats if witness_cp is not None else 0,
                min_rolling_spent_sats_floor,
                0,
            )

            staged_ledger = (
                bundle.ledger.clone() if bundle is not None else self.ledger.clone()
            )
            if max_tx_nonce > staged_ledger.last_nonce:
                staged_ledger.last_nonce = max_tx_nonce
            if max_rolling_spent > staged_ledger.rolling_spent_sats:
                staged_ledger.rolling_spent_sats = max_rolling_spent
            staged_containment = self.containment.clone()
            staged_containment.restore_persisted_state(
                latched=True,
                reason=f"integrity_remediated:{authority_id}",
                consecutive_rejections=staged_containment.consecutive_rejections,
                containment_epoch=max_c_epoch + 1,
                last_release_nonce=max_rel,
                integrity_compromised=False,
                failed_recovery_attempts=0,
            )
            staged_migration = self.migration.clone(staged_containment)
            staged_migration.restore_persisted_state(
                state=MigrationState.CONTAINMENT,
                prohibited_classical_locked=locked,
            )

            eff_policy = staged_policy if staged_policy is not None else self.policy
            prev_digest = (
                self._committed_digest
                or (bundle.payload_sha256 if bundle is not None else None)
                or GENESIS_PREV_DIGEST
            )
            clean_gov = normalize_governance_state(
                {
                    **staged_governance,
                    "policy_epoch": max_p_epoch,
                    "last_recovery_nonce": max_rec,
                    "prev_payload_sha256": prev_digest,
                    "policy_snapshot": policy_to_snapshot(eff_policy),
                }
            )
            if clean_gov is None:
                return self._recovery_decision(
                    recovered=False, reason="INVALID_REMEDIATION_GOVERNANCE_STATE"
                )

            next_seq = max_seq + 1
            try:
                new_digest = self.store.commit_atomic(
                    state_seq=next_seq,
                    ledger=staged_ledger,
                    containment=staged_containment,
                    migration=staged_migration,
                    cleanup_stale_temps=True,
                    governance_state=clean_gov,
                )
                if target_witness is not None:
                    cp = _build_witness_checkpoint(
                        wallet_id=self.store.wallet_id,
                        state_seq=next_seq,
                        payload_sha256=new_digest,
                        containment=staged_containment,
                        migration=staged_migration,
                        governance_state=clean_gov,
                        last_tx_nonce=staged_ledger.last_nonce,
                        rolling_spent_sats=staged_ledger.rolling_spent_sats,
                    )
                    if hasattr(target_witness, "remediate_checkpoint"):
                        target_witness.remediate_checkpoint(cp)  # type: ignore[attr-defined]
                    else:
                        target_witness.commit_checkpoint(cp)
            except Exception:
                self._latch_integrity_fault("integrity_remediation_persistence_failed")
                return self._recovery_decision(
                    recovered=False, reason="INTEGRITY_REMEDIATION_PERSISTENCE_FAILED"
                )

            self._witness = target_witness
            self.ledger.restore_from(staged_ledger)
            self.containment.restore_from(staged_containment)
            self.migration.restore_from(staged_migration)
            if staged_policy is not None:
                self.policy = staged_policy
            self._governance_state = clean_gov
            self._fallback_policy_epoch = int(clean_gov["policy_epoch"])
            self._fallback_last_recovery_nonce = int(clean_gov["last_recovery_nonce"])
            self._state_seq = next_seq
            self._committed_digest = new_digest
            self._initialized = True
            self._witness_verified = True if target_witness is not None else None
            return RecoveryDecision(
                recovered=False,
                containment_active=True,
                reason="INTEGRITY_REMEDIATED_CONTAINMENT_PRESERVED",
                containment_epoch=self.containment.containment_epoch,
                last_release_nonce=self.containment.last_release_nonce,
                integrity_compromised=False,
            )

    def _commit_governed_recovery(
        self,
        *,
        authority_id: str,
        acknowledge_integrity_fault: bool,
        staged_governance: Dict[str, Any],
    ) -> RecoveryDecision:
        """Clear containment after external QuorumRecoveryVerifier approval & persist atomically."""
        with self._lock_context():
            if self._phase5c_required and (
                self.containment.integrity_compromised
                or not self._verify_store_continuity(allow_contained=True)
            ):
                return self._recovery_decision(
                    recovered=False, reason="TRUSTED_STATE_REMEDIATION_REQUIRED"
                )
            if not self.containment.active:
                return self._recovery_decision(
                    recovered=False, reason="CONTAINMENT_NOT_ACTIVE"
                )
            was_integrity_compromised = self.containment.integrity_compromised
            if not was_integrity_compromised:
                if not self._verify_store_continuity(allow_contained=True):
                    return self._recovery_decision(
                        recovered=False,
                        reason="INTEGRITY_FAULT_DETECTED_DURING_RECOVERY",
                    )
            elif not acknowledge_integrity_fault:
                return self._recovery_decision(
                    recovered=False,
                    reason="INTEGRITY_FAULT_REQUIRES_EXPLICIT_REMEDIATION",
                )

            staged_containment = self.containment.clone()
            next_release_nonce = max(0, staged_containment.last_release_nonce) + 1
            internal_token = staged_containment.issue_release_token(
                authority_id,
                next_release_nonce,
                containment_epoch=staged_containment.containment_epoch,
                explicit_authorization=True,
                integrity_remediation=was_integrity_compromised,
            )
            cleared = staged_containment.clear_with_authority(
                internal_token,
                acknowledge_integrity_fault=was_integrity_compromised,
            )
            if not cleared:
                return self._recovery_decision(
                    recovered=False, reason="CONTAINMENT_CLEAR_REJECTED"
                )

            staged_ledger = self.ledger.clone()
            staged_migration = self.migration.clone(staged_containment)
            if staged_migration.state is MigrationState.CONTAINMENT:
                staged_migration.state = MigrationState.EXPOSURE_ASSESSMENT

            if not self._persist_staged(
                staged_ledger=staged_ledger,
                staged_containment=staged_containment,
                staged_migration=staged_migration,
                cleanup_stale_temps=True,
                staged_governance=staged_governance,
            ):
                return self._recovery_decision(
                    recovered=False, reason="RECOVERY_PERSISTENCE_FAILED"
                )
            return self._recovery_decision(
                recovered=True, reason="CONTAINMENT_CLEARED_BY_QUORUM_RECOVERY"
            )

    def _commit_governed_policy_transition(
        self,
        *,
        staged_policy: WalletPolicyConfig,
        staged_governance: Dict[str, Any],
    ) -> Tuple[bool, str]:
        """Atomically persist an authorized Phase 5C policy/key lifecycle transition."""
        with self._lock_context():
            if not self._verify_store_continuity(allow_contained=True):
                return False, "STATE_CONTINUITY_FAILED"

            staged_ledger = self.ledger.clone()
            staged_containment = self.containment.clone()
            staged_migration = self.migration.clone(staged_containment)
            ok = self._persist_staged(
                staged_ledger=staged_ledger,
                staged_containment=staged_containment,
                staged_migration=staged_migration,
                staged_governance=staged_governance,
                staged_policy=staged_policy,
            )
            if not ok:
                return False, "POLICY_TRANSITION_PERSISTENCE_FAILED"
            return True, "POLICY_TRANSITION_COMMITTED"

    def verify_continuity(self) -> bool:
        """Verify durable WAL/anchor/state/witness continuity without mutating ledger."""
        with self._lock_context():
            return self._verify_store_continuity()

    def record_governed_denial(
        self,
        reason: WalletDenialReason,
        *,
        trigger_containment: bool = False,
        containment_reason: Optional[str] = None,
        allow_when_contained: bool = False,
    ) -> bool:
        """Persist a governance denial or containment trigger without mutating ledger.

        Reuses WalletStateStore continuity checks and atomic WAL/state/anchor staging.
        Returns True if the updated denial/containment state persisted cleanly.
        """
        with self._lock_context():
            if not self._verify_store_continuity(allow_contained=allow_when_contained):
                return False

            staged_ledger = self.ledger.clone()
            staged_containment = self.containment.clone()
            staged_migration = self.migration.clone(staged_containment)
            if trigger_containment:
                label = (
                    containment_reason.strip()
                    if type(containment_reason) is str and containment_reason.strip()
                    else f"governed_security_trigger:{reason.value}"
                )
                staged_containment.trigger(label)
            else:
                staged_containment.note_rejection(reason)

            return self._persist_staged(
                staged_ledger=staged_ledger,
                staged_containment=staged_containment,
                staged_migration=staged_migration,
            )
