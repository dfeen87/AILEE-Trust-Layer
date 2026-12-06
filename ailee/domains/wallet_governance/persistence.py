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

import hashlib
import hmac
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .contracts import (
    IntentRecord,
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

PERSISTENCE_SCHEMA_ID = "ailee/wallet-governance-state/v1"
ANCHOR_SCHEMA_ID = "ailee/wallet-governance-anchor/v1"
WAL_SCHEMA_ID = "ailee/wallet-governance-wal/v1"

STATE_FILENAME = "wallet_state.json"
ANCHOR_FILENAME = "wallet_state.anchor.json"
WAL_FILENAME = "wallet_state.wal.json"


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
    ) -> bytes:
        body = {
            "schema_id": ANCHOR_SCHEMA_ID,
            "wallet_id": self.wallet_id,
            "committed_seq": committed_seq,
            "committed_digest": committed_digest,
            "containment_epoch": containment.containment_epoch,
            "last_release_nonce": containment.last_release_nonce,
            "prohibited_classical_locked": migration.prohibited_classical_locked,
        }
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
    ) -> str:
        """Persist state via WAL -> primary -> anchor -> WAL-committed sequence."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        state_bytes, payload_sha256 = self._build_state_envelope(
            state_seq=state_seq,
            ledger=ledger,
            containment=containment,
            migration=migration,
        )
        anchor_bytes = self._build_anchor_bytes(
            committed_seq=state_seq,
            committed_digest=payload_sha256,
            containment=containment,
            migration=migration,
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

        anchor = self._read_verified_json(
            self.anchor_path,
            expected_schema=ANCHOR_SCHEMA_ID,
            mac_domain="ailee-wallet-anchor-mac/v1",
        )
        if anchor is not None:
            a_epoch = anchor.get("containment_epoch")
            a_rel = anchor.get("last_release_nonce")
            a_seq = anchor.get("committed_seq")
            if isinstance(a_epoch, int) and type(a_epoch) is int:
                epoch = max(epoch, a_epoch)
            if isinstance(a_rel, int) and type(a_rel) is int:
                rel_nonce = max(rel_nonce, a_rel)
            if anchor.get("prohibited_classical_locked") is True:
                locked = True
            if isinstance(a_seq, int) and type(a_seq) is int:
                seq = max(seq, a_seq)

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

        return _LoadedRecoveryHints(
            containment_epoch=epoch,
            last_release_nonce=rel_nonce,
            prohibited_classical_locked=locked,
            state_seq=seq,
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
            ),
            None,
            hints,
        )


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
    ) -> PersistentWalletSimulator:
        """Create and durably commit a fresh offline wallet state directory."""
        eff_integrity_key = (
            integrity_key
            if integrity_key is not None
            else hashlib.sha256(
                b"ailee-state-store-key/v1:" + authority_secret
            ).digest()
        )
        store = WalletStateStore(state_dir, wallet_id, eff_integrity_key)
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
            )

        eff_policy = policy or WalletPolicyConfig()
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
        )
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
    ) -> PersistentWalletSimulator:
        """Re-open an existing offline wallet across a process restart.

        Never creates an unlatched clean wallet if state is missing, corrupted,
        interrupted mid-write, or inconsistent; instead enters fail-closed CONTAINED.
        """
        eff_integrity_key = (
            integrity_key
            if integrity_key is not None
            else hashlib.sha256(
                b"ailee-state-store-key/v1:" + authority_secret
            ).digest()
        )
        store = WalletStateStore(state_dir, wallet_id, eff_integrity_key)
        eff_policy = policy or WalletPolicyConfig()
        bundle, failure_reason, hints = store.load_and_validate()

        containment = IndependentContainmentGuard(authority_secret=authority_secret)
        migration = QuantumMigrationStateMachine(
            containment,
            enforce_geometric_constraint=enforce_migration_geometry,
        )

        if bundle is not None:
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
                policy=eff_policy,
                ledger=bundle.ledger,
                containment=containment,
                migration=migration,
                classical_verifier=classical_verifier,
                geometric_observer=geometric_observer,
                pq_verifier=pq_verifier,
                state_seq=bundle.state_seq,
                committed_digest=bundle.payload_sha256,
                initialized=True,
            )

        # Fail closed on missing, interrupted, corrupted, or inconsistent state.
        reason_label = failure_reason or "unknown_state_integrity_failure"
        containment.restore_persisted_state(
            latched=True,
            reason=reason_label,
            consecutive_rejections=0,
            containment_epoch=max(hints.containment_epoch, 0) + 1,
            last_release_nonce=max(hints.last_release_nonce, 0),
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
            ledger=WalletLedgerState(),
            containment=containment,
            migration=migration,
            classical_verifier=classical_verifier,
            geometric_observer=geometric_observer,
            pq_verifier=pq_verifier,
            state_seq=hints.state_seq,
            committed_digest=None,
            initialized=False,
        )

    def status(self) -> PersistedWalletStatus:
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
        )

    def _latch_integrity_fault(self, reason: str) -> None:
        self.containment.trigger(reason, integrity_compromised=True)
        self.migration.state = MigrationState.CONTAINMENT
        self._initialized = False
        self._committed_digest = None

    def _verify_store_continuity(self, *, allow_contained: bool = False) -> bool:
        """Detect out-of-band deletion, corruption, or rollback mid-session."""
        if self.containment.active and not allow_contained:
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
        return True

    def _persist_staged(
        self,
        *,
        staged_ledger: WalletLedgerState,
        staged_containment: IndependentContainmentGuard,
        staged_migration: QuantumMigrationStateMachine,
        cleanup_stale_temps: bool = False,
    ) -> bool:
        if staged_containment.active:
            staged_migration.state = MigrationState.CONTAINMENT
        next_seq = self._state_seq + 1
        try:
            new_digest = self.store.commit_atomic(
                state_seq=next_seq,
                ledger=staged_ledger,
                containment=staged_containment,
                migration=staged_migration,
                cleanup_stale_temps=cleanup_stale_temps,
            )
        except Exception:
            self._latch_integrity_fault("interrupted_state_write")
            return False

        self.ledger.restore_from(staged_ledger)
        self.containment.restore_from(staged_containment)
        self.migration.restore_from(staged_migration)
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
        self, tx: WalletCandidateTx, intent: IntentRecord
    ) -> WalletGovernanceDecision:
        """Evaluate a candidate transaction with durable pre-commit persistence."""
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
        decision = staged_pipe.evaluate(tx, intent)

        if not self._persist_staged(
            staged_ledger=staged_ledger,
            staged_containment=staged_containment,
            staged_migration=staged_migration,
        ):
            return self._contained_decision()
        return decision

    def process_with_bounded_regen(
        self,
        generator_fn: Callable[[int], WalletCandidateTx],
        intent: IntentRecord,
    ) -> Tuple[WalletGovernanceDecision, int]:
        """Run bounded non-secret regeneration while persisting every step."""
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
            ev.target_state is MigrationState.EXPOSURE_ASSESSMENT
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

        cleanup_temps = decision.executed and from_state is MigrationState.CONTAINMENT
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
            return self._reject_recovery(staged_containment, "MISSING_RELEASE_TOKEN")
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

    def verify_continuity(self) -> bool:
        """Verify durable WAL/anchor/state continuity without mutating ledger."""
        return self._verify_store_continuity()

    def record_governed_denial(
        self,
        reason: WalletDenialReason,
        *,
        trigger_containment: bool = False,
        containment_reason: Optional[str] = None,
    ) -> bool:
        """Persist a governance denial or containment trigger without mutating ledger.

        Reuses WalletStateStore continuity checks and atomic WAL/state/anchor staging.
        Returns True if the updated denial/containment state persisted cleanly.
        """
        if not self._verify_store_continuity():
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
