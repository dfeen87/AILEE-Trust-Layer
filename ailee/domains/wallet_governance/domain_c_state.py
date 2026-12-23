"""Regtest-only persistent public authorization reference, not a signing TCB.

Requires a trusted, private local directory and filesystem with working SQLite
locking and durability. No private key, signature release, IPC, policy change,
state reset or rollback-resistance claim.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
import stat

from . import domain_c_authorization as auth
from .domain_c_receipt import encode_presign_receipt

CHALLENGE_TTL_MS = 60_000


class DomainCStateError(ValueError):
    """State unavailable or a mandatory state predicate denied the request."""


def _require(condition, reason):
    if not condition:
        raise DomainCStateError(reason)


@dataclass(frozen=True)
class StatePins:
    """Local enrollment; no fields may be supplied by operator IPC."""

    wallet_id: str
    descriptor_sha256: str
    operational_tapleaf_hash: str
    domain_c_key_id: str
    policy_commitment_sha256: str
    policy_epoch: str
    authorization: auth.AuthorizationEnrollment

    def __post_init__(self):
        _require(type(self.authorization) is auth.AuthorizationEnrollment, "invalid_enrollment")
        _require(type(self.wallet_id) is str and 1 <= len(self.wallet_id) <= 64
                 and all(c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
                         for c in self.wallet_id), "invalid_wallet")
        for value in (self.descriptor_sha256, self.operational_tapleaf_hash,
                      self.domain_c_key_id, self.policy_commitment_sha256):
            auth._hex(value, 32)
        _require(type(self.policy_epoch) is str and 1 <= len(self.policy_epoch) <= 20
                 and self.policy_epoch[0] != "0"
                 and all(c in "0123456789" for c in self.policy_epoch)
                 and int(self.policy_epoch) <= 2**64 - 1, "invalid_epoch")

    def digest(self):
        a = self.authorization
        payload = [self.wallet_id, self.descriptor_sha256, self.operational_tapleaf_hash,
                   self.domain_c_key_id, self.policy_commitment_sha256, self.policy_epoch,
                   [auth.pq_key_id(k) for k in a.reservation_keys], a.quorum,
                   auth.pq_key_id(a.policy_key), auth.pq_key_id(a.chain_key),
                   auth.pq_key_id(a.runtime_key)]
        return hashlib.sha256(b"ailee-domain-c-state-pins/v1\x00" +
                              json.dumps(payload, separators=(",", ":")).encode("ascii")).hexdigest()


_SCHEMA = (
    "CREATE TABLE metadata (id INTEGER PRIMARY KEY CHECK(id=1), "
    "pins TEXT NOT NULL, high_water TEXT NOT NULL, "
    "contained INTEGER NOT NULL CHECK(contained IN (0,1)))",
    "CREATE TABLE challenges (challenge TEXT PRIMARY KEY NOT NULL, "
    "issued TEXT NOT NULL, expires TEXT NOT NULL, "
    "consumed INTEGER NOT NULL CHECK(consumed IN (0,1)))",
    "CREATE TABLE consumed (nonce TEXT PRIMARY KEY NOT NULL, "
    "challenge TEXT UNIQUE NOT NULL REFERENCES challenges(challenge), "
    "receipt_digest TEXT NOT NULL, evaluated TEXT NOT NULL)",
)


class DomainCState:
    """Single-wallet state bound to a fixed policy epoch and local public pins."""

    def __init__(self, path: Path, pins: StatePins):
        _require(os.name == "posix", "unsupported_state_platform")
        _require(type(pins) is StatePins, "invalid_state_pins")
        self._path = Path(path).absolute()
        self._pins = pins

    def _check_directory(self):
        st = self._path.parent.lstat()
        _require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid()
                 and not (st.st_mode & 0o077), "insecure_state_directory")

    def _check_file(self):
        st = self._path.lstat()
        _require(stat.S_ISREG(st.st_mode) and st.st_uid == os.geteuid()
                 and st.st_nlink == 1 and not (st.st_mode & 0o077),
                 "insecure_state_file")

    def _connect(self):
        self._check_directory()
        self._check_file()
        conn = sqlite3.connect(self._path.as_uri() + "?mode=rw", uri=True,
                               isolation_level=None, timeout=5.0)
        try:
            conn.execute("PRAGMA trusted_schema=OFF")
            conn.execute("PRAGMA foreign_keys=ON")
            _require(conn.execute("PRAGMA journal_mode").fetchone() == ("delete",),
                     "unexpected_journal_mode")
            conn.execute("PRAGMA synchronous=EXTRA")
            _require(conn.execute("PRAGMA synchronous").fetchone() == (3,),
                     "durability_unavailable")
            return conn
        except BaseException:
            conn.close()
            raise

    @classmethod
    def provision(cls, path: Path, pins: StatePins):
        """Explicit offline enrollment. Refuses to overwrite any existing file."""
        state = cls(path, pins)
        try:
            state._check_directory()
            fd = os.open(state._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
            with state._transaction(validate=False) as conn:
                for statement in _SCHEMA:
                    conn.execute(statement)
                conn.execute("PRAGMA user_version=1")
                conn.execute("INSERT INTO metadata VALUES (1, ?, ?, 0)",
                             (pins.digest(), str(auth._host_time_ms())))
            directory_fd = os.open(state._path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except (OSError, sqlite3.Error, auth.DomainCAuthorizationError) as exc:
            # Do not remove or recreate a partially provisioned database.
            raise DomainCStateError("state_provision_failed") from exc
        return state

    @contextmanager
    def _transaction(self, validate=True):
        conn = None
        try:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            if validate:
                self._validate(conn)
            yield conn
            conn.execute("COMMIT")
        except (OSError, sqlite3.Error, auth.DomainCAuthorizationError) as exc:
            raise DomainCStateError("state_or_authorization_unavailable") from exc
        finally:
            if conn is not None:
                # Closing rolls back an uncommitted transaction.
                conn.close()

    def _validate(self, conn):
        _require(conn.execute("PRAGMA user_version").fetchone() == (1,),
                 "unsupported_state_version")
        _require(conn.execute("PRAGMA quick_check").fetchall() == [("ok",)],
                 "state_integrity_failure")
        _require(not conn.execute("PRAGMA foreign_key_check").fetchall(),
                 "state_integrity_failure")
        schema = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' "
                              "ORDER BY name").fetchall()
        _require(sorted(row[0] for row in schema) == sorted(_SCHEMA),
                 "unexpected_state_schema")
        _require(not conn.execute("SELECT 1 FROM sqlite_master "
                                  "WHERE type IN ('trigger','view')").fetchall(),
                 "unexpected_state_schema")
        self._metadata(conn)

    def _metadata(self, conn):
        rows = conn.execute("SELECT id,pins,high_water,contained FROM metadata").fetchall()
        _require(len(rows) == 1 and rows[0][0] == 1, "missing_enrolled_state")
        _, pins, high, contained = rows[0]
        _require(pins == self._pins.digest() and contained in (0, 1), "state_pin_mismatch")
        _require(type(high) is str and 1 <= len(high) <= 20 and high[0] != "0"
                 and all(c in "0123456789" for c in high)
                 and int(high) <= 2**64 - 1, "invalid_clock_state")
        return int(high), bool(contained)

    def _current(self, conn):
        high, contained = self._metadata(conn)
        _require(not contained, "contained")
        now = auth._host_time_ms()
        _require(now >= high, "clock_rollback")
        return now, high

    def activate_containment(self):
        """Persist irreversible local containment; no clock required to stop."""
        with self._transaction() as conn:
            conn.execute("UPDATE metadata SET contained=1 WHERE id=1")

    def create_challenge(self) -> str:
        """Persist one local random challenge before returning it."""
        with self._transaction() as conn:
            now, _ = self._current(conn)
            _require(now <= 2**64 - 1 - CHALLENGE_TTL_MS, "clock_overflow")
            challenge = secrets.token_hex(32)
            conn.execute("INSERT INTO challenges VALUES (?, ?, ?, 0)",
                         (challenge, str(now), str(now + CHALLENGE_TTL_MS)))
            conn.execute("UPDATE metadata SET high_water=? WHERE id=1", (str(now),))
        return challenge

    def verify_and_consume(self, *, expected_payload: dict, received_payload: dict,
                           reservation_approvals, evidence):
        """Authenticate and consume exactly once, returning only an audit result.

        expected_payload must originate in the trusted local boundary.
        No caller-provided authorization result or clock is accepted.
        """
        # Snapshot both mappings before locking; receipt fields are scalar.
        _require(type(expected_payload) is dict and type(received_payload) is dict,
                 "invalid_receipt")
        expected, received = dict(expected_payload), dict(received_payload)
        with self._transaction() as conn:
            now, high = self._current(conn)
            # Validate complete schema before using untrusted fields as SQL values.
            try:
                encode_presign_receipt(expected)
                encode_presign_receipt(received)
            except (ValueError, TypeError) as exc:
                raise DomainCStateError("invalid_receipt") from exc
            for field in ("wallet_id", "descriptor_sha256", "operational_tapleaf_hash",
                          "domain_c_key_id", "policy_commitment_sha256", "policy_epoch"):
                _require(expected[field] == getattr(self._pins, field), "local_pin_mismatch")
            nonce = expected["reservation_nonce"]
            challenge = expected["domain_c_challenge"]
            _require(conn.execute("SELECT 1 FROM consumed WHERE nonce=?", (nonce,)).fetchone()
                     is None, "nonce_consumed")
            row = conn.execute("SELECT issued,expires,consumed FROM challenges WHERE challenge=?",
                               (challenge,)).fetchone()
            _require(row is not None and row[2] == 0, "challenge_unavailable")
            _require(int(row[0]) <= int(expected["issued_at_ms"]) <= now < int(row[1]),
                     "challenge_not_current")
            result = auth.verify_presign_authorization(
                self._pins.authorization, expected_payload=expected, received_payload=received,
                reservation_approvals=reservation_approvals, evidence=evidence,
                trusted_clock_high_water_ms=max(now, high))
            end = auth._host_time_ms()
            _require(end >= result.evaluated_at_ms and end < int(row[1]), "challenge_not_current")
            auth._check_freshness(expected, evidence, end, max(now, result.evaluated_at_ms))
            conn.execute("INSERT INTO consumed VALUES (?, ?, ?, ?)",
                         (nonce, challenge, result.receipt_sha256, str(end)))
            cursor = conn.execute("UPDATE challenges SET consumed=1 "
                                  "WHERE challenge=? AND consumed=0", (challenge,))
            _require(cursor.rowcount == 1, "challenge_unavailable")
            conn.execute("UPDATE metadata SET high_water=? WHERE id=1", (str(end),))
        # No result can escape until COMMIT has returned successfully.
        # This is an audit record, never an authorization to sign later.
        return result
