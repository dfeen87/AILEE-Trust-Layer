"""Persistent state reference tests using actual ML-DSA-65 approvals."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
import sqlite3
import subprocess
import sys
from threading import Barrier

import pytest

from ailee.domains.wallet_governance import domain_c_authorization as auth
from ailee.domains.wallet_governance.domain_c_receipt import encode_presign_receipt
from ailee.domains.wallet_governance.domain_c_state import DomainCState, DomainCStateError, StatePins
from tests.test_domain_c_authorization import NOW, _pub, _sign, keypairs
from tests.test_domain_c_receipt import VECTOR

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX state reference")


@pytest.fixture
def enrolled(tmp_path, keypairs, monkeypatch):
    monkeypatch.setattr(auth.time, "time_ns", lambda: NOW * 1_000_000)
    tmp_path.chmod(0o700)
    pubs = tuple(_pub(k) for k in keypairs)
    pins = StatePins(**{k: VECTOR[k] for k in (
        "wallet_id", "descriptor_sha256", "operational_tapleaf_hash",
        "domain_c_key_id", "policy_commitment_sha256", "policy_epoch")},
        authorization=auth.AuthorizationEnrollment(pubs[:2], *pubs[2:]))
    path = tmp_path / "state.sqlite"
    state = DomainCState.provision(path, pins)
    return state, path, pins


def _request(state, keys, **changes):
    payload = {**VECTOR, "issued_at_ms": str(NOW), "expires_at_ms": str(NOW + 60_000),
               "domain_c_challenge": state.create_challenge(), **changes}
    message = encode_presign_receipt(payload)
    evidence = tuple(auth.GovernanceEvidence(role, NOW,
                    _sign(key, auth.evidence_message(message, role, NOW)))
                    for role, key in zip(auth.EVIDENCE_ROLES, keys[2:]))
    return dict(expected_payload=payload, received_payload=dict(payload),
                reservation_approvals=tuple(_sign(k, message) for k in keys[:2]),
                evidence=evidence)


def test_consume_and_restart_replay(enrolled, keypairs):
    state, path, pins = enrolled
    request = _request(state, keypairs)
    result = state.verify_and_consume(**request)
    assert result.receipt_sha256
    reopened = DomainCState(path, pins)
    with pytest.raises(DomainCStateError, match="nonce_consumed"):
        reopened.verify_and_consume(**request)
    # Fresh challenge cannot resurrect an already consumed nonce.
    with pytest.raises(DomainCStateError, match="nonce_consumed"):
        reopened.verify_and_consume(**_request(reopened, keypairs))


def test_concurrent_duplicate_exactly_one(enrolled, keypairs):
    state, path, pins = enrolled
    request = _request(state, keypairs)
    barrier = Barrier(8)

    def attempt():
        reopened = DomainCState(path, pins)
        barrier.wait(timeout=10)
        try:
            reopened.verify_and_consume(**request)
            return True
        except DomainCStateError:
            return False

    with ThreadPoolExecutor(max_workers=8) as executor:
        assert sum(executor.map(lambda _: attempt(), range(8))) == 1


def test_containment_persists(enrolled, keypairs):
    state, path, pins = enrolled
    request = _request(state, keypairs)
    state.activate_containment()
    reopened = DomainCState(path, pins)
    with pytest.raises(DomainCStateError, match="contained"):
        reopened.verify_and_consume(**request)
    with pytest.raises(DomainCStateError, match="contained"):
        reopened.create_challenge()
    reopened.activate_containment()


def test_wrong_epoch_and_pins(enrolled, keypairs):
    state, path, pins = enrolled
    with pytest.raises(DomainCStateError, match="local_pin_mismatch"):
        state.verify_and_consume(**_request(state, keypairs, policy_epoch="1"))
    with pytest.raises(DomainCStateError, match="state_pin_mismatch"):
        DomainCState(path, replace(pins, policy_epoch="1")).create_challenge()


def test_clock_rollback(enrolled, monkeypatch):
    state, path, pins = enrolled
    state.create_challenge()
    monkeypatch.setattr(auth.time, "time_ns", lambda: (NOW - 1) * 1_000_000)
    with pytest.raises(DomainCStateError, match="clock_rollback"):
        DomainCState(path, pins).create_challenge()
    # Clock failure must not prevent emergency containment.
    state.activate_containment()


def test_forged_approval_does_not_consume(enrolled, keypairs):
    state, _, _ = enrolled
    request = _request(state, keypairs)
    a, b = request["reservation_approvals"]
    forged = {**request, "reservation_approvals": (
        a, replace(b, signature_hex="00" * auth.SIGNATURE_BYTES))}
    with pytest.raises(DomainCStateError):
        state.verify_and_consume(**forged)
    assert state.verify_and_consume(**request).receipt_sha256


def test_challenge_reuse_with_new_nonce(enrolled, keypairs):
    state, _, _ = enrolled
    first = _request(state, keypairs)
    state.verify_and_consume(**first)
    second = _request(state, keypairs, reservation_nonce="2",
                      domain_c_challenge=first["expected_payload"]["domain_c_challenge"])
    with pytest.raises(DomainCStateError, match="challenge_unavailable"):
        state.verify_and_consume(**second)


def test_missing_corrupt_and_insecure_state(enrolled):
    _, path, pins = enrolled
    with pytest.raises(DomainCStateError):
        DomainCState.provision(path, pins)
    path.chmod(0o644)
    with pytest.raises(DomainCStateError, match="insecure_state_file"):
        DomainCState(path, pins).create_challenge()
    path.chmod(0o600)
    path.write_bytes(b"not sqlite")
    with pytest.raises(DomainCStateError):
        DomainCState(path, pins).create_challenge()
    path.unlink()
    with pytest.raises(DomainCStateError):
        DomainCState(path, pins).create_challenge()
    assert not path.exists()


def test_expired_challenge(enrolled, keypairs, monkeypatch):
    state, _, _ = enrolled
    request = _request(state, keypairs)
    monkeypatch.setattr(auth.time, "time_ns", lambda: (NOW + 60_000) * 1_000_000)
    with pytest.raises(DomainCStateError, match="challenge_not_current"):
        state.verify_and_consume(**request)


def test_storage_process_crash_before_commit(enrolled, keypairs):
    state, path, pins = enrolled
    request = _request(state, keypairs)
    # Exercise actual SQLite process-death recovery. This is a storage-level
    # test, not an injected crash in the future isolated signing process.
    child = """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1], isolation_level=None)
db.execute("BEGIN IMMEDIATE")
db.execute("UPDATE challenges SET consumed=1")
db.execute("UPDATE metadata SET contained=1")
os._exit(17)
"""
    result = subprocess.run([sys.executable, "-c", child, str(path)], timeout=10)
    assert result.returncode == 17
    assert DomainCState(path, pins).verify_and_consume(**request).receipt_sha256
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM consumed").fetchone() == (1,)
