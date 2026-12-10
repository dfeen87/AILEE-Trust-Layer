"""Real ML-DSA-65 checks for the public authorization reference."""
from dataclasses import replace
import json
import os
import shutil
import subprocess

import pytest

from ailee.domains.wallet_governance import domain_c_authorization as auth
from ailee.domains.wallet_governance.domain_c_receipt import encode_presign_receipt
from tests.test_domain_c_receipt import VECTOR

NOW = 1_700_000_010_000


@pytest.fixture(scope="module")
def keypairs():
    try:
        from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey
        keys = tuple(MLDSA65PrivateKey.generate() for _ in range(5))
    except Exception as exc:
        if os.environ.get("AILEE_REQUIRE_DOMAIN_C_PQ") == "1":
            pytest.fail(f"Required native ML-DSA-65 backend unavailable: {type(exc).__name__}")
        pytest.skip("Native ML-DSA-65 backend unavailable")
    return keys


def _pub(key):
    return key.public_key().public_bytes_raw().hex()


def _sign(key, message):
    return auth.PQApproval(auth.pq_key_id(_pub(key)), key.sign(message).hex())


@pytest.fixture
def case(keypairs, monkeypatch):
    monkeypatch.setattr(auth.time, "time_ns", lambda: NOW * 1_000_000)
    pins = tuple(_pub(k) for k in keypairs)
    enrollment = auth.AuthorizationEnrollment(pins[:2], *pins[2:])
    payload = dict(VECTOR)
    message = encode_presign_receipt(payload)
    approvals = tuple(_sign(k, message) for k in keypairs[:2])
    evidence = tuple(auth.GovernanceEvidence(role, NOW - 1000,
                    _sign(k, auth.evidence_message(message, role, NOW - 1000)))
                    for role, k in zip(auth.EVIDENCE_ROLES, keypairs[2:]))
    return enrollment, dict(expected_payload=payload, received_payload=dict(payload),
                            reservation_approvals=approvals, evidence=evidence,
                            trusted_clock_high_water_ms=NOW - 1)


def test_real_pq_and_evidence_positive(case):
    enrollment, args = case
    result = auth.verify_presign_authorization(enrollment, **args)
    assert result.verified_evidence_roles == auth.EVIDENCE_ROLES
    assert len(result.verified_reservation_keys) == 2
    assert result.evaluated_at_ms == NOW


@pytest.mark.parametrize("field", ["unsigned_txid", "sha_amounts", "sha_scriptpubkeys",
                                   "descriptor_sha256", "domain_c_challenge",
                                   "intent_commitment_sha256", "policy_commitment_sha256"])
def test_context_substitution(case, field):
    enrollment, args = case
    args["received_payload"][field] = "ff" * 32
    with pytest.raises(auth.DomainCAuthorizationError, match="receipt_context_mismatch"):
        auth.verify_presign_authorization(enrollment, **args)


def test_forged_receipt_even_when_context_matches(case):
    enrollment, args = case
    args["received_payload"]["sha_amounts"] = "ff" * 32
    args["expected_payload"] = dict(args["received_payload"])
    with pytest.raises(auth.DomainCAuthorizationError, match="invalid_mldsa65_signature"):
        auth.verify_presign_authorization(enrollment, **args)


@pytest.mark.parametrize("attack", ["missing", "duplicate", "wrong_role", "forged",
                                     "replayed", "changed_time"])
def test_evidence_attacks(case, attack):
    enrollment, args = case
    a, b, c = args["evidence"]
    if attack == "missing":
        args["evidence"] = (a, b)
    elif attack == "duplicate":
        args["evidence"] = (a, a, c)
    elif attack == "wrong_role":
        args["evidence"] = (replace(a, approval=b.approval), b, c)
    elif attack == "forged":
        args["evidence"] = (replace(a, approval=replace(a.approval,
                              signature_hex="00" * auth.SIGNATURE_BYTES)), b, c)
    elif attack == "replayed":
        # Use valid reservation signatures for another context but old evidence.
        args["received_payload"]["reservation_nonce"] = "2"
        args["expected_payload"] = dict(args["received_payload"])
    else:
        args["evidence"] = (replace(a, observed_at_ms=a.observed_at_ms + 1), b, c)
    with pytest.raises(auth.DomainCAuthorizationError):
        auth.verify_presign_authorization(enrollment, **args)


def test_replayed_evidence_with_fresh_valid_reservation(case, keypairs):
    enrollment, args = case
    args["received_payload"]["reservation_nonce"] = "2"
    args["expected_payload"] = dict(args["received_payload"])
    message = encode_presign_receipt(args["received_payload"])
    args["reservation_approvals"] = tuple(_sign(k, message) for k in keypairs[:2])
    with pytest.raises(auth.DomainCAuthorizationError, match="invalid_mldsa65_signature"):
        auth.verify_presign_authorization(enrollment, **args)


@pytest.mark.parametrize("attack", ["duplicate", "insufficient", "unknown", "forged", "short"])
def test_reservation_quorum_attacks(case, attack):
    enrollment, args = case
    a, b = args["reservation_approvals"]
    if attack == "duplicate":
        args["reservation_approvals"] = (a, a)
    elif attack == "insufficient":
        args["reservation_approvals"] = (a,)
    elif attack == "unknown":
        args["reservation_approvals"] = (a, replace(b, key_id="ff" * 32))
    elif attack == "forged":
        args["reservation_approvals"] = (a, replace(b, signature_hex="00" * auth.SIGNATURE_BYTES))
    else:
        args["reservation_approvals"] = (a, replace(b, signature_hex="00"))
    with pytest.raises(auth.DomainCAuthorizationError):
        auth.verify_presign_authorization(enrollment, **args)


def test_overlapping_pins_denied(case):
    enrollment, _ = case
    with pytest.raises(auth.DomainCAuthorizationError, match="duplicate_or_overlapping_key"):
        replace(enrollment, chain_key=enrollment.policy_key)
    with pytest.raises(auth.DomainCAuthorizationError, match="duplicate_or_overlapping_key"):
        replace(enrollment, policy_key=enrollment.reservation_keys[0])


@pytest.mark.parametrize("clock,reason", [
    (1_699_999_999_999, "clock_rollback"),
    (1_700_000_060_000, "receipt_not_current"),
    (1_700_000_040_001, "evidence_not_current"),
])
def test_clock_boundaries(case, monkeypatch, clock, reason):
    enrollment, args = case
    monkeypatch.setattr(auth.time, "time_ns", lambda: clock * 1_000_000)
    with pytest.raises(auth.DomainCAuthorizationError, match=reason):
        auth.verify_presign_authorization(enrollment, **args)


def test_expiry_during_verification(case, monkeypatch):
    enrollment, args = case
    times = iter((NOW, 1_700_000_060_000))
    monkeypatch.setattr(auth.time, "time_ns", lambda: next(times) * 1_000_000)
    with pytest.raises(auth.DomainCAuthorizationError, match="receipt_not_current"):
        auth.verify_presign_authorization(enrollment, **args)


def test_future_issuance_and_excess_ttl(case):
    enrollment, args = case
    for field, value, reason in [
        ("issued_at_ms", str(NOW + 1), "receipt_not_current"),
        ("expires_at_ms", str(1_700_000_060_001), "receipt_ttl_exceeded"),
    ]:
        changed = {**args["received_payload"], field: value}
        with pytest.raises(auth.DomainCAuthorizationError, match=reason):
            auth.verify_presign_authorization(enrollment, **{
                **args, "expected_payload": changed, "received_payload": changed})


def test_node_native_mldsa_interoperability(keypairs):
    node = shutil.which("node")
    if not node:
        if os.environ.get("AILEE_REQUIRE_DOMAIN_C_PQ") == "1":
            pytest.fail("Required Node ML-DSA runtime missing")
        pytest.skip("Node unavailable")
    # Node uses its own OpenSSL-backed native ML-DSA implementation. The
    # generated private key never leaves Node, and Python's key stays local.
    msg = encode_presign_receipt(VECTOR)
    py_key = keypairs[0]
    request = {"message": msg.hex(), "public_key": _pub(py_key),
               "signature": py_key.sign(msg).hex()}
    source = """
const c = require('node:crypto');
const x = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const m = Buffer.from(x.message, 'hex');
const prefix = Buffer.from('308207b2300b0609608648016503040312038207a100', 'hex');
const py = c.createPublicKey({key:Buffer.concat([prefix, Buffer.from(x.public_key,'hex')]),format:'der',type:'spki'});
if (!c.verify(null,m,py,Buffer.from(x.signature,'hex'))) process.exit(2);
const {publicKey, privateKey} = c.generateKeyPairSync('ml-dsa-65');
const der = publicKey.export({format:'der',type:'spki'});
if (!der.subarray(0,prefix.length).equals(prefix)) process.exit(3);
console.log(JSON.stringify({public_key:der.subarray(prefix.length).toString('hex'),signature:c.sign(null,m,privateKey).toString('hex')}));
"""
    result = subprocess.run([node, "-e", source], input=json.dumps(request),
                            capture_output=True, text=True, timeout=20)
    if result.returncode != 0 and os.environ.get("AILEE_REQUIRE_DOMAIN_C_PQ") != "1":
        pytest.skip("Node native ML-DSA interoperability unavailable")
    assert result.returncode == 0, result.stderr
    from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PublicKey
    response = json.loads(result.stdout)
    pub = MLDSA65PublicKey.from_public_bytes(bytes.fromhex(response["public_key"]))
    pub.verify(bytes.fromhex(response["signature"]), msg)
