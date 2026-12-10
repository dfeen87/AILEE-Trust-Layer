"""Fixture-scoped governance evidence producers; no Bitcoin key or RPC.

Local authority configuration and private ML-DSA key are trusted inputs.
The operator supplies only a PSBT, receipt and reservation approvals.
No generic sign operation or claim of live chain observation.
"""
import hashlib
import json
import struct
import subprocess
import time
from pathlib import Path

from .domain_c_authorization import (
    AuthorizationEnrollment, PQApproval, _check_freshness, _hex,
    _load_public_keys, _require, _verify, evidence_message, pq_key_id,
)
from .domain_c_descriptor import build_domain_c_descriptor
from .domain_c_receipt import encode_presign_receipt
from .domain_c_evidence_source import verify_snapshot

FIXTURE_TXID = "391a0e156d2f4f47c5790ecd6af74d97729f9824a7675a7114a7ed9fd37c7684"
FIXTURE_KEYS = (
    "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798",
    "c6047f9441ed7d6d3045406e95c07cd85c778e4b8cef3ca7abac09b95c709ee5",
    "f9308a019258c31049344f85f89d5229b531c845836f99b08601f113bce036f9",
    "e493dbf1c10d80f3581e4904930b1404cc6c13900ee0758474fa94abe8c4cd13",
    "2f8bde4d1a07209355b4a7250a5c5128e88b84bddc619ab7cba8d569b240efe4",
)
GENESIS = "0f9188f13cb7b2c71f2a335e3a4fc328bf5beb436012afca590b1a11466e2206"
MAX_MONEY = 2_100_000_000_000_000


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def local_commitment(kind, value):
    """Versioned fixture-specific commitment, not the legacy intent codec."""
    _require(kind in ("intent", "policy"), "invalid_commitment_kind")
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("ascii")
    return _sha(b"ailee-fixture-" + kind.encode("ascii") + b"/v1\x00" + encoded)


def _shape(value, fields):
    _require(type(value) is dict and set(value) == set(fields.split()), "invalid_fields")


def _amount(value):
    _require(type(value) is int and 0 <= value <= MAX_MONEY, "invalid_amount")
    return value


class _Reader:
    def __init__(self, raw):
        self.raw = raw
        self.pos = 0

    def take(self, count):
        _require(0 <= count <= len(self.raw) - self.pos, "truncated_data")
        start = self.pos
        self.pos += count
        return self.raw[start:self.pos]

    def compact(self, limit):
        first = self.take(1)[0]
        size = {253: 2, 254: 4, 255: 8}.get(first)
        n = first if size is None else int.from_bytes(self.take(size), "little")
        if size is not None:
            _require(n >= {2: 253, 4: 65536, 8: 2**32}[size], "noncanonical_length")
        _require(n <= limit, "profile_limit")
        return n

    def map(self):
        fields = {}
        while (n := self.compact(66)) != 0:
            key = self.take(n)
            _require(key not in fields and len(fields) < 16, "duplicate_or_excess_fields")
            fields[key] = self.take(self.compact(100_000))
        return fields

    def end(self):
        _require(self.pos == len(self.raw), "trailing_data")


def _tagged(tag, data):
    h = hashlib.sha256(tag).digest()
    return hashlib.sha256(h + h + data).digest()


def _inspect(psbt_hex, receipt, roles):
    """Independent Python reconstruction; every supported input is governed."""
    _require(type(psbt_hex) is str and 0 < len(psbt_hex) <= 200_000
             and len(psbt_hex) % 2 == 0, "invalid_psbt_size")
    raw = _hex(psbt_hex, len(psbt_hex) // 2)
    reader = _Reader(raw)
    _require(reader.take(5) == b"psbt\xff", "invalid_magic")
    glob = reader.map()
    _require(set(glob) == {b"\x00"}, "invalid_global_map")
    tx = glob[b"\x00"]
    _require(len(tx) <= 65_536, "transaction_size")
    r = _Reader(tx)
    version = r.take(4)
    _require(version == b"\x02\x00\x00\x00", "invalid_version")
    count = r.compact(128)
    _require(count == 2, "fixture_input_count")
    points, sequences = [], []
    for _ in range(count):
        points.append(r.take(36))
        _require(r.compact(0) == 0, "nonempty_scriptsig")
        sequences.append(r.take(4))
    _require(len(set(points)) == count and all(p[:32] != bytes(32) for p in points),
             "invalid_outpoint")
    count_out = r.compact(128)
    _require(count_out == 2, "fixture_output_count")
    start = r.pos
    outputs = []
    for _ in range(count_out):
        amount = _amount(int.from_bytes(r.take(8), "little"))
        script = r.take(r.compact(10_000))
        _require(bool(script), "empty_output_script")
        outputs.append({"amount_sats": amount, "script_pubkey_hex": script.hex()})
    serialized_outputs = tx[start:r.pos]
    locktime = r.take(4)
    r.end()
    descriptor = build_domain_c_descriptor(roles[0], roles[1], tuple(roles[2:]))
    expected_script = bytes.fromhex(descriptor.script_pubkey_hex)
    leaf = bytes.fromhex(descriptor.operational_tapleaf_hash)
    sig_key = b"\x14" + bytes.fromhex(roles[1]) + leaf
    control_key = b"\x15" + bytes.fromhex(descriptor.operational_control_block_hex)
    prevouts, amounts, scripts, signatures = [], [], [], []
    for point in points:
        fields = reader.map()
        required = {b"\x01", sig_key, control_key}
        optional = {b"\x03", b"\x17", b"\x18"}
        _require(required <= set(fields) <= required | optional, "invalid_input_fields")
        _require(fields.get(b"\x03", bytes(4)) == bytes(4), "invalid_sighash")
        _require(fields[control_key] == bytes.fromhex(descriptor.operational_script_hex) + b"\xc0",
                 "wrong_control_script")
        _require(fields.get(b"\x17", control_key[2:34])
                 == control_key[2:34], "wrong_internal_key")
        _require(fields.get(b"\x18", bytes.fromhex(descriptor.merkle_root))
                 == bytes.fromhex(descriptor.merkle_root), "wrong_merkle_root")
        witness = fields[b"\x01"]
        _require(len(witness) == 43 and witness[8:] == b"\x22" + expected_script,
                 "wrong_witness_utxo")
        amount = _amount(int.from_bytes(witness[:8], "little"))
        _require(amount > 0 and len(fields[sig_key]) == 64, "invalid_input")
        amounts.append(witness[:8])
        scripts.append(witness[8:])
        signatures.append(fields[sig_key])
        prevouts.append({"txid": point[:32][::-1].hex(),
                         "vout": int.from_bytes(point[32:], "little"),
                         "amount_sats": amount, "script_pubkey_hex": expected_script.hex()})
    for _ in range(count_out):
        _require(reader.map() == {}, "unsupported_output_metadata")
    reader.end()
    total_in = _amount(sum(p["amount_sats"] for p in prevouts))
    total_out = _amount(sum(o["amount_sats"] for o in outputs))
    _require(total_in >= total_out, "overspend")
    commitments = {
        "unsigned_txid": hashlib.sha256(hashlib.sha256(tx).digest()).digest()[::-1].hex(),
        "sha_prevouts": _sha(b"".join(points)),
        "sha_amounts": _sha(b"".join(amounts)),
        "sha_scriptpubkeys": _sha(b"".join(scripts)),
        "sha_sequences": _sha(b"".join(sequences)),
        "sha_outputs": _sha(serialized_outputs),
    }
    expected_points = [(_sha(b"ailee-domain-c-synthetic-outpoint/v1\x00"
                            + bytes.fromhex(roles[0]) + bytes([i])), vout)
                       for i, vout in enumerate((3, 7))]
    _require([(p["txid"], p["vout"]) for p in prevouts] == expected_points
             and [p["amount_sats"] for p in prevouts] == [120_000, 90_000],
             "not_enrollment_synthetic_outpoints")
    _require(all(receipt[k] == v for k, v in commitments.items()), "receipt_binding_mismatch")
    _require(receipt["descriptor_sha256"] == descriptor.descriptor_sha256
             and receipt["operational_tapleaf_hash"] == descriptor.operational_tapleaf_hash
             and receipt["domain_c_key_id"] == _sha(bytes.fromhex(roles[0])),
             "descriptor_binding_mismatch")
    # Independent BIP341/342 script-path digest reconstruction, no annex.
    from coincurve import PublicKeyXOnly
    key = PublicKeyXOnly(bytes.fromhex(roles[1]))
    common = (b"\x00\x00" + version + locktime + b"".join(
        bytes.fromhex(commitments[k]) for k in ("sha_prevouts", "sha_amounts",
            "sha_scriptpubkeys", "sha_sequences", "sha_outputs")) + b"\x02")
    for i, signature in enumerate(signatures):
        digest = _tagged(b"TapSighash", common + struct.pack("<I", i)
                         + leaf + b"\x00" + b"\xff" * 4)
        _require(key.verify(signature, digest), "invalid_operator_signature")
    return commitments, prevouts, outputs, total_in - total_out


def _clock():
    return time.time_ns() // 1_000_000


def produce(role, config, source_envelope, private_key, request):
    """Produce one affirmative fixture attestation only after local checks."""
    _require(role in ("policy", "chain", "runtime"), "unsupported_role")
    _shape(config, "fixture_only role pins enrollment source_keys ipc_client_key ipc_server_key role_keys")
    _require(config["role"] == role, "wrong_config_role")
    _require(config["fixture_only"] is True, "fixture_scope_required")
    _shape(request, "psbt_hex receipt approvals")
    receipt = request["receipt"]
    message = encode_presign_receipt(receipt)
    start = _clock()
    _check_freshness(receipt, (), start, 0)
    pins = config["pins"]
    _shape(pins, "wallet_id descriptor_sha256 operational_tapleaf_hash domain_c_key_id "
                 "policy_commitment_sha256 policy_epoch")
    _require(all(receipt[k] == v for k, v in pins.items()), "local_pin_mismatch")
    e = config["enrollment"]
    _shape(e, "reservation_keys policy_key chain_key runtime_key quorum")
    enrollment = AuthorizationEnrollment(tuple(e["reservation_keys"]), e["policy_key"],
                                         e["chain_key"], e["runtime_key"], e["quorum"])
    source_keys = config["source_keys"]
    _shape(source_keys, "policy chain runtime")
    all_keys = (*enrollment.reservation_keys, enrollment.policy_key, enrollment.chain_key,
                enrollment.runtime_key, config["ipc_client_key"], config["ipc_server_key"], *source_keys.values())
    _require(len({pq_key_id(k) for k in all_keys}) == len(all_keys),
             "overlapping_source_or_authority_key")
    local, source_time = verify_snapshot(role, config, source_envelope, message, start)
    _require(int(receipt["issued_at_ms"]) <= source_time <= start, "source_predates_receipt")
    monotonic_start = time.monotonic_ns()
    from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey
    _require(isinstance(private_key, MLDSA65PrivateKey), "invalid_role_key")
    public = private_key.public_key().public_bytes_raw().hex()
    _require(public == getattr(enrollment, role + "_key"), "wrong_role_key")
    approvals = request["approvals"]
    _require(type(approvals) is list and enrollment.quorum <= len(approvals)
             <= len(enrollment.reservation_keys), "invalid_quorum")
    keys = _load_public_keys(enrollment)
    allowed = {pq_key_id(k) for k in enrollment.reservation_keys}
    seen = set()
    for item in approvals:
        _shape(item, "key_id signature_hex")
        signer = _verify(PQApproval(**item), message, allowed, keys)
        _require(signer not in seen, "duplicate_approval")
        seen.add(signer)
    roles = config["role_keys"]
    _require(type(roles) is list and len(roles) == 5, "invalid_enrolled_roles")
    commitments, prevouts, outputs, fee = _inspect(request["psbt_hex"], receipt, roles)
    if role == "policy":
        _shape(local, "intent policy contained")
        _require(local["contained"] is False, "contained")
        intent, policy = local["intent"], local["policy"]
        _shape(intent, "wallet_id outputs not_before_ms expires_at_ms")
        _shape(policy, "wallet_id epoch max_fee_sats max_total_output_sats")
        _require(intent["wallet_id"] == policy["wallet_id"] == receipt["wallet_id"]
                 and policy["epoch"] == receipt["policy_epoch"], "policy_context_mismatch")
        _require(local_commitment("intent", intent) == receipt["intent_commitment_sha256"]
                 and local_commitment("policy", policy) == receipt["policy_commitment_sha256"],
                 "local_intent_or_policy_mismatch")
        _require(type(intent["outputs"]) is list and len(intent["outputs"]) == len(outputs),
                 "intent_output_mismatch")
        for out in intent["outputs"]:
            _shape(out, "amount_sats script_pubkey_hex")
            _amount(out["amount_sats"])
        _require(intent["outputs"] == outputs, "intent_output_mismatch")
        _require(fee <= _amount(policy["max_fee_sats"]) and
                 sum(o["amount_sats"] for o in outputs)
                 <= _amount(policy["max_total_output_sats"]), "policy_limit_exceeded")
        _require(type(intent["not_before_ms"]) is int and type(intent["expires_at_ms"]) is int
                 and intent["not_before_ms"] <= source_time <= start < intent["expires_at_ms"]
                 and int(receipt["expires_at_ms"]) <= intent["expires_at_ms"], "intent_not_current")
    elif role == "chain":
        _shape(local, "source network_genesis_hash observed_at_ms unspent")
        _require(local["source"] == "synthetic_fixture_only"
                 and local["network_genesis_hash"] == receipt["network_genesis_hash"] == GENESIS,
                 "wrong_chain_source")
        observed = local["observed_at_ms"]
        _require(type(observed) is int and int(receipt["issued_at_ms"]) <= observed <= start
                 and start - observed <= 30_000 and observed == source_time, "stale_chain_snapshot")
        _require(type(local["unspent"]) is list and len(local["unspent"]) == len(prevouts),
                 "chain_prevouts_mismatch")
        for row in local["unspent"]:
            _shape(row, "txid vout amount_sats script_pubkey_hex")
            _amount(row["amount_sats"])
            _require(type(row["vout"]) is int and 0 <= row["vout"] <= 2**32 - 1,
                     "invalid_chain_outpoint")
        _require(local["unspent"] == prevouts, "chain_prevouts_mismatch")
    else:
        _shape(local, "verifier_path verifier_sha256 offline_fixture_only")
        _require(local["offline_fixture_only"] is True, "runtime_profile_mismatch")
        path = Path(local["verifier_path"])
        _require(path.is_absolute() and path.is_file() and not path.is_symlink(),
                 "invalid_verifier_path")
        _hex(local["verifier_sha256"], 32)
        _require(_sha(path.read_bytes()) == local["verifier_sha256"], "verifier_digest_mismatch")
        result = subprocess.run([str(path)], input=json.dumps({
            "operation": "inspect_psbt", "psbt_hex": request["psbt_hex"],
            "role_keys": roles, "receipt": receipt}),
            text=True, capture_output=True, timeout=10, check=False)
        _require(result.returncode == 0 and len(result.stdout) <= 8192, "runtime_verification_failed")
        report = json.loads(result.stdout)
        _require(report == {"status": "operator_signatures_verified_only",
                            "commitments": commitments, "signing_enabled": False,
                            "authorization_granted": False}, "runtime_disagreement")
    checked = _clock()
    _check_freshness(receipt, (), checked, start)
    # All roles carry the authenticated source observation time, never a
    # newly minted timestamp that could extend its allowed age.
    observed = source_time
    _require(0 <= checked - observed <= 30_000, "stale_source_snapshot")
    if role == "policy":
        _require(checked < local["intent"]["expires_at_ms"], "intent_not_current")
    signature = private_key.sign(evidence_message(message, role, observed))
    private_key.public_key().verify(signature, evidence_message(message, role, observed))
    end = _clock()
    _check_freshness(receipt, (), end, start)
    elapsed = (time.monotonic_ns() - monotonic_start) // 1_000_000
    _require(abs((end - start) - elapsed) <= 2_000, "source_clock_divergence")
    _require(0 <= end - observed <= 30_000, "evidence_not_current")
    if role == "policy":
        _require(end < local["intent"]["expires_at_ms"], "intent_not_current")
    return {"role": role, "observed_at_ms": observed, "approval": {
        "key_id": pq_key_id(public), "signature_hex": signature.hex()}}
