"""Integrated release tests for a fixed synthetic transaction and public key."""
from concurrent.futures import ThreadPoolExecutor
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from threading import Barrier

from coincurve import PrivateKey, PublicKeyXOnly
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, NoEncryption

from ailee.domains.wallet_governance.domain_c_evidence_producer import local_commitment, GENESIS
from tests.test_domain_c_rust_boundary import _fixture
from ailee.domains.wallet_governance.domain_c_evidence_source import canonical
from ailee.domains.wallet_governance.domain_c_receipt import encode_presign_receipt
from ailee.domains.wallet_governance.domain_c_authorization import evidence_message
from scripts.domain_c_schnorr_check import signed_fixture
from scripts.domain_c_ipc_client_fixture import exchange as ipc_exchange
from scripts.domain_c_falsification import run_campaign, record
from tests.test_domain_c_descriptor import KEYS
from tests.test_domain_c_rust_psbt import _assemble, _tagged


def parse_maps(raw):
    assert raw[:5] == b"psbt\xff"
    pos = 5

    def compact():
        nonlocal pos
        n = raw[pos]
        pos += 1
        if n < 253:
            return n
        size = {253: 2, 254: 4, 255: 8}[n]
        n = int.from_bytes(raw[pos:pos + size], "little")
        pos += size
        return n

    maps = []
    while pos < len(raw):
        fields = {}
        while (n := compact()) != 0:
            key = raw[pos:pos + n]
            pos += n
            size = compact()
            assert key not in fields
            fields[key] = raw[pos:pos + size]
            pos += size
        maps.append(fields)
    assert pos == len(raw) and len(maps) == 5
    return maps


def main():
    exe = sys.argv[1]
    verifier = Path(sys.argv[2]).resolve()
    report_path = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(tempfile.gettempdir()) / 'domain-c-falsification.jsonl'
    report_path.write_text('', encoding='utf-8')
    base, glob, ins, outs, commitments, tx, script = signed_fixture()
    base["receipt"]["domain_c_key_id"] = hashlib.sha256(bytes.fromhex(KEYS[0])).hexdigest()
    now = time.time_ns() // 1_000_000
    intent = {"wallet_id": base["receipt"]["wallet_id"], "not_before_ms": now - 1000,
              "expires_at_ms": now + 300_000,
              "outputs": [{"amount_sats": 150_000, "script_pubkey_hex": "5120" + "33" * 32},
                          {"amount_sats": 59_000, "script_pubkey_hex": "0014" + "44" * 20}]}
    policy = {"wallet_id": intent["wallet_id"], "epoch": base["receipt"]["policy_epoch"],
              "max_fee_sats": 1000, "max_total_output_sats": 209_000}
    base["receipt"]["intent_commitment_sha256"] = local_commitment("intent", intent)
    base["receipt"]["policy_commitment_sha256"] = local_commitment("policy", policy)
    leaf = bytes.fromhex(base["receipt"]["operational_tapleaf_hash"])
    psbt = _assemble(glob, ins, outs)
    keys = [MLDSA65PrivateKey.generate() for _ in range(5)]
    pubs = [k.public_key().public_bytes_raw() for k in keys]
    client_key = MLDSA65PrivateKey.generate()
    pins = {k: base["receipt"][k] for k in (
        "wallet_id", "descriptor_sha256", "operational_tapleaf_hash",
        "domain_c_key_id", "policy_commitment_sha256", "policy_epoch")}
    pins.update(quorum=2, reservation_keys=[p.hex() for p in pubs[:2]],
                policy_key=pubs[2].hex(), chain_key=pubs[3].hex(),
                runtime_key=pubs[4].hex(), fixture_cosign=True,
                ipc_client_key=client_key.public_key().public_bytes_raw().hex())

    def approval(i, msg):
        return {"key_id": hashlib.sha256(pubs[i]).hexdigest(),
                "signature_hex": keys[i].sign(msg).hex()}

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        server_dir = root / "ipc-server"
        server_dir.mkdir(mode=0o700)
        server_key_path = server_dir / "server.seed"
        init_server = subprocess.run([exe, "--ipc-key-init", str(server_key_path)],
                                     text=True, capture_output=True, timeout=20)
        assert init_server.returncode == 0, init_server.stderr
        pins["ipc_server_key"] = json.loads(init_server.stdout)["ipc_server_key"]
        assert server_key_path.stat().st_mode & 0o777 == 0o600
        assert subprocess.run([exe, "--ipc-key-init", str(server_key_path)],
                              capture_output=True, timeout=20).returncode != 0

        def exchange(*args, **kwargs):
            return ipc_exchange(*args, server_key_path=server_key_path, **kwargs)

        # Native custody owns the generated enforcer scalar. The harness
        # creates independent ephemeral operator and recovery keys.
        operator_key = PrivateKey()
        recovery = [PrivateKey().public_key_xonly.format().hex() for _ in range(3)]
        custody_dir = root / "custody"
        custody_dir.mkdir(mode=0o700)
        custody_config = root / "custody-config.json"
        custody_config.write_bytes(canonical({
            "network": "regtest", "wallet_id": pins["wallet_id"],
            "policy_epoch": pins["policy_epoch"],
            "policy_commitment_sha256": pins["policy_commitment_sha256"],
            "operator_key": operator_key.public_key_xonly.format().hex(),
            "recovery_keys": recovery,
            **{k: pins[k] for k in ("reservation_keys", "policy_key", "chain_key", "runtime_key", "quorum")},
        }))
        custody_config.chmod(0o600)
        custody_exe = Path(exe).resolve().with_name("ailee-domain-c-custody-preview")
        provision = subprocess.run([str(custody_exe), str(custody_config), str(custody_dir), "provision"],
                                   text=True, capture_output=True, timeout=20)
        assert provision.returncode == 0, provision.stderr
        manifest = json.loads(provision.stdout)
        roles = manifest["role_keys"]
        assert roles[0] != KEYS[0]
        base, glob, ins, outs, commitments, tx, script = signed_fixture(roles, True, operator_key)
        for field in ("descriptor_sha256", "operational_tapleaf_hash", "domain_c_key_id"):
            pins[field] = manifest[field]
            base["receipt"][field] = manifest[field]
        base["receipt"]["intent_commitment_sha256"] = local_commitment("intent", intent)
        base["receipt"]["policy_commitment_sha256"] = pins["policy_commitment_sha256"]
        leaf = bytes.fromhex(base["receipt"]["operational_tapleaf_hash"])
        psbt = _assemble(glob, ins, outs)
        pins["custody"] = {"config_path": str(custody_config), "directory": str(custody_dir),
                           "manifest_sha256": hashlib.sha256((custody_dir / "enrollment.json").read_bytes()).hexdigest()}
        enrollment = root / "enrollment.json"
        anchor = root / "anchor"
        anchor.mkdir(mode=0o700)
        init = subprocess.run([exe, "--anchor-init", str(anchor)], text=True,
                              capture_output=True, timeout=20)
        assert init.returncode == 0, init.stderr
        pins["continuity_anchor_id"] = json.loads(init.stdout)["anchor_id"]
        enrollment.write_text(json.dumps(pins), encoding="utf-8")
        state = root / "state"
        state.mkdir(mode=0o700)
        source = _fixture()[0]["prevouts"]
        unspent = [{**row, "script_pubkey_hex": script.hex(),
                    "txid": hashlib.sha256(b"ailee-domain-c-synthetic-outpoint/v1\x00" +
                                            bytes.fromhex(roles[0]) + bytes([i])).hexdigest()}
                   for i, row in enumerate(source)]
        role_files = {}
        role_names = ("policy", "chain", "runtime")
        source_keys = {role: MLDSA65PrivateKey.generate() for role in role_names}
        source_pubs = {role: key.public_key().public_bytes_raw().hex()
                       for role, key in source_keys.items()}
        source_files = {}
        for role, key in source_keys.items():
            file = root / (role + "-source.pem")
            file.write_bytes(key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
            file.chmod(0o600)
            source_files[role] = file
        for i, role in enumerate(role_names, 2):
            keyfile = root / (role + ".pem")
            keyfile.write_bytes(keys[i].private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
            keyfile.chmod(0o600)
            configfile = root / (role + ".json")
            role_files[role] = (configfile, keyfile)

        def config_for(role, observed):
            local = {
                "policy": {"intent": intent, "policy": policy, "contained": False},
                "chain": {"source": "synthetic_fixture_only", "network_genesis_hash": GENESIS,
                          "observed_at_ms": observed, "unspent": unspent},
                "runtime": {"verifier_path": str(verifier),
                            "verifier_sha256": hashlib.sha256(verifier.read_bytes()).hexdigest(),
                            "offline_fixture_only": True},
            }[role]
            return {"fixture_only": True, "role": role, "source_keys": dict(source_pubs),
                    "ipc_client_key": pins["ipc_client_key"], "ipc_server_key": pins["ipc_server_key"],
                    "role_keys": list(roles), "pins": {k: pins[k] for k in (
                "wallet_id", "descriptor_sha256", "operational_tapleaf_hash",
                "domain_c_key_id", "policy_commitment_sha256", "policy_epoch")},
                "enrollment": {k: pins[k] for k in (
                    "quorum", "reservation_keys", "policy_key", "chain_key", "runtime_key")},
                "local": local}

        def private_write(path, value):
            path.write_bytes(canonical(value))
            path.chmod(0o600)

        def source_envelope(role, config, request, source_override=None, observed_override=None):
            static = {k: v for k, v in config.items() if k != "local"}
            observed = int(request["receipt"]["issued_at_ms"])
            snapshot = {"role": role, "config_sha256": hashlib.sha256(canonical(static)).hexdigest(),
                        "receipt_sha256": hashlib.sha256(encode_presign_receipt(request["receipt"])).hexdigest(),
                        "observed_at_ms": observed if observed_override is None else observed_override,
                        "local": config["local"]}
            snapshot_file = root / (role + "-observation.json")
            private_write(snapshot_file, snapshot)
            return positive(subprocess.run(
                [sys.executable, "scripts/domain_c_evidence_fixture.py", "--source", role,
                 str(snapshot_file), str(source_override or source_files[role])],
                input="", text=True, capture_output=True, timeout=20))

        def produce(role, config, request, key_override=None, envelope=None, pin_override=None):
            configfile, keyfile = role_files[role]
            static = {k: v for k, v in config.items() if k != "local"}
            private_write(configfile, static)
            envelope_file = root / (role + "-envelope.json")
            private_write(envelope_file, envelope if envelope is not None else
                          source_envelope(role, config, request))
            pin = hashlib.sha256(configfile.read_bytes()).hexdigest()
            return subprocess.run([sys.executable, "scripts/domain_c_evidence_fixture.py",
                                   role, str(configfile), str(key_override or keyfile),
                                   str(envelope_file), pin_override or pin],
                                  input=json.dumps(request), text=True, capture_output=True,
                                  timeout=20)

        def direct(op, payload=None):
            return subprocess.run([exe, str(enrollment), str(state), op, str(anchor)],
                                  input=json.dumps(payload) if payload is not None else "",
                                  text=True, capture_output=True, timeout=20)

        def invoke(op, payload=None):
            if op in ("provision", "contain"):
                return direct(op, payload)
            return exchange(exe, enrollment, state, anchor, client_key, op, payload)[0]

        def positive(result):
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)

        def denied(result):
            assert result.returncode != 0 and not result.stdout, result.stdout

        def verify_release_report(report):
            assert report["fixture_only"] and report["fixture_signature_released"]
            assert report["consumed"] and not report["signing_enabled"]
            assert not report["authorization_granted"]
            signed = parse_maps(bytes.fromhex(report["signed_psbt_hex"]))
            original = parse_maps(psbt)
            pub = PublicKeyXOnly(bytes.fromhex(roles[0]))
            sig_key = b"\x14" + bytes.fromhex(roles[0]) + leaf
            for i in range(2):
                sig = signed[i + 1].pop(sig_key)
                assert len(sig) == 64
                preimage = (b"\x00\x00" + tx[:4] + tx[-4:] +
                            b"".join(bytes.fromhex(commitments[k]) for k in (
                                "sha_prevouts", "sha_amounts", "sha_scriptpubkeys",
                                "sha_sequences", "sha_outputs")) +
                            b"\x02" + struct.pack("<I", i) + leaf + b"\x00" + b"\xff" * 4)
                assert pub.verify(sig, _tagged(b"TapSighash", preimage))
            assert signed == original

        def verify_release(result):
            verify_release_report(positive(result))

        def snapshot():
            return ((state / "state.json").read_bytes(), (anchor / "checkpoint.json").read_bytes())

        def request(nonce):
            challenge = positive(invoke("challenge"))["challenge"]
            now = time.time_ns() // 1_000_000
            payload = {**base["receipt"], "reservation_nonce": str(nonce),
                       "domain_c_challenge": challenge, "issued_at_ms": str(now),
                       "expires_at_ms": str(now + 60_000)}
            msg = encode_presign_receipt(payload)
            auth = {"receipt": payload, "approvals": [approval(i, msg) for i in range(2)]}
            candidate = {**auth, "psbt_hex": psbt.hex()}
            auth["evidence"] = [positive(produce(role, config_for(role, now), candidate))
                                for role in role_names]
            return {"authorization": auth, "psbt_hex": psbt.hex()}

        positive(invoke("provision"))
        denied(direct("challenge"))
        req = request(1)
        denied(direct("fixture_cosign", req))
        for op in ("provision", "contain", "reset", "export_key", "sign_digest"):
            denied(exchange(exe, enrollment, state, anchor, client_key, op)[0])
        wrong_key = MLDSA65PrivateKey.generate()
        wrong_server = wrong_key.public_key().public_bytes_raw().hex()
        before = snapshot()
        denied(exchange(exe, enrollment, state, anchor, client_key, "challenge",
                        expected_server=wrong_server)[0])
        assert snapshot() == before
        denied(exchange(exe, enrollment, state, anchor, wrong_key, "challenge")[0])
        first, captured = exchange(exe, enrollment, state, anchor, client_key, "challenge")
        positive(first)
        denied(exchange(exe, enrollment, state, anchor, client_key, "challenge",
                        signature_override=captured)[0])
        denied(exchange(exe, enrollment, state, anchor, client_key, "challenge",
                        mutate=lambda b: b.replace(b"challenge", b"fixturexx"))[0])
        denied(exchange(exe, enrollment, state, anchor, client_key, "challenge", trailing=b"x")[0])
        denied(exchange(exe, enrollment, state, anchor, client_key, "challenge",
                        body_override=b'{"operation":"challenge","operation":"challenge","payload_json":""}')[0])
        print("IPC authentication, replay, mutation, trailing bytes, duplicate fields and administrative separation passed")
        candidate = {"receipt": req["authorization"]["receipt"],
                     "approvals": req["authorization"]["approvals"], "psbt_hex": req["psbt_hex"]}
        observed = int(candidate["receipt"]["issued_at_ms"])
        for role, field, value in [
            ("policy", "contained", True),
            ("policy", "intent", {**intent, "outputs": []}),
            ("policy", "policy", {**policy, "max_fee_sats": 0}),
            ("chain", "unspent", [{**unspent[0], "amount_sats": 120_001}, unspent[1]]),
            ("chain", "observed_at_ms", observed - 1),
            ("chain", "source", "live"),
            ("runtime", "verifier_sha256", "ff" * 32),
            ("runtime", "offline_fixture_only", False),
        ]:
            config = config_for(role, observed)
            config["local"][field] = value
            denied(produce(role, config, candidate))
        denied(produce("policy", config_for("policy", observed), candidate,
                       key_override=role_files["chain"][1]))
        bad_candidate = copy.deepcopy(candidate)
        bad_candidate["approvals"] = bad_candidate["approvals"][:1]
        denied(produce("policy", config_for("policy", observed), bad_candidate))
        bad_candidate = copy.deepcopy(candidate)
        bad_candidate["receipt"]["intent_commitment_sha256"] = "ff" * 32
        new_message = encode_presign_receipt(bad_candidate["receipt"])
        bad_candidate["approvals"] = [approval(i, new_message) for i in range(2)]
        denied(produce("policy", config_for("policy", observed), bad_candidate))
        print("independent fixture producers: wrong role, containment, local policy/intent, chain and runtime controls passed")
        config = config_for("policy", observed)
        envelope = source_envelope("policy", config, candidate)
        before = snapshot()
        changed = copy.deepcopy(envelope)
        changed["snapshot"]["local"]["contained"] = True
        denied(produce("policy", config, candidate, envelope=changed))
        changed = copy.deepcopy(envelope)
        changed["signature_hex"] = "00" * 3309
        denied(produce("policy", config, candidate, envelope=changed))
        wrong_source = source_envelope("policy", config, candidate,
                                       source_override=source_files["chain"])
        denied(produce("policy", config, candidate, envelope=wrong_source))
        denied(produce("chain", config_for("chain", observed), candidate, envelope=envelope))
        denied(produce("policy", config, candidate, envelope=envelope, pin_override="ff" * 32))
        changed = copy.deepcopy(config)
        changed["source_keys"]["policy"] = changed["enrollment"]["policy_key"]
        denied(produce("policy", changed, candidate, envelope=envelope))
        changed = copy.deepcopy(config)
        changed["source_keys"]["policy"] = source_pubs["chain"]
        denied(produce("policy", changed, candidate, envelope=envelope))
        denied(produce("policy", config, bad_candidate, envelope=envelope))
        changed = copy.deepcopy(envelope)
        changed["snapshot"]["observed_at_ms"] += 1
        denied(produce("policy", config, candidate, envelope=changed))
        # A genuinely signed snapshot one millisecond before the receipt
        # is invalid even though still within the generic source age limit.
        old = source_envelope("policy", config, candidate, observed_override=observed - 1)
        denied(produce("policy", config, candidate, envelope=old))
        assert snapshot() == before
        assert positive(produce("policy", config, candidate, envelope=envelope))["observed_at_ms"] == observed
        print("source signature, role, pin, receipt replay, timestamp and key separation controls passed")
        bad = copy.deepcopy(req)
        bad["authorization"]["approvals"][0]["signature_hex"] = "00" * 3309
        denied(invoke("fixture_cosign", bad))
        bad = copy.deepcopy(req)
        bad["authorization"]["evidence"][0]["approval"]["signature_hex"] = "00" * 3309
        denied(invoke("fixture_cosign", bad))
        bad = copy.deepcopy(req)
        changed = copy.deepcopy(ins)
        changed[0][2] = changed[0][2][:-1] + bytes([changed[0][2][-1] ^ 1])
        bad["psbt_hex"] = _assemble(glob, changed, outs).hex()
        denied(invoke("fixture_cosign", bad))
        denied(invoke("consume", req["authorization"]))
        # The legitimate request remains usable after custody-file denial.
        before_custody = snapshot()
        secret_path = custody_dir / "enforcer.key"
        secret_path.chmod(0o644)
        denied(invoke("fixture_cosign", req))
        secret_path.chmod(0o600)
        assert snapshot() == before_custody
        original_manifest = (custody_dir / "enrollment.json").read_bytes()
        (custody_dir / "enrollment.json").write_bytes(original_manifest + b" ")
        denied(invoke("fixture_cosign", req))
        (custody_dir / "enrollment.json").write_bytes(original_manifest)
        assert snapshot() == before_custody
        print("enrolled custody permission and manifest substitution denied")
        old_state = (state / "state.json").read_bytes()
        report = positive(invoke("fixture_cosign", req))
        current_state = (state / "state.json").read_bytes()
        (state / "state.json").write_bytes(old_state)
        denied(invoke("fixture_cosign", req))
        (state / "state.json").write_bytes(current_state)
        print("restored pre-release snapshot cannot re-release fixture signatures")
        verify_release_report(report)
        print("enrolled fixture release: both signatures independently verified; PSBT unchanged otherwise")
        denied(invoke("fixture_cosign", req))
        req2 = request(2)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: invoke("fixture_cosign", req2), range(8)))
        assert sum(r.returncode == 0 for r in results) == 1
        assert all(not r.stdout for r in results if r.returncode)
        denied(invoke("fixture_cosign", req2))

        # Authentic transport and all prior approvals, but one predicate
        # mutated at a time. A fresh positive control follows every batch.
        run_campaign(request=request, invoke=invoke, verify_release=verify_release,
                     snapshot=snapshot, glob=glob, ins=ins, outs=outs, report=report_path)

        req3 = request(3)
        before = snapshot()
        # Deterministic contention test, independent of process scheduling.
        with (anchor / "continuity.lock").open("r+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            denied(invoke("fixture_cosign", req3))
            assert snapshot() == before
        record(report_path, {"class": "held_anchor_lock", "expected": "deny_without_mutation",
                             "passed": True})
        # Kill a real server after receiving its nonce, before any request.
        aborted = exchange(exe, enrollment, state, anchor, client_key, "fixture_cosign", req3,
                           abort_after_challenge=True)[0]
        denied(aborted)
        assert snapshot() == before
        record(report_path, {"class": "process_death_before_authenticated_request",
                             "expected": "deny_without_mutation", "passed": True})
        verify_release(invoke("fixture_cosign", req3))

        # Test actual custody and transport predicates with fresh valid
        # authorizations. No real coins, no live-chain RPC and no fault
        # injection hooks in the Rust service.
        def reject_record(label, result, before, reason):
            denied(result)
            assert reason in result.stderr, (label, result.stderr)
            assert snapshot() == before, label
            record(report_path, {"class": label, "expected": "deny_without_mutation",
                                 "reason": reason, "passed": True})

        # A second, fully valid native custody enrollment under the same
        # configuration must not substitute for the enrolled key.
        alternate = root / "alternate-custody"
        alternate.mkdir(mode=0o700)
        second = positive(subprocess.run(
            [str(custody_exe), str(custody_config), str(alternate), "provision"],
            text=True, capture_output=True, timeout=20))
        assert second["domain_c_key_id"] != pins["domain_c_key_id"]
        req5 = request(5)
        before = snapshot()
        parked = root / "parked-custody"
        custody_dir.rename(parked)
        alternate.rename(custody_dir)
        try:
            reject_record("valid_alternate_custody_substitution",
                          invoke("fixture_cosign", req5), before, "custody_enrollment_mismatch")
        finally:
            custody_dir.rename(alternate)
            parked.rename(custody_dir)
        with (custody_dir / "custody.lock").open("r+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            reject_record("held_custody_lock", invoke("fixture_cosign", req5), before, "custody_busy")
        raw_config = custody_config.read_bytes()
        try:
            custody_config.write_bytes(raw_config + b" ")
            reject_record("custody_config_byte_substitution", invoke("fixture_cosign", req5),
                          before, "custody_binding_mismatch")
        finally:
            custody_config.write_bytes(raw_config)
        key_path = custody_dir / "enforcer.key"
        linked = custody_dir / "extra-link"
        try:
            linked.hardlink_to(key_path)
            reject_record("custody_hardlink", invoke("fixture_cosign", req5), before,
                          "insecure_custody_file")
        finally:
            linked.unlink(missing_ok=True)
        verify_release(invoke("fixture_cosign", req5))
        record(report_path, {"class": "custody_restoration_positive_control", "passed": True})

        # Bypass source producers in this deliberately privileged test:
        # all ephemeral reservation/evidence authorities sign a structurally
        # valid transaction with the enrolled operator and descriptor, but
        # outside the allowed synthetic outpoint profile. The independent
        # native boundary itself must reject at its outpoint gate.
        req6 = request(6)
        before = snapshot()
        other, other_glob, other_ins, other_outs, _, _, _ = signed_fixture(
            roles, False, operator_key)
        forged = copy.deepcopy(req6)
        receipt = forged["authorization"]["receipt"]
        for field in ("unsigned_txid", "sha_prevouts", "sha_amounts",
                      "sha_scriptpubkeys", "sha_sequences", "sha_outputs"):
            receipt[field] = other["receipt"][field]
        msg = encode_presign_receipt(receipt)
        forged["authorization"]["approvals"] = [approval(i, msg) for i in range(2)]
        observed = int(receipt["issued_at_ms"])
        forged["authorization"]["evidence"] = [
            {"role": role, "observed_at_ms": observed,
             "approval": approval(i, evidence_message(msg, role, observed))}
            for i, role in enumerate(role_names, 2)]
        forged["psbt_hex"] = _assemble(other_glob, other_ins, other_outs).hex()
        reject_record("fully_resigned_non_enrolled_synthetic_outpoints",
                      invoke("fixture_cosign", forged), before, "not_enrollment_synthetic_outpoint")
        verify_release(invoke("fixture_cosign", req6))
        record(report_path, {"class": "outpoint_profile_positive_control", "passed": True})

        # Test pre-bind server seed validation directly; a missing socket is
        # not sufficient evidence of the intended key-policy rejection.
        with tempfile.TemporaryDirectory(prefix="aipc-neg-") as endpoint:
            sock = Path(endpoint) / "sock"
            def startup(key_path):
                result = subprocess.run(
                    [exe, str(enrollment), str(state), "ipc-once", str(anchor),
                     str(sock), str(key_path)], capture_output=True, text=True, timeout=20)
                assert not sock.exists()
                return result
            wrong_seed = server_dir / "wrong.seed"
            positive(subprocess.run([exe, "--ipc-key-init", str(wrong_seed)],
                                    text=True, capture_output=True, timeout=20))
            before = snapshot()
            reject_record("ipc_valid_wrong_server_seed", startup(wrong_seed), before,
                          "ipc_server_key_mismatch")
            try:
                server_key_path.chmod(0o644)
                reject_record("ipc_insecure_seed_mode", startup(server_key_path), before,
                              "insecure_ipc_key")
            finally:
                server_key_path.chmod(0o600)

        # Client-side corruption happens AFTER successful server consumption.
        # No receipt refund on failed authentication or replay of a response.
        captured_frames = []
        req7 = request(7)
        before = snapshot()
        result, _ = exchange(exe, enrollment, state, anchor, client_key, "fixture_cosign", req7,
                             capture_frame=captured_frames,
                             response_mutator=lambda frame: frame[:-1] + bytes([frame[-1] ^ 1]))
        denied(result)
        assert result.stderr == "response_authentication_failed"
        assert len(captured_frames) == 1 and snapshot() != before
        durable = snapshot()
        denied(invoke("fixture_cosign", req7))
        assert snapshot() == durable
        record(report_path, {"class": "corrupted_response_nonce_burned", "passed": True})
        req8 = request(8)
        before = snapshot()
        result, _ = exchange(exe, enrollment, state, anchor, client_key, "fixture_cosign", req8,
                             response_mutator=lambda _: captured_frames[0])
        denied(result)
        assert result.stderr == "response_authentication_failed" and snapshot() != before
        durable = snapshot()
        denied(invoke("fixture_cosign", req8))
        assert snapshot() == durable
        record(report_path, {"class": "cross_session_response_replay_nonce_burned", "passed": True})
        verify_release(invoke("fixture_cosign", request(9)))
        record(report_path, {"class": "response_integrity_positive_control", "passed": True})

        req4 = request(4)
        # Synchronized release/containment race. Either linearization is
        # acceptable; never assume process completion order is lock order.
        before_contain = (state / "state.json").read_bytes()
        barrier = Barrier(9)
        def race(i):
            barrier.wait(timeout=10)
            return invoke("contain") if i == 8 else invoke("fixture_cosign", req4)
        with ThreadPoolExecutor(max_workers=9) as pool:
            results = list(pool.map(race, range(9)))
        winners = [r for r in results[:8] if r.returncode == 0]
        assert len(winners) <= 1
        for r in results[:8]:
            if r.returncode == 0:
                verify_release(r)
            else:
                denied(r)
        if results[8].returncode != 0:
            denied(results[8])
            positive(invoke("contain"))
        else:
            assert positive(results[8])["contained"] is True
        # Once containment is acknowledged, no further release is allowed.
        denied(invoke("fixture_cosign", req4))
        denied(invoke("challenge"))
        record(report_path, {"class": "containment_release_race", "release_winners": len(winners),
                             "initial_containment_succeeded": results[8].returncode == 0,
                             "post_containment_release_denied": True, "passed": True})
        denied(invoke("fixture_cosign", req3))
        after_contain = (state / "state.json").read_bytes()
        (state / "state.json").write_bytes(before_contain)
        denied(invoke("fixture_cosign", req4))
        (state / "state.json").write_bytes(after_contain)
        print("restored pre-containment snapshot cannot release fixture signatures")
        print("forgery, replay, concurrency, containment and disabled bypass controls passed")


if __name__ == "__main__":
    main()
