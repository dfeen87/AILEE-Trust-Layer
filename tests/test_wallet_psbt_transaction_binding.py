"""A-01: regression tests for versioned, signed PSBT request binding."""

import base64
from dataclasses import replace
import hashlib
import struct
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from ailee.domains.wallet_governance import psbt_adapter as adapter_module
from ailee.domains.wallet_governance.execution_governor import (
    IndependentExecutionGovernor, IntentVerificationOutcome, Phase5DenialReason,
)

from ailee.domains.wallet_governance import (
    IntentRecord, NetworkMode, PSBTGovernanceAdapter, PSBTValidationError,
    QuorumAuthenticatedIntent, WalletActionKind, WalletCandidateTx,
    psbt_request_id,
)


def _unsigned_tx(version=2, sequence=0xfffffffd, locktime=0):
    # Valid serialization shape; no spendable UTXO or real signature implied.
    return (
        struct.pack("<I", version) + b"\x01" + b"\x11" * 32
        + struct.pack("<I", 0) + b"\x00" + struct.pack("<I", sequence)
        + b"\x01" + struct.pack("<Q", 1000) + b"\x16\x00\x14"
        + b"\x22" * 20 + struct.pack("<I", locktime)
    )


def _psbt(raw):
    return base64.b64encode(
        b"psbt\xff\x01\x00" + bytes([len(raw)]) + raw + b"\x00\x00\x00"
    ).decode("ascii")


def _records(request_id):
    tx = WalletCandidateTx(
        request_id=request_id, network=NetworkMode.REGTEST,
        action_kind=WalletActionKind.SPEND, inputs=(), outputs=(),
        fee_sats=1, tx_vbytes=82, nonce=1, created_at_ms=1,
        policy_version_claimed=1, classical_pubkey_hex="",
        classical_signature_hex="",
    )
    intent = IntentRecord(
        request_id=request_id, expected_recipient_address="bcrt1fixture",
        expected_spend_sats=1000, max_fee_sats=1, owned_change_addresses=(),
    )
    auth = QuorumAuthenticatedIntent(
        intent_id="fixture", wallet_id="fixture", network=NetworkMode.REGTEST,
        action_kind=WalletActionKind.SPEND, issued_at_ms=1, expires_at_ms=2,
        intent=intent, signatures=(), policy_epoch=1,
    )
    return tx, auth


def _early_gate_adapter():
    # Exercise only the adapter's pre-RPC/pre-governor binding gate.
    # No successful authorization is simulated.
    adapter = object.__new__(PSBTGovernanceAdapter)
    adapter._max_psbt_base64_length = 100_000

    def stop():
        raise AssertionError("binding failures must not reach dependencies")

    adapter.check_runtime_dependencies = stop
    return adapter


def test_request_id_is_exact_nonwitness_txid():
    raw = _unsigned_tx()
    expected = hashlib.sha256(hashlib.sha256(raw).digest()).digest()[::-1].hex()
    assert psbt_request_id(_psbt(raw)) == "ailee-psbt/v1:" + expected


@pytest.mark.parametrize("mutation", [
    {"version": 1}, {"sequence": 0xffffffff}, {"locktime": 500},
])
def test_transaction_mutation_changes_binding_and_is_rejected(mutation):
    original = _psbt(_unsigned_tx())
    changed = _psbt(_unsigned_tx(**mutation))
    tx, auth = _records(psbt_request_id(original))
    assert psbt_request_id(changed) != tx.request_id
    adapter = _early_gate_adapter()
    result = adapter.authorize(tx, auth, changed, changed)
    assert result.accepted is False
    assert result.reason == "psbt_request_binding_mismatch"
    result = adapter.authorize(tx, auth, original, changed)
    assert result.accepted is False
    assert result.reason == "signed_psbt_request_binding_mismatch"


def test_legacy_and_mismatched_intent_ids_fail_closed():
    psbt = _psbt(_unsigned_tx())
    adapter = _early_gate_adapter()
    tx, auth = _records("legacy-request")
    assert adapter.authorize(tx, auth, psbt, psbt).reason == "psbt_request_binding_mismatch"
    tx, auth = _records(psbt_request_id(psbt))
    auth = replace(auth, intent=replace(auth.intent, request_id="other"))
    assert adapter.authorize(tx, auth, psbt, psbt).reason == "psbt_request_binding_mismatch"


@pytest.mark.parametrize("raw", [
    b"psbt\xff\x00",
    b"psbt\xff\x01\x00\x50",
    b"psbt\xff\xfd\x01\x00\x00",
])
def test_invalid_global_map_is_rejected(raw):
    with pytest.raises(PSBTValidationError):
        psbt_request_id(base64.b64encode(raw).decode("ascii"))


def test_duplicate_unsigned_transaction_key_rejected():
    raw = _unsigned_tx()
    entry = b"\x01\x00" + bytes([len(raw)]) + raw
    with pytest.raises(PSBTValidationError):
        psbt_request_id(base64.b64encode(b"psbt\xff" + entry + entry + b"\x00").decode("ascii"))

# A-02: isolate the time boundary with mocked RPC/crypto and the actual
# governor freshness predicate. These are not end-to-end authorization tests.

def _clock_boundary_fixture(monkeypatch, *, high_water_ms=0, explicit_time=True):
    psbt = _psbt(_unsigned_tx())
    tx, auth = _records(psbt_request_id(psbt))
    tx = replace(tx, created_at_ms=1_000)
    auth = replace(auth, issued_at_ms=1_000, expires_at_ms=2_000)
    state = SimpleNamespace(
        initialized=True, containment_active=False, integrity_compromised=False,
        policy_epoch=1, last_tx_nonce=0, rolling_spent_sats=0, state_seq=1,
    )
    policy = SimpleNamespace(
        require_pq_hybrid=True, require_hybrid_binding=True,
        require_explicit_eval_time=explicit_time, max_age_ms=1_000,
    )
    gov = SimpleNamespace(
        _lock=nullcontext(),
        _consumed_intent_ids=set(),
        _monotonic_eval_time_ms=high_water_ms,
        simulator=SimpleNamespace(
            _lock_context=nullcontext, policy=policy,
            ledger=SimpleNamespace(seen_request_ids=set(), last_nonce=0),
        ),
        status=lambda: SimpleNamespace(**vars(state)),
    )
    seen_times = []

    def evaluate(candidate, token, *, current_time_ms):
        seen_times.append(current_time_ms)
        outcome = IntentVerificationOutcome(
            verified=True, reason=Phase5DenialReason.NONE,
            trigger_containment=False, authenticated=True,
            intent_id=token.intent_id, issued_at_ms=token.issued_at_ms,
            expires_at_ms=token.expires_at_ms, intent=token.intent,
        )
        ok, reason = IndependentExecutionGovernor._evaluate_freshness_predicate(
            gov, candidate, outcome, current_time_ms
        )
        if ok:
            state.last_tx_nonce = candidate.nonce
            state.state_seq += 1
        return SimpleNamespace(execution_authorized=ok, reason=reason)

    gov.evaluate = evaluate
    adapter = object.__new__(PSBTGovernanceAdapter)
    adapter._max_psbt_base64_length = 100_000
    adapter._governor = gov
    adapter._verifier = SimpleNamespace(
        verify_unanimous=lambda **kw: SimpleNamespace(agreed=True, violations=())
    )
    adapter.check_runtime_dependencies = lambda: (True, ())
    adapter._assert_isolated_regtest_node = lambda: None
    adapter._reserve_domain_b = lambda *args: "fixture-receipt"
    adapter._validate_psbt_and_utxos = lambda *args: (tx.request_id.split(":")[-1], "00")
    monkeypatch.setattr(adapter_module, "compute_governed_signing_message",
                        lambda *args, **kwargs: b"fixture")
    return adapter, tx, auth, psbt, seen_times


def test_a02_caller_cannot_override_evaluation_time(monkeypatch):
    adapter, tx, auth, psbt, seen = _clock_boundary_fixture(monkeypatch)
    with pytest.raises(TypeError):
        adapter.authorize(tx, auth, psbt, psbt, current_time_ms=1_500)
    assert seen == []


@pytest.mark.parametrize("now_ms,high_water,accepted,reason", [
    (1_500, 0, True, None),
    (2_001, 0, False, Phase5DenialReason.INTENT_EXPIRED),
    (999, 0, False, Phase5DenialReason.INTENT_EXPIRED),
    (1_500, 1_501, False, Phase5DenialReason.TX_REPLAY_OR_STALE),
])
def test_a02_host_clock_drives_real_freshness_predicate(
    monkeypatch, now_ms, high_water, accepted, reason
):
    adapter, tx, auth, psbt, seen = _clock_boundary_fixture(
        monkeypatch, high_water_ms=high_water
    )
    monkeypatch.setattr(adapter_module.time, "time_ns", lambda: now_ms * 1_000_000)
    result = adapter.authorize(tx, auth, psbt, psbt)
    assert seen == [now_ms]
    assert result.accepted is accepted
    assert result.broadcast is False
    if reason is not None:
        assert result.reason == f"governor_rejected:{reason.value}"


def test_a02_rejects_policy_without_persisted_time_enforcement(monkeypatch):
    adapter, tx, auth, psbt, seen = _clock_boundary_fixture(
        monkeypatch, explicit_time=False
    )
    result = adapter.authorize(tx, auth, psbt, psbt)
    assert not result.accepted
    assert result.reason == "policy_requires_explicit_eval_time"
    assert seen == []


@pytest.mark.parametrize("bad_clock", [0, -1, None, True])
def test_a02_invalid_clock_denies_before_governor_commit(monkeypatch, bad_clock):
    adapter, tx, auth, psbt, seen = _clock_boundary_fixture(monkeypatch)
    monkeypatch.setattr(adapter_module.time, "time_ns", lambda: bad_clock)
    result = adapter.authorize(tx, auth, psbt, psbt)
    assert not result.accepted
    assert result.reason == "evaluation_clock_invalid"
    assert seen == []


def test_a02_unavailable_clock_denies_before_governor_commit(monkeypatch):
    adapter, tx, auth, psbt, seen = _clock_boundary_fixture(monkeypatch)

    def unavailable():
        raise OSError("fixture clock failure")

    monkeypatch.setattr(adapter_module.time, "time_ns", unavailable)
    result = adapter.authorize(tx, auth, psbt, psbt)
    assert not result.accepted
    assert result.reason == "evaluation_clock_unavailable"
    assert seen == []


def test_a02_clock_sample_occurs_after_verification(monkeypatch):
    adapter, tx, auth, psbt, seen = _clock_boundary_fixture(monkeypatch)
    clock = [1_500]

    def verify(**kw):
        clock[0] = 2_001
        return SimpleNamespace(agreed=True, violations=())

    adapter._verifier.verify_unanimous = verify
    monkeypatch.setattr(adapter_module.time, "time_ns", lambda: clock[0] * 1_000_000)
    result = adapter.authorize(tx, auth, psbt, psbt)
    assert seen == [2_001]
    assert not result.accepted
    assert result.reason == f"governor_rejected:{Phase5DenialReason.INTENT_EXPIRED.value}"

# A-03: check exact final bytes, including witness stripping for the txid.
def test_a03_finalized_evidence_binds_witness_and_unsigned_transaction():
    raw = _unsigned_tx()
    witnessed = raw[:4] + bytes((0, 1)) + raw[4:-4] + bytes((1, 1, 42)) + raw[-4:]
    txid, digest = adapter_module._finalized_tx_evidence(witnessed.hex())
    assert txid == psbt_request_id(_psbt(raw)).split(":")[-1]
    assert digest == hashlib.sha256(witnessed).hexdigest()
    changed = witnessed[:-5] + bytes((43,)) + witnessed[-4:]
    assert adapter_module._finalized_tx_evidence(changed.hex()) == (
        txid, hashlib.sha256(changed).hexdigest()
    )
    assert digest != hashlib.sha256(changed).hexdigest()


def test_a03_finalized_evidence_rejects_trailing_bytes():
    with pytest.raises(PSBTValidationError):
        adapter_module._finalized_tx_evidence((_unsigned_tx() + bytes((0,))).hex())

def _a03_candidate():
    from ailee.domains.wallet_governance import TxInputSpec, TxOutputSpec, ScriptType
    raw = _unsigned_tx()
    psbt = _psbt(raw)
    tx, auth = _records(psbt_request_id(psbt))
    address = "bcrt1qyg3zyg3zyg3zyg3zyg3zyg3zyg3zyg3zs4w3j0"
    tx = replace(tx, inputs=(TxInputSpec(
        txid="11" * 32, vout=0, amount_sats=1100,
        script_type=ScriptType.P2WSH, pubkey_hex="", address=address,
    ),), outputs=(TxOutputSpec(address=address, amount_sats=1000),),
        fee_sats=100)
    auth = replace(auth, intent=replace(
        auth.intent, expected_recipient_address=address, max_fee_sats=100
    ))
    witnessed = raw[:4] + bytes((0, 1)) + raw[4:-4] + bytes((1, 1, 42)) + raw[-4:]
    return tx, auth, psbt, witnessed


def test_a03_legacy_runtime_success_without_evidence_is_rejected(monkeypatch):
    from pathlib import Path
    from ailee.domains.wallet_governance import domain_separation_ipc as ipc

    tx, auth, psbt, raw = _a03_candidate()
    verifier = object.__new__(ipc.CrossRuntimeVerifier)
    verifier._rust_bin = Path("fake-rust")
    verifier._node_bin = "fake-node"
    verifier._node_script = Path(__file__)
    monkeypatch.setattr(ipc.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=0, stdout='{"ok": true, "violations": []}'
    ))
    result = verifier.verify_unanimous(
        tx=tx, auth_intent=auth, psbt_base64=psbt,
        signed_psbt_base64=psbt, raw_tx_hex=raw.hex(), require_psbt_evidence=True
    )
    assert result.python_ok
    assert not result.agreed
    assert not result.rust_ok and not result.node_ok
    assert "rust:missing_or_mismatched_artifact_evidence" in result.violations
    assert "node:missing_or_mismatched_artifact_evidence" in result.violations


def test_a03_real_runtimes_independently_reject_changed_final_transaction(monkeypatch):
    import json
    import os
    import shutil
    from ailee.domains.wallet_governance import domain_separation_ipc as ipc

    rust_bin = ipc.find_rust_verifier_binary()
    node_bin = shutil.which("node")
    node_script = ipc.find_node_daemon_script()
    if not (rust_bin and node_bin and node_script):
        if os.environ.get("AILEE_REQUIRE_PSBT_RUNTIMES") == "1":
            pytest.fail("Required Rust/Node PSBT runtime missing")
        pytest.skip("Rust/Node integration runtimes not installed")

    tx, auth, psbt, raw = _a03_candidate()
    verifier = object.__new__(ipc.CrossRuntimeVerifier)
    verifier._rust_bin = rust_bin
    verifier._node_bin = node_bin
    verifier._node_script = node_script
    run = ipc.subprocess.run
    captured = []

    def capture(args, **kwargs):
        captured.append((args, dict(kwargs)))
        return run(args, **kwargs)

    monkeypatch.setattr(ipc.subprocess, "run", capture)
    result = verifier.verify_unanimous(
        tx=tx, auth_intent=auth, psbt_base64=psbt,
        signed_psbt_base64=psbt, raw_tx_hex=raw.hex(), require_psbt_evidence=True
    )
    assert result.agreed, result.violations
    assert len(captured) == 2
    for args, kwargs in captured:
        request = json.loads(kwargs["input"])
        # Keep original PSBT and signed ID, change only finalized locktime.
        request["raw_tx_hex"] = (raw[:-4] + struct.pack("<I", 1)).hex()
        kwargs["input"] = json.dumps(request)
        response = run(args, **kwargs)
        body = json.loads(response.stdout)
        assert body["ok"] is False
        assert any("psbt_artifact_binding_failed" in v for v in body["violations"])

# A-04: independent reservation must precede any local commit.
def test_a04_domain_b_denial_blocks_governor(monkeypatch):
    adapter, tx, auth, psbt, seen = _clock_boundary_fixture(monkeypatch)
    monkeypatch.setattr(adapter_module.time, "time_ns", lambda: 1_500_000_000)

    def deny(*args):
        raise PSBTValidationError("domain_b_reservation_denied")

    adapter._reserve_domain_b = deny
    result = adapter.authorize(tx, auth, psbt, psbt)
    assert not result.accepted and not result.broadcast
    assert result.reason == "domain_b_reservation_denied"
    assert seen == []


def test_a04_success_reports_independent_receipt(monkeypatch):
    adapter, tx, auth, psbt, seen = _clock_boundary_fixture(monkeypatch)
    monkeypatch.setattr(adapter_module.time, "time_ns", lambda: 1_500_000_000)
    result = adapter.authorize(tx, auth, psbt, psbt)
    assert result.accepted and result.broadcast is False
    assert result.domain_b_receipt_sha256 == "fixture-receipt"
    assert seen == [1_500]


def test_a04_expiration_during_reservation_denies_local_commit(monkeypatch):
    adapter, tx, auth, psbt, seen = _clock_boundary_fixture(monkeypatch)
    clock = [1_500]

    def reserve(*args):
        clock[0] = 2_001
        return "fixture-receipt"

    adapter._reserve_domain_b = reserve
    monkeypatch.setattr(adapter_module.time, "time_ns", lambda: clock[0] * 1_000_000)
    result = adapter.authorize(tx, auth, psbt, psbt)
    assert not result.accepted
    assert result.reason == f"governor_rejected:{Phase5DenialReason.INTENT_EXPIRED.value}"
    assert seen == [2_001]

def test_a04_real_domain_b_pq_receipt_and_restart():
    import shutil
    import tempfile
    import time
    from pathlib import Path
    from ailee.domains.wallet_governance import (
        DomainBProcessHandle, compute_inputs_commitment_hex,
        compute_outputs_commitment_hex,
    )
    from ailee.domains.wallet_governance.pqc_hybrid import _find_pqc_openssl

    if not shutil.which("node") or _find_pqc_openssl() is None:
        pytest.skip("Real Domain B test requires Node.js and PQ-capable OpenSSL")

    tx, auth, psbt, raw = _a03_candidate()
    # This fixture tests the Domain B authorization ledger and actual PQ
    # receipt signatures, not consensus validity or the Domain A signature gate.
    with tempfile.TemporaryDirectory(prefix="ailee-b-") as tmp:
        root = Path(tmp)
        opts = dict(
            socket_path=root / "b.sock", state_dir=root / "state",
            wallet_id=auth.wallet_id, psbt_execution_only=True,
        )
        with DomainBProcessHandle.start(**opts) as domain_b:
            now = time.time_ns() // 1_000_000
            tx = replace(tx, created_at_ms=now)
            auth = replace(auth, issued_at_ms=now, expires_at_ms=now + 60_000,
                intent=replace(auth.intent, current_time_ms=now,
                    expected_inputs_digest=compute_inputs_commitment_hex(tx.inputs),
                    expected_outputs_digest=compute_outputs_commitment_hex(tx.outputs)))
            adapter = object.__new__(PSBTGovernanceAdapter)
            adapter._domain_b = domain_b
            pins = domain_b.registered_approvers()
            adapter._domain_b_approvers = {a.approver_id: a for a in pins}
            adapter._domain_b_min_quorum = 2
            digest = adapter._reserve_domain_b(tx, auth, psbt, psbt, raw.hex())
            assert len(digest) == 64
            assert domain_b.status()["last_nonce"] == tx.nonce
            assert domain_b.status()["psbt_execution_only"] is True
            with pytest.raises(PSBTValidationError, match="domain_b_reservation_denied"):
                adapter._reserve_domain_b(tx, auth, psbt, psbt, raw.hex())
            assert domain_b.set_containment(True)["ok"] is True
            assert domain_b.set_containment(False)["ok"] is False
        with DomainBProcessHandle.start(**opts) as reopened:
            assert reopened.status()["last_nonce"] == tx.nonce
            assert reopened.status()["containment_active"] is True
            assert reopened.registered_approvers() == pins

# A-05: the HTTP transport is simulated here, not a Bitcoin Core node.
@pytest.mark.parametrize("method", [
    "sendrawtransaction", "setnetworkactive", "stop", "walletprocesspsbt",
    "signrawtransactionwithwallet", "dumpprivkey", "getnewaddress",
    "GETBLOCKCHAININFO", "getblockchaininfo ", "unknown",
])
def test_a05_denies_methods_before_transport(monkeypatch, method):
    from ailee.domains.wallet_governance import BitcoinCoreRPCConfig, BitcoinCoreRPCClient, BitcoinCoreRPCError
    config = BitcoinCoreRPCConfig("http://127.0.0.1:18443", rpc_user="u", rpc_password="p")
    client = BitcoinCoreRPCClient(config)
    proxy = adapter_module._GuardedRPCProxy(lambda *a: pytest.fail("unexpected RPC"))
    monkeypatch.setattr(adapter_module.http.client, "HTTPConnection",
                        lambda *a, **k: pytest.fail("unexpected connection"))
    for call in (client, proxy):
        with pytest.raises(BitcoinCoreRPCError, match="rpc_method_not_allowed"):
            call(method)


@pytest.mark.parametrize("url", [
    "http://example.com:18443", "http://192.168.1.1", "http://127.0.0.1@evil.example",
    "http://user:pass@127.0.0.1", "http://127.0.0.1/wallet/demo",
    "http://127.0.0.1/?x=1", "http://127.0.0.1/#x", "http://127.0.0.1:0",
    "http://127.0.0.1:99999", "http://127.0.0.1\\evil",
])
def test_a05_rejects_unsafe_endpoints(url):
    from ailee.domains.wallet_governance import BitcoinCoreRPCConfig, BitcoinCoreRPCError
    with pytest.raises(BitcoinCoreRPCError):
        BitcoinCoreRPCConfig(url, rpc_user="u", rpc_password="p")


@pytest.mark.parametrize("method,params", [
    ("getblockchaininfo", (True,)), ("gettxout", ("11" * 32, True, True)),
    ("gettxout", ("11" * 32, 0, False)), ("finalizepsbt", ("abc=", False)),
    ("testmempoolaccept", (["00", "11"],)), ("testmempoolaccept", (["00"], 0)),
    ("decoderawtransaction", ("zz",)), ("decodepsbt", ("",)),
])
def test_a05_invalid_argument_shapes_are_rejected(method, params):
    from ailee.domains.wallet_governance import BitcoinCoreRPCError
    proxy = adapter_module._GuardedRPCProxy(lambda *a: pytest.fail("unexpected RPC"))
    with pytest.raises(BitcoinCoreRPCError, match="rpc_parameters_not_allowed"):
        proxy(method, *params)


@pytest.mark.parametrize("case,reason", [
    ("redirect", "rpc_http_status_rejected"),
    ("wrong_id", "rpc_response_id_mismatch"),
    ("duplicate", "rpc_malformed_json"),
    ("nan", "rpc_malformed_json"),
    ("remote_error", "rpc_remote_error"),
    ("oversize", "rpc_response_too_large"),
    ("missing_error", "rpc_invalid_response_envelope"),
    ("missing_result", "rpc_missing_result"),
])
def test_a05_response_validation(monkeypatch, case, reason):
    import json
    from ailee.domains.wallet_governance import BitcoinCoreRPCConfig, BitcoinCoreRPCClient, BitcoinCoreRPCError
    config = BitcoinCoreRPCConfig("http://localhost:18443", rpc_user="u",
                                  rpc_password="secret-test", max_response_bytes=1024)
    calls = []

    class Connection:
        def __init__(self, host, **kwargs):
            assert host == "127.0.0.1"
            calls.append("connect")

        def request(self, method, target, *, body, headers):
            assert method == "POST" and target == "/"
            assert headers["Authorization"].startswith("Basic ")
            self.req = json.loads(body)

        def getresponse(self):
            response = {"id": self.req["id"], "result": {}, "error": None}
            if case == "wrong_id":
                response["id"] = "different"
            elif case == "remote_error":
                response["error"] = {"message": "secret-test"}
            elif case == "missing_error":
                del response["error"]
            elif case == "missing_result":
                del response["result"]
            data = json.dumps(response).encode()
            if case == "duplicate":
                data = data[:-1] + b',"result":null}'
            elif case == "nan":
                data = data[:-1] + b',"x":NaN}'
            elif case == "oversize":
                data = b"x" * 1025
            return SimpleNamespace(status=302 if case == "redirect" else 200,
                                   read=lambda size: data[:size])

        def close(self):
            calls.append("close")

    monkeypatch.setattr(adapter_module.http.client, "HTTPConnection", Connection)
    with pytest.raises(BitcoinCoreRPCError, match=reason) as err:
        BitcoinCoreRPCClient(config)("getblockchaininfo")
    assert "secret-test" not in str(err.value)
    assert "secret-test" not in repr(config)
    assert calls == ["connect", "close"]


def test_a05_valid_response_and_unique_request_ids(monkeypatch):
    import json
    from decimal import Decimal
    from ailee.domains.wallet_governance import BitcoinCoreRPCConfig, BitcoinCoreRPCClient
    ids = []

    class Connection:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, method, target, *, body, headers):
            ids.append(json.loads(body)["id"])

        def getresponse(self):
            data = ('{"id":' + json.dumps(ids[-1]) +
                    ',"result":{"value":0.00000001},"error":null}').encode()
            return SimpleNamespace(status=200, read=lambda size: data[:size])

        def close(self):
            pass

    monkeypatch.setattr(adapter_module.http.client, "HTTPConnection", Connection)
    client = BitcoinCoreRPCClient(BitcoinCoreRPCConfig(
        "http://127.0.0.1:18443", rpc_user="u", rpc_password="p"))
    assert client("getblockchaininfo")["value"] == Decimal("0.00000001")
    assert client("getnetworkinfo")["value"] == Decimal("0.00000001")
    assert len(set(ids)) == 2

# A-06: complete map-envelope parsing, including nested lengths.
def _psbt_map_entry(key, value):
    return bytes((len(key),)) + key + bytes((len(value),)) + value


def _a06_malformed_psbts():
    raw = _unsigned_tx()
    prefix = b"psbt\xff" + _psbt_map_entry(b"\x00", raw)
    opaque = _psbt_map_entry(b"\x50", b"x")
    return [
        prefix + b"\x00",  # missing input/output maps
        prefix + b"\x00\x00",  # missing output map
        prefix + b"\x00\x00\x00\x00",  # extra map
        prefix + b"\x00" + opaque * 2 + b"\x00\x00",  # duplicate input
        prefix + b"\x00\x00" + opaque * 2 + b"\x00",  # duplicate output
        prefix + b"\x00\xfd\x00\x00\x00",  # noncanonical map terminator
        prefix + b"\x00\x01\x50\x05x",  # truncated value
        prefix + _psbt_map_entry(b"\xfb", b"\x02\x00\x00\x00") + b"\x00\x00\x00",
        prefix + _psbt_map_entry(b"\x02", b"\x02\x00\x00\x00") + b"\x00\x00\x00",
        prefix + b"\x00" + _psbt_map_entry(b"\x0e", bytes(32)) + b"\x00\x00",
        prefix + b"\x00\x00" + _psbt_map_entry(b"\x03", bytes(8)) + b"\x00",
        prefix + b"\x00" + _psbt_map_entry(b"\x01\x01", b"") + b"\x00\x00",
        prefix + b"\x00" + _psbt_map_entry(b"\x01", bytes(8) + b"\x01") + b"\x00\x00",
        prefix + b"\x00" + _psbt_map_entry(b"\x03", b"\x01") + b"\x00\x00",
        prefix + b"\x00" + _psbt_map_entry(b"\x08", b"\x01\x01") + b"\x00\x00",
        prefix + b"\x00" + _psbt_map_entry(b"\xfd\x50\x00", b"x") + b"\x00\x00",
    ]


@pytest.mark.parametrize("raw_psbt", _a06_malformed_psbts())
def test_a06_rejects_malformed_map_envelopes(raw_psbt):
    with pytest.raises(PSBTValidationError):
        psbt_request_id(base64.b64encode(raw_psbt).decode("ascii"))


def test_a06_allows_distinct_unknown_keys_and_empty_maps():
    raw = _unsigned_tx()
    prefix = b"psbt\xff" + _psbt_map_entry(b"\x00", raw) + b"\x00"
    entry = _psbt_map_entry(b"\x50", b"opaque")
    psbt = base64.b64encode(prefix + entry + b"\x00" + entry + b"\x00").decode("ascii")
    assert psbt_request_id(psbt) == psbt_request_id(_psbt(raw))


def test_a06_rejects_noncanonical_base64():
    with pytest.raises(PSBTValidationError):
        psbt_request_id(_psbt(_unsigned_tx()) + "=")


def test_a06_real_runtime_parser_matrix():
    import json
    import os
    import shutil
    import subprocess
    from ailee.domains.wallet_governance import domain_separation_ipc as ipc

    rust = ipc.find_rust_verifier_binary()
    node = shutil.which("node")
    script = ipc.find_node_daemon_script()
    if not (rust and node and script):
        if os.environ.get("AILEE_REQUIRE_PSBT_RUNTIMES") == "1":
            pytest.fail("Required Rust/Node parser runtime missing")
        pytest.skip("Rust/Node integration runtimes not installed")
    tx, auth, psbt, final = _a03_candidate()
    base = {
        "tx": ipc._tx_to_json(tx),
        "intent_envelope": {
            "intent_id": auth.intent_id, "wallet_id": auth.wallet_id,
            "issued_at_ms": auth.issued_at_ms, "expires_at_ms": auth.expires_at_ms,
            "policy_epoch": auth.policy_epoch, "intent": vars(auth.intent),
        },
        "raw_tx_hex": final.hex(),
        "require_psbt_evidence": True,
    }
    original = base64.b64decode(psbt)
    for args, rust_mode in [([str(rust), "--batch"], True),
                            ([node, str(script), "--verify-only", "--batch"], False)]:
        requests = []
        for malformed in [original, *_a06_malformed_psbts()]:
            request = dict(base)
            if rust_mode:
                request.update(psbt_hex=original.hex(), signed_psbt_hex=malformed.hex())
            else:
                request.update(psbt_base64=psbt,
                    signed_psbt_base64=base64.b64encode(malformed).decode("ascii"))
            requests.append(json.dumps(request))
        proc = subprocess.run(args, input="\n".join(requests) + "\n",
                              text=True, capture_output=True, timeout=45)
        assert proc.returncode == 0, proc.stderr
        responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        assert len(responses) == len(requests)
        assert responses[0]["ok"] is True, responses[0]
        for response in responses[1:]:
            assert response["ok"] is False, response
            assert any("psbt_artifact_binding_failed" in v for v in response["violations"])

def test_phase6_fuzz_generator_emits_complete_psbt_maps():
    from scripts.phase6_differential_fuzz import _encode_psbt_base64, _encode_raw_tx

    tx, _, _, _ = _a03_candidate()
    for outputs in (tx.outputs, tx.outputs + tx.outputs):
        encoded = _encode_psbt_base64(tx.inputs, outputs)
        unsigned = _encode_raw_tx(tx.inputs, outputs, segwit=False)
        expected = hashlib.sha256(hashlib.sha256(unsigned).digest()).digest()[::-1].hex()
        assert psbt_request_id(encoded) == "ailee-psbt/v1:" + expected
        # Removing a required output map must still fail closed.
        truncated = base64.b64encode(base64.b64decode(encoded)[:-1]).decode("ascii")
        with pytest.raises(PSBTValidationError):
            psbt_request_id(truncated)
