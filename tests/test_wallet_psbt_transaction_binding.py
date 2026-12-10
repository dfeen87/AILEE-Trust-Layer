"""A-01: regression tests for versioned, signed PSBT request binding."""

import base64
from dataclasses import replace
import hashlib
import struct

import pytest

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
