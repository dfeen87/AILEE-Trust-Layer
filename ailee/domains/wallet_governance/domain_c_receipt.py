"""Canonical public-data codec for Domain C pre-signing receipts.

Encoding is not authorization, signature verification, or proof of policy.
"""
import hashlib
import struct

RECEIPT_DOMAIN = b"ailee-btc-presign-reservation/v1\x00"
REGTEST_GENESIS = "0f9188f13cb7b2c71f2a335e3a4fc328bf5beb436012afca590b1a11466e2206"
HASH_FIELDS = (
    "descriptor_sha256",
    "operational_tapleaf_hash",
    "domain_c_key_id",
    "unsigned_txid",
    "sha_prevouts",
    "sha_amounts",
    "sha_scriptpubkeys",
    "sha_sequences",
    "sha_outputs",
    "intent_commitment_sha256",
    "policy_commitment_sha256",
)
INTEGER_FIELDS = ("policy_epoch", "reservation_nonce", "issued_at_ms", "expires_at_ms")
RECEIPT_FIELDS = (
    "schema_version", "network_genesis_hash", "wallet_id", *HASH_FIELDS,
    *INTEGER_FIELDS, "domain_c_challenge", "sighash_type",
)


class DomainCReceiptError(ValueError):
    """Invalid or unsupported pre-signing receipt."""


def _hex32(value):
    if (type(value) is not str or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise DomainCReceiptError("invalid lowercase 32-byte hex field")
    return bytes.fromhex(value)


def _u64(value):
    if (type(value) is not str or not 1 <= len(value) <= 20
            or value[0] == "0" or any(c not in "0123456789" for c in value)):
        raise DomainCReceiptError("expected positive canonical u64 decimal string")
    n = int(value)
    if not 1 <= n <= 2**64 - 1:
        raise DomainCReceiptError("u64 out of range")
    return n


def encode_presign_receipt(payload: dict) -> bytes:
    """Encode exactly the v1 schema; no caller-supplied signature is accepted."""
    if type(payload) is not dict or set(payload) != set(RECEIPT_FIELDS):
        raise DomainCReceiptError("invalid receipt fields")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise DomainCReceiptError("unsupported schema version")
    if payload["network_genesis_hash"] != REGTEST_GENESIS:
        raise DomainCReceiptError("unsupported network")
    if type(payload["sighash_type"]) is not int or payload["sighash_type"] != 0:
        raise DomainCReceiptError("unsupported sighash")
    wallet = payload["wallet_id"]
    if (type(wallet) is not str or not 1 <= len(wallet) <= 64
            or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in wallet)):
        raise DomainCReceiptError("invalid wallet identifier")
    wallet_bytes = wallet.encode("ascii")
    integers = tuple(_u64(payload[k]) for k in INTEGER_FIELDS)
    if integers[3] <= integers[2]:
        raise DomainCReceiptError("invalid receipt time interval")
    return b"".join((
        RECEIPT_DOMAIN, b"\x01", _hex32(payload["network_genesis_hash"]),
        struct.pack(">H", len(wallet_bytes)), wallet_bytes,
        *(_hex32(payload[k]) for k in HASH_FIELDS),
        struct.pack(">QQQQ", *integers),
        _hex32(payload["domain_c_challenge"]), b"\x00",
    ))


def presign_receipt_sha256(payload: dict) -> str:
    """Audit identifier only; sign the full encoded bytes, not this digest."""
    return hashlib.sha256(encode_presign_receipt(payload)).hexdigest()
