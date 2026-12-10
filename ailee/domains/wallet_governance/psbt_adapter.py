# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Hardened BIP-174 PSBT governance adapter for Bitcoin Core regtest.

Bridges external Bitcoin Core PSBT workflows to AILEE's Phase 5/6
post-quantum hybrid governance, cross-runtime verification (Python, Rust,
Node.js), continuity enforcement, and fail-closed containment.

Security boundaries:
- Restricted to network-disabled Bitcoin Core regtest environments.
- Never broadcasts transactions (`broadcast` is always False; broadcast RPCs blocked).
- Never accepts, generates, stores, or logs private keys.
- Requires authenticated, timeout-bounded Bitcoin Core RPC communication.
- Serializes authorization against policy transitions and governor state via
  the governor and simulator reentrant locks to prevent TOCTOU races.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import hashlib
import hmac
import http.client
import ipaddress
import json
import math
import secrets
from pathlib import Path
import time
from typing import Any, Callable, Dict, FrozenSet, Mapping, Optional, Protocol, Sequence, Tuple, Union
import urllib.parse

from ailee.domains.wallet_governance.contracts import (
    MAX_SATOSHIS,
    NetworkMode,
    ScriptType,
    WalletCandidateTx,
    is_simulated_test_address,
)
from ailee.domains.wallet_governance.domain_separation_ipc import (
    CrossRuntimeVerifier,
    DomainBProcessHandle,
    find_node_daemon_script,
    find_rust_verifier_binary,
)
from ailee.domains.wallet_governance.execution_governor import (
    IndependentExecutionGovernor,
    compute_governed_signing_message,
)
from ailee.domains.wallet_governance.trust_separation import (
    QuorumAuthenticatedIntent,
    RegisteredApprover,
    _verify_asymmetric_signature,
    is_pq_intent_algorithm,
    quorum_intent_commitment_bytes,
)

MAX_PSBT_BASE64_LENGTH = 100_000
DEFAULT_RPC_TIMEOUT_SECONDS = 5.0
MAX_RPC_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RPC_RESPONSE_BYTES = 2 * 1024 * 1024

# Only these exact methods and argument shapes are permitted.
ALLOWED_RPC_METHODS: FrozenSet[str] = frozenset({
    "getblockchaininfo", "getnetworkinfo", "getconnectioncount",
    "decodepsbt", "finalizepsbt", "decoderawtransaction",
    "gettxout", "testmempoolaccept",
})

# Retained for source compatibility only; enforcement uses the allowlist.
FORBIDDEN_RPC_METHODS: FrozenSet[str] = frozenset(
    {
        "sendrawtransaction",
        "submitpackage",
        "sendmsgtopeer",
        "sendall",
        "send",
        "sendtoaddress",
        "sendmany",
        "bumpfee",
        "psbtbumpfee",
    }
)

SCRIPT_TYPE_TO_BITCOIN_CORE: Dict[ScriptType, str] = {
    ScriptType.P2WSH: "witness_v0_scripthash",
    ScriptType.P2WPKH_UNEXPOSED: "witness_v0_keyhash",
}

DEFAULT_ALLOWED_INPUT_SCRIPT_TYPES: FrozenSet[ScriptType] = frozenset(
    {ScriptType.P2WSH}
)


class PSBTValidationError(ValueError):
    """Raised internally when a PSBT governance invariant fails."""

    def __init__(self, reason: str, violations: Sequence[str] = ()) -> None:
        super().__init__(reason)
        self.reason = reason
        self.violations = tuple(violations) if violations else (reason,)


class BitcoinCoreRPCError(RuntimeError):
    """Raised on Bitcoin Core RPC configuration, transport, or protocol errors."""


class BitcoinCoreRPCProtocol(Protocol):
    """Callable protocol for Bitcoin Core JSON-RPC invocation."""

    def __call__(self, method: str, *params: Any) -> Any:
        ...


def _require(ok: bool, reason: str, violations: Sequence[str] = ()) -> None:
    if not ok:
        raise PSBTValidationError(reason, violations)


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_hex_64(value: object) -> bool:
    if type(value) is not str or len(value) != 64:
        return False
    try:
        bytes.fromhex(value)
    except ValueError:
        return False
    return value == value.lower()


def _unsigned_psbt_txid(psbt: str) -> str:
    """Validate the v0 PSBT map envelope and hash its unsigned transaction.

    Unknown keys are opaque, as permitted by BIP-174; Bitcoin Core remains
    responsible for the semantics of PSBT fields and consensus validation.
    """
    _require(type(psbt) is str and 0 < len(psbt) <= MAX_PSBT_BASE64_LENGTH,
             "invalid_psbt_length_or_type")
    try:
        raw = base64.b64decode(psbt, validate=True)
    except (ValueError, TypeError) as exc:
        raise PSBTValidationError("invalid_psbt_base64") from exc
    _require(base64.b64encode(raw).decode("ascii") == psbt,
             "noncanonical_psbt_base64")
    _require(raw.startswith(b"psbt\xff"), "invalid_psbt_magic")

    def reader(data: bytes):
        pos = 0

        def read(n: int) -> bytes:
            nonlocal pos
            _require(0 <= n <= len(data) - pos, "truncated_psbt_structure")
            value = data[pos:pos + n]
            pos += n
            return value

        def compact() -> int:
            prefix = read(1)[0]
            if prefix < 253:
                return prefix
            width = {253: 2, 254: 4, 255: 8}[prefix]
            value = int.from_bytes(read(width), "little")
            _require(value >= {2: 253, 4: 65536, 8: 4294967296}[width],
                     "noncanonical_psbt_compact_size")
            return value

        return read, compact, lambda: pos == len(data)

    read, compact, at_end = reader(raw[5:])

    def read_map(kind: str):
        entries = {}
        prohibited = {"global": {2, 3, 4, 5, 6},
                      "input": {14, 15, 16, 17, 18},
                      "output": {3, 4}}[kind]
        singletons = {"global": {0, 251},
                      "input": {0, 1, 3, 4, 5, 7, 8, 9, 19, 23, 24},
                      "output": {0, 1, 5, 6}}[kind]
        while True:
            size = compact()
            if size == 0:
                return entries
            key = read(size)
            _require(key not in entries, "duplicate_psbt_map_key")
            _, key_type, key_end = reader(key)
            typ = key_type()
            _require(typ not in prohibited, "psbt_v2_field_forbidden")
            if typ in singletons:
                _require(key_end(), "invalid_psbt_singleton_key")
            value = read(compact())
            entries[key] = value
            if kind == "input" and typ == 1:
                read_utxo, compact_utxo, utxo_end = reader(value)
                amount = int.from_bytes(read_utxo(8), "little")
                _require(amount <= MAX_SATOSHIS, "invalid_psbt_witness_utxo_amount")
                read_utxo(compact_utxo())
                _require(utxo_end(), "trailing_psbt_witness_utxo_bytes")
            if kind == "input" and typ == 3:
                _require(len(value) == 4, "invalid_psbt_sighash_length")
            if kind == "input" and typ == 8:
                read_final, compact_final, final_end = reader(value)
                count = compact_final()
                _require(count <= len(value), "invalid_psbt_final_witness_count")
                for _ in range(count):
                    read_final(compact_final())
                _require(final_end(), "trailing_psbt_final_witness_bytes")

    globals_map = read_map("global")
    unsigned = globals_map.get(b"\x00")
    _require(globals_map.get(b"\xfb", bytes(4)) == bytes(4), "unsupported_psbt_version")
    _require(unsigned is not None and len(unsigned) >= 10,
             "missing_or_invalid_psbt_unsigned_tx")
    assert unsigned is not None
    _require(unsigned[4] != 0, "invalid_psbt_unsigned_tx_serialization")
    txid, _ = _finalized_tx_evidence(unsigned.hex())
    tx_read, tx_compact, _ = reader(unsigned)
    tx_read(4)
    inputs = tx_compact()
    for _ in range(inputs):
        tx_read(36)
        tx_read(tx_compact())
        tx_read(4)
    outputs = tx_compact()
    for _ in range(inputs):
        read_map("input")
    for _ in range(outputs):
        read_map("output")
    _require(at_end(), "trailing_psbt_bytes")
    return txid


def psbt_request_id(psbt: str) -> str:
    """Return the versioned request ID to sign in the candidate AND quorum intent.

    The ID binds the exact non-witness transaction serialization, including
    version, input sequence numbers, output scripts and locktime. It does not
    bind witness bytes or replace Bitcoin Core's consensus validation.
    """
    return "ailee-psbt/v1:" + _unsigned_psbt_txid(psbt)


def _finalized_tx_evidence(raw_hex: str) -> Tuple[str, str]:
    """Return display-order txid and SHA-256 of the complete finalized bytes.

    Native SegWit only: scriptSig must be empty. Witness data is parsed and
    removed for txid computation, but retained in the full artifact digest.
    Consensus/script verification is still performed by Bitcoin Core.
    """
    _require(type(raw_hex) is str and 0 < len(raw_hex) <= 2_000_000
             and len(raw_hex) % 2 == 0
             and all(c in "0123456789abcdefABCDEF" for c in raw_hex),
             "invalid_finalized_raw_hex")
    raw = bytes.fromhex(raw_hex)
    pos = 0

    def read(n: int) -> bytes:
        nonlocal pos
        _require(n <= len(raw) - pos, "truncated_finalized_transaction")
        value = raw[pos:pos + n]
        pos += n
        return value

    def compact_size() -> int:
        prefix = read(1)[0]
        if prefix < 253:
            return prefix
        width = {253: 2, 254: 4, 255: 8}[prefix]
        value = int.from_bytes(read(width), "little")
        _require(value >= {2: 253, 4: 65536, 8: 4294967296}[width],
                 "noncanonical_transaction_compact_size")
        return value

    version = read(4)
    has_witness = pos < len(raw) and raw[pos] == 0
    if has_witness:
        _require(read(2) == bytes((0, 1)), "invalid_witness_marker")
    body_start = pos
    inputs = compact_size()
    _require(0 < inputs <= len(raw) // 41, "invalid_transaction_input_count")
    for _ in range(inputs):
        read(36)
        _require(compact_size() == 0, "nonempty_native_segwit_scriptsig")
        read(4)
    outputs = compact_size()
    _require(0 < outputs <= len(raw) // 9, "invalid_transaction_output_count")
    for _ in range(outputs):
        read(8)
        read(compact_size())
    body_end = pos
    if has_witness:
        any_witness = False
        for _ in range(inputs):
            items = compact_size()
            _require(items <= len(raw) - pos, "invalid_witness_item_count")
            any_witness = any_witness or items > 0
            for _ in range(items):
                read(compact_size())
        _require(any_witness, "superfluous_witness_marker")
    locktime = read(4)
    _require(pos == len(raw), "trailing_finalized_transaction_bytes")
    stripped = version + raw[body_start:body_end] + locktime
    txid = hashlib.sha256(hashlib.sha256(stripped).digest()).digest()[::-1].hex()
    return txid, hashlib.sha256(raw).hexdigest()


def _read_host_time_ms() -> int:
    """Read the deployment host clock; never accept a request-supplied time."""
    try:
        now_ns = time.time_ns()
    except (OSError, OverflowError, ValueError) as exc:
        raise PSBTValidationError("evaluation_clock_unavailable") from exc
    _require(type(now_ns) is int and now_ns >= 1_000_000,
             "evaluation_clock_invalid")
    return now_ns // 1_000_000


def _sats(value: object) -> int:
    if isinstance(value, bool) or value is None:
        raise PSBTValidationError("invalid_satoshi_amount")
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise PSBTValidationError("invalid_satoshi_amount") from exc
    if not dec.is_finite():
        raise PSBTValidationError("invalid_satoshi_amount")
    scaled = dec * 100_000_000
    if scaled != int(scaled):
        raise PSBTValidationError("non_integer_satoshi_amount")
    amount = int(scaled)
    if amount < 0 or amount > MAX_SATOSHIS:
        raise PSBTValidationError("satoshi_amount_out_of_range")
    return amount


def _is_loopback_host(host: Optional[str]) -> bool:
    if not host or "%" in host:
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _rpc_target(url: str) -> Tuple[str, str, Optional[int], str]:
    # Numeric loopback addresses prevent DNS redirection. The conventional
    # localhost spelling is mapped directly to IPv4, without a DNS lookup.
    try:
        if type(url) is not str or not url or any(
            ord(c) <= 32 or ord(c) >= 127 for c in url
        ) or any(c in url for c in "\\?#"):
            raise ValueError
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname
        if host == "localhost":
            host = "127.0.0.1"
        if (parsed.scheme not in ("http", "https")
                or not _is_loopback_host(host)
                or parsed.username is not None or parsed.password is not None
                or parsed.query or parsed.fragment or parsed.path not in ("", "/")
                or parsed.port == 0):
            raise ValueError
        assert host is not None
        return parsed.scheme, host, parsed.port, "/"
    except (ValueError, TypeError):
        raise BitcoinCoreRPCError(
            "RPC endpoint must be a root HTTP(S) URL on numeric loopback or localhost"
        ) from None


def _rpc_text(value: object, max_len: int, *, hex_only: bool = False) -> bool:
    if type(value) is not str or not 0 < len(value) <= max_len:
        return False
    if hex_only:
        return len(value) % 2 == 0 and all(c in "0123456789abcdefABCDEF" for c in value)
    return all(c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=" for c in value)


def _validate_rpc_call(method: str, params: Tuple[Any, ...]) -> None:
    if type(method) is not str or method not in ALLOWED_RPC_METHODS:
        raise BitcoinCoreRPCError("rpc_method_not_allowed")
    if method in ("getblockchaininfo", "getnetworkinfo", "getconnectioncount"):
        valid = len(params) == 0
    elif method in ("decodepsbt", "finalizepsbt"):
        valid = len(params) == 1 and _rpc_text(params[0], MAX_PSBT_BASE64_LENGTH)
    elif method == "decoderawtransaction":
        valid = len(params) == 1 and _rpc_text(params[0], 2_000_000, hex_only=True)
    elif method == "gettxout":
        valid = (
            len(params) == 3 and _rpc_text(params[0], 64, hex_only=True)
            and len(params[0]) == 64 and type(params[1]) is int
            and 0 <= params[1] <= 0xffffffff and params[2] is True
        )
    else:  # testmempoolaccept: exactly one raw transaction, default fee policy
        valid = (
            len(params) == 1 and type(params[0]) is list and len(params[0]) == 1
            and _rpc_text(params[0][0], 2_000_000, hex_only=True)
        )
    if not valid:
        raise BitcoinCoreRPCError("rpc_parameters_not_allowed")


def _reject_duplicate_rpc_keys(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_rpc_constant(value: str) -> Any:
    raise ValueError("non-finite JSON constant")


@dataclass(frozen=True)
class BitcoinCoreRPCConfig:
    """Authenticated loopback-only Bitcoin Core RPC configuration."""

    url: str
    rpc_user: Optional[str] = field(default=None, repr=False)
    rpc_password: Optional[str] = field(default=None, repr=False)
    cookie_file: Optional[Path] = field(default=None, repr=False)
    timeout_seconds: float = DEFAULT_RPC_TIMEOUT_SECONDS
    max_response_bytes: int = DEFAULT_MAX_RPC_RESPONSE_BYTES
    allow_non_loopback: bool = False

    def __post_init__(self) -> None:
        if self.allow_non_loopback is not False:
            raise BitcoinCoreRPCError("non-loopback RPC is prohibited")
        _rpc_target(self.url)
        if (
            type(self.timeout_seconds) not in (int, float)
            or not math.isfinite(self.timeout_seconds)
            or not 0 < self.timeout_seconds <= MAX_RPC_TIMEOUT_SECONDS
        ):
            raise BitcoinCoreRPCError("invalid RPC timeout")
        if (not _is_strict_int(self.max_response_bytes)
                or not 1024 <= self.max_response_bytes <= DEFAULT_MAX_RPC_RESPONSE_BYTES):
            raise BitcoinCoreRPCError("invalid RPC response size limit")
        has_cookie = self.cookie_file is not None
        has_explicit = self.rpc_user is not None or self.rpc_password is not None
        if has_cookie == has_explicit:
            raise BitcoinCoreRPCError("configure exactly one RPC credential source")
        if has_cookie and not isinstance(self.cookie_file, (str, Path)):
            raise BitcoinCoreRPCError("invalid RPC cookie path")
        if has_explicit and (
            type(self.rpc_user) is not str or not self.rpc_user or ":" in self.rpc_user
            or type(self.rpc_password) is not str or not self.rpc_password
            or any(ord(c) < 32 or ord(c) == 127 for c in self.rpc_user + self.rpc_password)
        ):
            raise BitcoinCoreRPCError("invalid RPC credentials")


class BitcoinCoreRPCClient:
    """Direct, non-redirecting and non-proxying loopback Bitcoin Core RPC client."""

    def __init__(self, config: BitcoinCoreRPCConfig) -> None:
        if not isinstance(config, BitcoinCoreRPCConfig):
            raise TypeError("config must be a BitcoinCoreRPCConfig")
        self._config = config
        self._target = _rpc_target(config.url)

    def _auth_header(self) -> str:
        if self._config.cookie_file is not None:
            try:
                with Path(self._config.cookie_file).open("rb") as stream:
                    raw_cookie = stream.read(4097)
                if len(raw_cookie) > 4096:
                    raise ValueError
                creds = raw_cookie.rstrip(b"\r\n")
                user, sep, password = creds.partition(b":")
                if not sep or not user or not password or any(c < 32 or c == 127 for c in creds):
                    raise ValueError
            except (OSError, ValueError):
                raise BitcoinCoreRPCError("rpc_cookie_unavailable_or_invalid") from None
        else:
            creds = f"{self._config.rpc_user}:{self._config.rpc_password}".encode("utf-8")
        return "Basic " + base64.b64encode(creds).decode("ascii")

    def __call__(self, method: str, *params: Any) -> Any:
        _validate_rpc_call(method, params)
        request_id = "ailee-psbt-" + secrets.token_hex(16)
        payload = json.dumps({
            "jsonrpc": "1.0", "id": request_id,
            "method": method, "params": list(params),
        }, allow_nan=False).encode("utf-8")
        scheme, host, port, target = self._target
        connection_type = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        # HTTPSConnection uses the default certificate and hostname checks.
        # http.client neither honors proxy environment variables nor follows redirects.
        conn = connection_type(host, port=port, timeout=self._config.timeout_seconds)
        try:
            conn.request("POST", target, body=payload, headers={
                "Authorization": self._auth_header(),
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Connection": "close",
            })
            response = conn.getresponse()
            if response.status != 200:
                raise BitcoinCoreRPCError("rpc_http_status_rejected")
            raw_bytes = response.read(self._config.max_response_bytes + 1)
        except (OSError, http.client.HTTPException, ValueError):
            raise BitcoinCoreRPCError("rpc_transport_failed") from None
        finally:
            conn.close()
        if len(raw_bytes) > self._config.max_response_bytes:
            raise BitcoinCoreRPCError("rpc_response_too_large")
        try:
            body = json.loads(
                raw_bytes.decode("utf-8"), parse_float=Decimal,
                parse_constant=_reject_rpc_constant,
                object_pairs_hook=_reject_duplicate_rpc_keys,
            )
        except (ValueError, RecursionError):
            raise BitcoinCoreRPCError("rpc_malformed_json") from None
        if type(body) is not dict or body.get("id") != request_id:
            raise BitcoinCoreRPCError("rpc_response_id_mismatch")
        if body.get("jsonrpc", "1.0") != "1.0" or "error" not in body:
            raise BitcoinCoreRPCError("rpc_invalid_response_envelope")
        if body["error"] is not None:
            raise BitcoinCoreRPCError("rpc_remote_error")
        if "result" not in body:
            raise BitcoinCoreRPCError("rpc_missing_result")
        return body["result"]


class _GuardedRPCProxy:
    """Method/argument guard for trusted injected RPC implementations."""

    def __init__(self, rpc: BitcoinCoreRPCProtocol) -> None:
        self._rpc = rpc

    def __call__(self, method: str, *params: Any) -> Any:
        _validate_rpc_call(method, params)
        try:
            return self._rpc(method, *params)
        except Exception:
            raise BitcoinCoreRPCError("rpc_injected_transport_failed") from None


@dataclass(frozen=True)
class PSBTAuthorizationResult:
    """Fail-closed authorization result; never permits transaction broadcast."""

    accepted: bool
    broadcast: bool = False
    sha256: Optional[str] = None
    txid: Optional[str] = None
    policy_epoch: Optional[int] = None
    state_seq: Optional[int] = None
    domain_b_receipt_sha256: Optional[str] = None
    reason: Optional[str] = None
    violations: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.broadcast is not False:
            raise ValueError("PSBTAuthorizationResult.broadcast must always be False")

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "accepted": self.accepted,
            "broadcast": False,
        }
        if self.sha256 is not None:
            data["sha256"] = self.sha256
        if self.txid is not None:
            data["txid"] = self.txid
        if self.policy_epoch is not None:
            data["policy_epoch"] = self.policy_epoch
        if self.state_seq is not None:
            data["state_seq"] = self.state_seq
        if self.domain_b_receipt_sha256 is not None:
            data["domain_b_receipt_sha256"] = self.domain_b_receipt_sha256
        if self.reason is not None:
            data["reason"] = self.reason
        if self.violations:
            data["violations"] = list(self.violations)
        return data


class PSBTGovernanceAdapter:
    """Hardened BIP-174 PSBT adapter over AILEE Phase 5/6 wallet governance."""

    def __init__(
        self,
        governor: IndependentExecutionGovernor,
        rpc: Union[BitcoinCoreRPCConfig, BitcoinCoreRPCProtocol, Callable[..., Any]],
        *,
        domain_b: DomainBProcessHandle,
        domain_b_approvers: Sequence[RegisteredApprover],
        domain_b_min_quorum: int = 2,
        verifier: Optional[CrossRuntimeVerifier] = None,
        max_psbt_base64_length: int = MAX_PSBT_BASE64_LENGTH,
        allowed_input_script_types: FrozenSet[ScriptType] = DEFAULT_ALLOWED_INPUT_SCRIPT_TYPES,
    ) -> None:
        if not isinstance(governor, IndependentExecutionGovernor):
            raise TypeError("governor must be an IndependentExecutionGovernor")
        if not _is_strict_int(max_psbt_base64_length) or max_psbt_base64_length <= 0:
            raise ValueError("max_psbt_base64_length must be a positive integer")
        if not allowed_input_script_types:
            raise ValueError("allowed_input_script_types must be non-empty")
        for st in allowed_input_script_types:
            if st not in SCRIPT_TYPE_TO_BITCOIN_CORE:
                raise ValueError(f"Unsupported PSBT input script type: {st}")

        if not isinstance(domain_b, DomainBProcessHandle):
            raise TypeError("a dedicated DomainBProcessHandle is required")
        pinned = tuple(domain_b_approvers)
        if (not _is_strict_int(domain_b_min_quorum) or domain_b_min_quorum < 2
                or len(pinned) < domain_b_min_quorum
                or any(not isinstance(a, RegisteredApprover)
                       or not is_pq_intent_algorithm(a.algorithm) for a in pinned)
                or len({a.approver_id for a in pinned}) != len(pinned)
                or len({a.pubkey_hex for a in pinned}) != len(pinned)):
            raise ValueError("independently pinned distinct PQ Domain B quorum required")
        self._domain_b = domain_b
        self._domain_b_approvers = {a.approver_id: a for a in pinned}
        self._domain_b_min_quorum = domain_b_min_quorum

        self._governor = governor
        if isinstance(rpc, BitcoinCoreRPCConfig):
            self._rpc: BitcoinCoreRPCProtocol = BitcoinCoreRPCClient(rpc)
        elif callable(rpc):
            self._rpc = _GuardedRPCProxy(rpc)
        else:
            raise TypeError("rpc must be a BitcoinCoreRPCConfig or callable")

        self._verifier = verifier or CrossRuntimeVerifier()
        self._max_psbt_base64_length = max_psbt_base64_length
        self._allowed_input_script_types = frozenset(allowed_input_script_types)

    def _reserve_domain_b(
        self, tx: WalletCandidateTx, auth: QuorumAuthenticatedIntent,
        psbt: str, signed_psbt: str, raw_hex: str,
    ) -> str:
        """Verify a fresh, independently pinned PQ reservation receipt."""
        # Separate keys are required for the external intent and wallet signer.
        pins = {a.pubkey_hex for a in self._domain_b_approvers.values()}
        other_keys = {s.pubkey_hex.lower() for s in auth.signatures}
        other_keys.update(k.lower() for k in (tx.classical_pubkey_hex, tx.pq_pubkey_hex) if k)
        _require(not pins.intersection(other_keys), "domain_b_key_overlap")
        challenge = secrets.token_hex(32)
        txid, final_digest = _finalized_tx_evidence(raw_hex)
        intent_bytes = quorum_intent_commitment_bytes(
            intent_id=auth.intent_id, wallet_id=auth.wallet_id,
            network=auth.network, action_kind=auth.action_kind,
            issued_at_ms=auth.issued_at_ms, expires_at_ms=auth.expires_at_ms,
            intent=auth.intent, policy_epoch=auth.policy_epoch,
        )
        expected = {
            "wallet_id": auth.wallet_id,
            "intent_id": auth.intent_id,
            "request_id": tx.request_id,
            "policy_epoch": auth.policy_epoch,
            "nonce": tx.nonce,
            "challenge": challenge,
            "expires_at_ms": auth.expires_at_ms,
            "bitcoin_txid": txid,
            "finalized_sha256": final_digest,
            "tx_commitment_hex": tx.canonical_message_bytes().hex(),
            "intent_commitment_sha256": hashlib.sha256(intent_bytes).hexdigest(),
        }
        try:
            response = self._domain_b.reserve_psbt_execution(
                tx=tx, auth=auth, psbt=psbt, signed_psbt=signed_psbt,
                raw_tx_hex=raw_hex, challenge=challenge,
            )
        except Exception as exc:
            raise PSBTValidationError("domain_b_unavailable_or_ambiguous") from exc
        _require(type(response) is dict and response.get("ok") is True,
                 "domain_b_reservation_denied")
        receipt = response.get("receipt")
        # Compare canonical bytes, not Python equality (True == 1).
        commitment = json.dumps(
            ["ailee-psbt-domain-b-reservation/v1", expected],
            sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
        ).encode("ascii")
        actual = json.dumps(
            ["ailee-psbt-domain-b-reservation/v1", receipt],
            sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
        ).encode("ascii")
        _require(hmac.compare_digest(actual, commitment), "domain_b_receipt_mismatch")
        signatures = response.get("signatures")
        _require(type(signatures) is list and len(signatures) <= len(self._domain_b_approvers),
                 "invalid_domain_b_signatures")
        verified = set()
        for sig in signatures:
            _require(type(sig) is dict, "invalid_domain_b_signature")
            approver_id = sig.get("approver_id")
            _require(type(approver_id) is str and approver_id not in verified,
                     "duplicate_or_invalid_domain_b_approver")
            pin = self._domain_b_approvers.get(approver_id)
            _require(pin is not None and sig.get("algorithm") == pin.algorithm.value
                     and sig.get("pubkey_hex") == pin.pubkey_hex
                     and type(sig.get("signature_hex")) is str
                     and _verify_asymmetric_signature(
                         pin.algorithm, pin.pubkey_hex, commitment, sig["signature_hex"]
                     ), "invalid_domain_b_signature")
            verified.add(approver_id)
        _require(len(verified) >= self._domain_b_min_quorum, "domain_b_quorum_not_met")
        return hashlib.sha256(commitment).hexdigest()

    def check_runtime_dependencies(self) -> Tuple[bool, Tuple[str, ...]]:
        """Verify Rust and Node.js cross-runtime components are discoverable."""
        missing: list[str] = []
        rust_bin = getattr(self._verifier, "_rust_bin", None) or find_rust_verifier_binary()
        node_bin = getattr(self._verifier, "_node_bin", None)
        node_script = getattr(self._verifier, "_node_script", None) or find_node_daemon_script()
        if rust_bin is None or not Path(rust_bin).is_file():
            missing.append("rust:ailee_commitment_check_missing")
        if node_bin is None:
            missing.append("node:runtime_missing")
        if node_script is None or not Path(node_script).is_file():
            missing.append("node:domain_b_approver_daemon_missing")
        return (len(missing) == 0, tuple(missing))

    def _assert_isolated_regtest_node(self) -> None:
        chain_info = self._rpc("getblockchaininfo")
        _require(
            isinstance(chain_info, dict) and chain_info.get("chain") == "regtest",
            "node_not_regtest",
        )
        net_info = self._rpc("getnetworkinfo")
        _require(
            isinstance(net_info, dict) and net_info.get("networkactive") is False,
            "network_active_not_disabled",
        )
        conn_count = self._rpc("getconnectioncount")
        _require(
            _is_strict_int(conn_count) and conn_count == 0,
            "active_peer_connections_detected",
        )

    def _validate_psbt_envelope(self, psbt: object, label: str) -> None:
        _require(
            type(psbt) is str and 0 < len(psbt) <= self._max_psbt_base64_length,
            f"invalid_{label}_length_or_type",
        )
        assert isinstance(psbt, str)
        try:
            raw_psbt = base64.b64decode(psbt, validate=True)
        except Exception as exc:
            raise PSBTValidationError(f"invalid_{label}_base64") from exc
        _require(raw_psbt.startswith(b"psbt\xff"), f"invalid_{label}_magic")

    def _validate_psbt_and_utxos(
        self, tx: WalletCandidateTx, psbt: str, signed_psbt: str
    ) -> Tuple[str, str]:
        decoded_psbt = self._rpc("decodepsbt", psbt)
        _require(
            isinstance(decoded_psbt, dict) and isinstance(decoded_psbt.get("tx"), dict),
            "malformed_decodepsbt_response",
        )
        original_txid = decoded_psbt["tx"].get("txid")
        _require(_is_hex_64(original_txid), "invalid_psbt_txid")
        _require(original_txid == _unsigned_psbt_txid(psbt),
                 "rpc_unsigned_txid_mismatch")

        decoded_signed = self._rpc("decodepsbt", signed_psbt)
        _require(
            isinstance(decoded_signed, dict) and isinstance(decoded_signed.get("tx"), dict),
            "malformed_signed_decodepsbt_response",
        )
        _require(
            decoded_signed["tx"].get("txid") == original_txid,
            "signed_psbt_txid_mismatch",
        )

        final = self._rpc("finalizepsbt", signed_psbt)
        _require(isinstance(final, dict), "malformed_finalizepsbt_response")
        _require(final.get("complete") is True, "psbt_finalization_incomplete")
        raw_hex = final.get("hex")
        _require(type(raw_hex) is str and len(raw_hex) > 0, "missing_finalized_raw_hex")
        assert isinstance(raw_hex, str)
        try:
            bytes.fromhex(raw_hex)
        except ValueError as exc:
            raise PSBTValidationError("invalid_finalized_raw_hex") from exc

        decoded_raw = self._rpc("decoderawtransaction", raw_hex)
        _require(isinstance(decoded_raw, dict), "malformed_decoderawtransaction_response")
        _require(decoded_raw.get("txid") == original_txid, "finalized_txid_mismatch")
        _require(
            _is_strict_int(decoded_raw.get("vsize"))
            and decoded_raw["vsize"] == tx.tx_vbytes,
            "tx_vsize_mismatch",
        )

        vin = decoded_raw.get("vin")
        vout = decoded_raw.get("vout")
        _require(isinstance(vin, list) and len(vin) > 0, "invalid_decoded_vin")
        _require(isinstance(vout, list) and len(vout) > 0, "invalid_decoded_vout")
        _require(len(vin) == len(tx.inputs), "input_count_mismatch")
        _require(len(vout) == len(tx.outputs), "output_count_mismatch")

        decoded_inputs = []
        for entry in vin:
            _require(isinstance(entry, dict), "malformed_vin_entry")
            _require(
                _is_hex_64(entry.get("txid")) and _is_strict_int(entry.get("vout")),
                "malformed_vin_outpoint",
            )
            decoded_inputs.append((entry["txid"], entry["vout"]))
        expected_inputs = [(i.txid, i.vout) for i in tx.inputs]
        _require(decoded_inputs == expected_inputs, "input_outpoints_mismatch")
        _require(len(set(expected_inputs)) == len(expected_inputs), "duplicate_input_outpoint")

        for inp in tx.inputs:
            _require(
                inp.script_type in self._allowed_input_script_types,
                "disallowed_input_script_type",
            )
            _require(is_simulated_test_address(inp.address), "non_regtest_input_address")
            utxo = self._rpc("gettxout", inp.txid, inp.vout, True)
            _require(isinstance(utxo, dict), "missing_or_spent_utxo")
            _require(_sats(utxo.get("value")) == inp.amount_sats, "utxo_amount_mismatch")
            spk = utxo.get("scriptPubKey")
            _require(isinstance(spk, dict), "malformed_utxo_script_pubkey")
            expected_spk_type = SCRIPT_TYPE_TO_BITCOIN_CORE[inp.script_type]
            _require(spk.get("type") == expected_spk_type, "utxo_script_type_mismatch")
            _require(spk.get("address") == inp.address, "utxo_address_mismatch")

        decoded_outputs = []
        for entry in vout:
            _require(isinstance(entry, dict), "malformed_vout_entry")
            spk = entry.get("scriptPubKey")
            _require(isinstance(spk, dict), "malformed_vout_script_pubkey")
            addr = spk.get("address")
            _require(is_simulated_test_address(addr), "non_regtest_output_address")
            decoded_outputs.append((addr, _sats(entry.get("value"))))
        expected_outputs = [(o.address, o.amount_sats) for o in tx.outputs]
        _require(decoded_outputs == expected_outputs, "outputs_mismatch")

        total_in = sum(i.amount_sats for i in tx.inputs)
        total_out = sum(o.amount_sats for o in tx.outputs)
        _require(
            _is_strict_int(tx.fee_sats)
            and tx.fee_sats > 0
            and total_in - total_out == tx.fee_sats,
            "fee_or_value_conservation_mismatch",
        )

        mempool_res = self._rpc("testmempoolaccept", [raw_hex])
        _require(
            isinstance(mempool_res, list)
            and len(mempool_res) == 1
            and isinstance(mempool_res[0], dict),
            "malformed_testmempoolaccept_response",
        )
        entry = mempool_res[0]
        _require(entry.get("allowed") is True, "mempool_accept_rejected")
        _require(entry.get("txid") == original_txid, "mempool_accept_txid_mismatch")
        fees = entry.get("fees")
        _require(isinstance(fees, dict), "malformed_mempool_fees")
        _require(_sats(fees.get("base")) == tx.fee_sats, "mempool_fee_mismatch")

        return str(original_txid), raw_hex

    def authorize(
        self,
        tx: WalletCandidateTx,
        auth: QuorumAuthenticatedIntent,
        psbt: str,
        signed_psbt: str,
    ) -> PSBTAuthorizationResult:
        """Authorize without broadcast, using only the deployment host clock.

        The host OS and process are trusted for time acquisition. The hardened
        governor enforces expiry, age and its persisted time high-water mark.
        """
        try:
            _require(isinstance(tx, WalletCandidateTx), "invalid_tx_type")
            _require(isinstance(auth, QuorumAuthenticatedIntent), "invalid_auth_type")
            _require(tx.network == NetworkMode.REGTEST, "mainnet_or_non_regtest_forbidden")

            self._validate_psbt_envelope(psbt, "psbt")
            self._validate_psbt_envelope(signed_psbt, "signed_psbt")

            # Both request IDs are already covered by existing authenticated
            # intent / hybrid signing commitments in Python, Rust and Node.
            # Do not allow an unbound legacy request ID at this adapter boundary.
            bound_request_id = psbt_request_id(psbt)
            _require(tx.request_id == bound_request_id
                     and auth.intent.request_id == bound_request_id,
                     "psbt_request_binding_mismatch")
            _require(psbt_request_id(signed_psbt) == bound_request_id,
                     "signed_psbt_request_binding_mismatch")

            deps_ok, missing_deps = self.check_runtime_dependencies()
            _require(deps_ok, "missing_verification_dependencies", missing_deps)

            with self._governor._lock, self._governor.simulator._lock_context():
                self._assert_isolated_regtest_node()
                original_txid, raw_hex = self._validate_psbt_and_utxos(
                    tx, psbt, signed_psbt
                )

                state = self._governor.status()
                policy = self._governor.simulator.policy
                _require(state.initialized is True, "governor_not_initialized")
                _require(state.containment_active is False, "containment_active")
                _require(state.integrity_compromised is False, "integrity_compromised")
                _require(bool(policy.require_pq_hybrid), "policy_requires_pq_hybrid")
                _require(bool(policy.require_hybrid_binding), "policy_requires_hybrid_binding")
                _require(policy.require_explicit_eval_time is True,
                         "policy_requires_explicit_eval_time")
                _require(
                    tx.policy_version_claimed == state.policy_epoch
                    and auth.policy_epoch == state.policy_epoch,
                    "policy_epoch_mismatch",
                )
                _require(tx.nonce > state.last_tx_nonce, "stale_or_replayed_nonce")

                msg = compute_governed_signing_message(
                    tx,
                    auth,
                    policy_epoch=state.policy_epoch,
                    require_hybrid_binding=True,
                )
                agreement = self._verifier.verify_unanimous(
                    tx=tx,
                    auth_intent=auth,
                    signing_message=msg,
                    raw_tx_hex=raw_hex,
                    psbt_base64=psbt,
                    signed_psbt_base64=signed_psbt,
                    require_psbt_evidence=True,
                    policy=policy,
                    prev_nonce=state.last_tx_nonce,
                    rolling_spent_sats=state.rolling_spent_sats,
                )
                _require(
                    agreement.agreed is True,
                    "cross_runtime_disagreement",
                    agreement.violations,
                )

                # Re-verify governor state and Bitcoin Core isolation before commit.
                _require(
                    hmac.compare_digest(
                        json.dumps(self._governor.status().__dict__, default=str, sort_keys=True),
                        json.dumps(state.__dict__, default=str, sort_keys=True),
                    ),
                    "concurrent_state_mutation_detected",
                )
                self._assert_isolated_regtest_node()

                # Check clock availability before consuming the independent
                # reservation; resample after Domain B before local commit.
                _read_host_time_ms()
                receipt_digest = self._reserve_domain_b(tx, auth, psbt, signed_psbt, raw_hex)
                eval_time_ms = _read_host_time_ms()
                decision = self._governor.evaluate(
                    tx, auth, current_time_ms=eval_time_ms
                )
                _require(
                    decision.execution_authorized is True,
                    f"governor_rejected:{decision.reason.value}",
                    (decision.reason.value,),
                )

                after_state = self._governor.status()
                _require(
                    after_state.last_tx_nonce == tx.nonce
                    and after_state.policy_epoch == state.policy_epoch
                    and after_state.state_seq > state.state_seq,
                    "post_evaluation_state_inconsistency",
                )

                artifact = hashlib.sha256(bytes.fromhex(raw_hex)).hexdigest()
                return PSBTAuthorizationResult(
                    accepted=True,
                    broadcast=False,
                    sha256=artifact,
                    txid=original_txid,
                    policy_epoch=state.policy_epoch,
                    state_seq=after_state.state_seq,
                    domain_b_receipt_sha256=receipt_digest,
                )

        except PSBTValidationError as exc:
            return PSBTAuthorizationResult(
                accepted=False,
                broadcast=False,
                reason=exc.reason,
                violations=exc.violations,
            )
        except BitcoinCoreRPCError as exc:
            return PSBTAuthorizationResult(
                accepted=False,
                broadcast=False,
                reason="rpc_error",
                violations=(str(exc),),
            )
        except Exception as exc:
            return PSBTAuthorizationResult(
                accepted=False,
                broadcast=False,
                reason="internal_validation_error",
                violations=(type(exc).__name__,),
            )
