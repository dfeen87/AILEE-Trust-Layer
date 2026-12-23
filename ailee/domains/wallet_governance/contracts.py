# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Immutable data contracts for experimental geometric Bitcoin wallet governance.

Simulated regtest/testnet operations only. Mainnet addresses and real private
keys are unconditionally rejected. No production signing authority is granted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

WALLET_POLICY_ID = "ailee/wallet-governance/experimental/v1"
MAX_SATOSHIS = 2_100_000_000_000_000  # 21M BTC in satoshis
MAX_AGE_MS = 3_600_000  # 1 hour max freshness window
TICKS_PER_UNIT = 10_000

MAINNET_PREFIXES = ("1", "3", "bc1")
SIMULATED_TEST_PREFIXES = ("tb1", "bcrt1", "m", "n", "2")


class NetworkMode(str, Enum):
    REGTEST = "REGTEST"
    TESTNET = "TESTNET"


class ScriptType(str, Enum):
    P2PK = "P2PK"
    P2PKH_UNEXPOSED = "P2PKH_UNEXPOSED"
    P2PKH_REUSED = "P2PKH_REUSED"
    P2WPKH_UNEXPOSED = "P2WPKH_UNEXPOSED"
    P2WPKH_REUSED = "P2WPKH_REUSED"
    P2WSH = "P2WSH"
    P2TR_KEY_PATH = "P2TR_KEY_PATH"
    P2TR_SCRIPT_ONLY = "P2TR_SCRIPT_ONLY"
    BIP360_P2MR_SIMULATED = "BIP360_P2MR_SIMULATED"
    HYBRID_PQ_MULTISIG_SIMULATED = "HYBRID_PQ_MULTISIG_SIMULATED"


QUANTUM_EXPOSED_SCRIPTS = frozenset(
    {
        ScriptType.P2PK,
        ScriptType.P2PKH_REUSED,
        ScriptType.P2WPKH_REUSED,
        ScriptType.P2TR_KEY_PATH,
    }
)


class WalletActionKind(str, Enum):
    SPEND = "SPEND"
    CONSOLIDATE = "CONSOLIDATE"
    RBF_FEE_BUMP = "RBF_FEE_BUMP"
    MIGRATE_TO_PQ = "MIGRATE_TO_PQ"
    KEY_ROTATION = "KEY_ROTATION"


class FeatureProvenance(str, Enum):
    VERIFIED_LAYER1_CRYPTO = "VERIFIED_LAYER1_CRYPTO"
    VERIFIED_LAYER2_LEDGER = "VERIFIED_LAYER2_LEDGER"
    VERIFIED_LOCAL_ENCLAVE = "VERIFIED_LOCAL_ENCLAVE"
    UNTRUSTED_CANDIDATE = "UNTRUSTED_CANDIDATE"


class WalletExecutionOutcome(str, Enum):
    AUTHORIZED_SIMULATION = "AUTHORIZED_SIMULATION"
    REJECTED_CRYPTO = "REJECTED_CRYPTO"
    REJECTED_POLICY = "REJECTED_POLICY"
    REJECTED_GEOMETRIC = "REJECTED_GEOMETRIC"
    CONTAINED = "CONTAINED"
    INVALID_REQUEST = "INVALID_REQUEST"


class WalletDenialReason(str, Enum):
    NONE = "NONE"
    MAINNET_FORBIDDEN = "MAINNET_FORBIDDEN"
    INVALID_AMOUNT_OR_FEE = "INVALID_AMOUNT_OR_FEE"
    VALUE_CONSERVATION_VIOLATION = "VALUE_CONSERVATION_VIOLATION"
    INVALID_CLASSICAL_SIGNATURE = "INVALID_CLASSICAL_SIGNATURE"
    INVALID_PQ_SIGNATURE = "INVALID_PQ_SIGNATURE"
    UNENROLLED_SIGNING_KEY = "UNENROLLED_SIGNING_KEY"
    COMMITMENT_MISMATCH = "COMMITMENT_MISMATCH"
    INTENT_MISMATCH = "INTENT_MISMATCH"
    AUTHORITY_OR_VELOCITY_EXCEEDED = "AUTHORITY_OR_VELOCITY_EXCEEDED"
    UNSAFE_ADDRESS_REUSE = "UNSAFE_ADDRESS_REUSE"
    QUANTUM_EXPOSED_SCRIPT_FORBIDDEN = "QUANTUM_EXPOSED_SCRIPT_FORBIDDEN"
    REPLAY_OR_STALE_STATE = "REPLAY_OR_STALE_STATE"
    DOWNGRADE_ATTEMPT = "DOWNGRADE_ATTEMPT"
    ENVIRONMENT_COMPROMISED = "ENVIRONMENT_COMPROMISED"
    GEOMETRIC_WINDOW_OUTSIDE = "GEOMETRIC_WINDOW_OUTSIDE"
    CONTAINMENT_ACTIVE = "CONTAINMENT_ACTIVE"
    MALFORMED_CANDIDATE = "MALFORMED_CANDIDATE"


def is_simulated_test_address(address: object) -> bool:
    if type(address) is not str or len(address) < 8 or len(address) > 128:
        return False
    lower = address.lower()
    if lower.startswith(MAINNET_PREFIXES):
        return False
    return address.startswith(SIMULATED_TEST_PREFIXES)


def canonical_fingerprint(domain: str, payload: object) -> str:
    encoded = json.dumps(
        [domain, payload],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class TxInputSpec:
    txid: str
    vout: int
    amount_sats: int
    script_type: ScriptType
    pubkey_hex: str
    address: str
    already_exposed_on_chain: bool = False


@dataclass(frozen=True)
class TxOutputSpec:
    address: str
    amount_sats: int
    is_change: bool = False
    script_type: ScriptType = ScriptType.P2WPKH_UNEXPOSED


@dataclass(frozen=True)
class WalletCandidateTx:
    """Candidate transaction proposal x ~ G; carries NO execution authority."""

    request_id: str
    network: NetworkMode
    action_kind: WalletActionKind
    inputs: Tuple[TxInputSpec, ...]
    outputs: Tuple[TxOutputSpec, ...]
    fee_sats: int
    tx_vbytes: int
    nonce: int
    created_at_ms: int
    policy_version_claimed: int
    classical_pubkey_hex: str
    classical_signature_hex: str
    pq_algorithm: Optional[str] = None
    pq_pubkey_hex: Optional[str] = None
    pq_signature_hex: Optional[str] = None
    untrusted_metadata: Tuple[Tuple[str, str], ...] = ()

    def canonical_message_bytes(self) -> bytes:
        """Canonical transaction commitment independent of signatures and untrusted metadata."""
        payload = {
            "network": self.network.value,
            "action_kind": self.action_kind.value,
            "request_id": self.request_id,
            "nonce": self.nonce,
            "created_at_ms": self.created_at_ms,
            "policy_version_claimed": self.policy_version_claimed,
            "fee_sats": self.fee_sats,
            "tx_vbytes": self.tx_vbytes,
            "inputs": [
                {
                    "txid": inp.txid,
                    "vout": inp.vout,
                    "amount_sats": inp.amount_sats,
                    "script_type": inp.script_type.value,
                    "address": inp.address,
                }
                for inp in self.inputs
            ],
            "outputs": [
                {
                    "address": out.address,
                    "amount_sats": out.amount_sats,
                    "is_change": out.is_change,
                    "script_type": out.script_type.value,
                }
                for out in self.outputs
            ],
        }
        encoded = json.dumps(
            ["ailee-btc-tx-commitment/v1", payload],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
        return hashlib.sha256(hashlib.sha256(encoded).digest()).digest()


def compute_inputs_commitment_hex(inputs: Sequence[TxInputSpec]) -> str:
    """Compute canonical SHA-256 commitment over all UTXO inputs."""
    payload = [
        {
            "txid": inp.txid.strip().lower(),
            "vout": inp.vout,
            "amount_sats": inp.amount_sats,
            "script_type": inp.script_type.value,
            "pubkey_hex": inp.pubkey_hex.strip().lower(),
            "address": inp.address,
            "already_exposed_on_chain": inp.already_exposed_on_chain,
        }
        for inp in inputs
    ]
    encoded = json.dumps(
        ["ailee-btc-tx-inputs/v1", payload],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def compute_outputs_commitment_hex(outputs: Sequence[TxOutputSpec]) -> str:
    """Compute canonical SHA-256 commitment over all transaction outputs."""
    payload = [
        {
            "address": out.address,
            "amount_sats": out.amount_sats,
            "is_change": out.is_change,
            "script_type": out.script_type.value,
        }
        for out in outputs
    ]
    encoded = json.dumps(
        ["ailee-btc-tx-outputs/v1", payload],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class IntentRecord:
    """Independently authenticated human/policy intent bound at trusted ingress."""

    request_id: str
    expected_recipient_address: str
    expected_spend_sats: int
    max_fee_sats: int
    owned_change_addresses: Tuple[str, ...]
    required_quorum_approvals: int = 1
    obtained_quorum_approvals: int = 1
    environment_attested_clean: bool = True
    current_time_ms: int = 0
    expected_inputs_digest: Optional[str] = None
    expected_outputs_digest: Optional[str] = None


@dataclass(frozen=True)
class WalletPolicyConfig:
    allowed_networks: Tuple[NetworkMode, ...] = (
        NetworkMode.REGTEST,
        NetworkMode.TESTNET,
    )
    min_policy_version: int = 2
    forbid_address_reuse: bool = True
    forbid_quantum_exposed_scripts: bool = True
    max_spend_sats: int = 50_000_000  # 0.50 test BTC
    daily_velocity_limit_sats: int = 100_000_000
    max_fee_sats: int = 200_000
    max_fee_rate_sat_vb: float = 150.0
    max_age_ms: int = 60_000
    require_pq_hybrid: bool = False
    allow_geometric_veto: bool = True
    max_regeneration_attempts: int = 3
    nominal_spend_baseline_sats: int = 2_000_000
    nominal_fee_rate_baseline_sat_vb: float = 10.0
    require_pq_approvers: bool = False
    enforce_enrolled_pubkeys: bool = False
    enrolled_pq_pubkeys: Tuple[str, ...] = ()
    enrolled_classical_pubkeys: Tuple[str, ...] = ()
    require_hybrid_binding: bool = False
    require_bound_inputs: bool = False
    require_explicit_eval_time: bool = False
    require_cross_domain_policy_transition: bool = False
    require_cross_domain_remediation: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "enrolled_pq_pubkeys",
            tuple(
                sorted(
                    {
                        k.strip().lower()
                        for k in self.enrolled_pq_pubkeys
                        if type(k) is str and k.strip()
                    }
                )
            ),
        )
        object.__setattr__(
            self,
            "enrolled_classical_pubkeys",
            tuple(
                sorted(
                    {
                        k.strip().lower()
                        for k in self.enrolled_classical_pubkeys
                        if type(k) is str and k.strip()
                    }
                )
            ),
        )


@dataclass(frozen=True)
class WalletStateVector:
    """Verified 8D operational state representation x = (c, q, i, p, t, e, r, h)."""

    values_norm: Tuple[float, float, float, float, float, float, float, float]
    values_ticks: Tuple[int, int, int, int, int, int, int, int]
    provenance: Tuple[FeatureProvenance, ...]

    @property
    def core_5d(self) -> Tuple[float, float, float, float, float]:
        """Core 5D governance tuple (c, q, i, p, t) for W_C n W_Q n W_I n W_P n W_T."""
        return self.values_norm[:5]


@dataclass(frozen=True)
class WalletGovernanceDecision:
    outcome: WalletExecutionOutcome
    reason: WalletDenialReason
    execution_authorized: bool
    layer1_crypto_valid: bool
    layer2_operational_valid: bool
    layer3_geometric_admissible: Optional[bool]
    layer4_containment_active: bool
    state_vector: Optional[WalletStateVector]
    tx_commitment_hex: Optional[str]
    zonotope_gauge: Optional[float]
    sqrt2_margin_ticks: Optional[int]
    audit_digest: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "audit_digest",
            canonical_fingerprint(
                "wallet-governance-decision/v1",
                {
                    "outcome": self.outcome.value,
                    "reason": self.reason.value,
                    "execution_authorized": self.execution_authorized,
                    "l1": self.layer1_crypto_valid,
                    "l2": self.layer2_operational_valid,
                    "l3": self.layer3_geometric_admissible,
                    "l4": self.layer4_containment_active,
                    "tx_commitment_hex": self.tx_commitment_hex,
                    "ticks": (
                        self.state_vector.values_ticks if self.state_vector else None
                    ),
                },
            ),
        )
