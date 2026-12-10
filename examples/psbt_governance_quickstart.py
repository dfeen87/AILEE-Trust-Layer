# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Installed-package quickstart for AILEE PSBTGovernanceAdapter (regtest only).

Demonstrates importing PSBTGovernanceAdapter from an installed `ailee` package
and authorizing a P2WSH regtest PSBT against an isolated Bitcoin Core regtest
RPC endpoint (or a local loopback mock RPC when run with `--mock-rpc`).
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import replace
from decimal import Decimal
import ecdsa
import hashlib
import json
import struct
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    CrossRuntimeVerifier,
    DomainBProcessHandle,
    FileContinuityWitness,
    IntentApprovalAlgorithm,
    IntentRecord,
    NetworkMode,
    PQKeyPair,
    PQSignatureAlgorithm,
    PSBTGovernanceAdapter,
    ProcessIsolatedSigner,
    QuorumContinuityWitness,
    QuorumIntentVerifier,
    ScriptType,
    Secp256k1EcdsaVerifier,
    StandardsPQVerifier,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    assemble_quorum_intent,
    compute_governed_signing_message,
    compute_inputs_commitment_hex,
    compute_outputs_commitment_hex,
    create_kappa2_hardened_policy,
    create_phase5c_governor,
    psbt_request_id,
)


def _varint(n: int) -> bytes:
    if n < 0xFD:
        return bytes([n])
    if n <= 0xFFFF:
        return b"\xfd" + struct.pack("<H", n)
    if n <= 0xFFFFFFFF:
        return b"\xfe" + struct.pack("<I", n)
    return b"\xff" + struct.pack("<Q", n)


def _bech32_polymod(values: Sequence[int]) -> int:
    gen = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)
    chk = 1
    for v in values:
        b = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ v
        for i in range(5):
            chk ^= gen[i] if ((b >> i) & 1) else 0
    return chk


def _bech32_hrp_expand(hrp: str) -> list[int]:
    return [ord(x) >> 5 for x in hrp] + [0] + [ord(x) & 31 for x in hrp]


def _convertbits(data: Sequence[int], frombits: int, tobits: int, pad: bool = True) -> bytes:
    acc = 0
    bits = 0
    ret = []
    maxv = (1 << tobits) - 1
    for value in data:
        acc = (acc << frombits) | value
        bits += frombits
        while bits >= tobits:
            bits -= tobits
            ret.append((acc >> bits) & maxv)
    if pad and bits:
        ret.append((acc << (tobits - bits)) & maxv)
    return bytes(ret)


def _encode_segwit_address(hrp: str, witver: int, witprog: bytes) -> str:
    charset = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
    data = [witver] + list(_convertbits(witprog, 8, 5, True))
    const = 1 if witver == 0 else 0x2BC830A3
    polymod = _bech32_polymod(_bech32_hrp_expand(hrp) + data + [0, 0, 0, 0, 0, 0]) ^ const
    checksum = [(polymod >> (5 * (5 - i))) & 31 for i in range(6)]
    return hrp + "1" + "".join(charset[d] for d in (data + checksum))


def _decode_segwit_spk(address: str) -> bytes:
    charset = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
    _, data_part = address.lower().split("1", 1)
    data = [charset.index(c) for c in data_part[:-6]]
    witver = data[0]
    prog = _convertbits(data[1:], 5, 8, False)
    return bytes([0x00 if witver == 0 else 0x50 + witver, len(prog)]) + prog


def _build_psbt_and_raw(
    inputs: Sequence[TxInputSpec], outputs: Sequence[TxOutputSpec]
) -> Tuple[str, str, str]:
    """Build a minimal valid BIP-174 PSBT (unsigned) + raw tx + txid."""
    tx_parts = [struct.pack("<I", 2), _varint(len(inputs))]
    for inp in inputs:
        tx_parts.append(bytes.fromhex(inp.txid)[::-1])
        tx_parts.append(struct.pack("<I", inp.vout))
        tx_parts.append(b"\x00")
        tx_parts.append(struct.pack("<I", 0xFFFFFFFD))
    tx_parts.append(_varint(len(outputs)))
    for out in outputs:
        spk = _decode_segwit_spk(out.address)
        tx_parts.append(struct.pack("<Q", out.amount_sats))
        tx_parts.append(_varint(len(spk)) + spk)
    tx_parts.append(struct.pack("<I", 0))
    raw_tx = b"".join(tx_parts)
    txid = hashlib.sha256(hashlib.sha256(raw_tx).digest()).digest()[::-1].hex()

    psbt_parts = [b"psbt\xff"]
    # Global map: 0x00 = unsigned tx
    psbt_parts.append(b"\x01\x00" + _varint(len(raw_tx)) + raw_tx + b"\x00")
    for inp in inputs:
        spk = _decode_segwit_spk(inp.address)
        utxo_bytes = struct.pack("<Q", inp.amount_sats) + _varint(len(spk)) + spk
        psbt_parts.append(b"\x01\x01" + _varint(len(utxo_bytes)) + utxo_bytes + b"\x00")
    for _ in outputs:
        psbt_parts.append(b"\x00")
    psbt_b64 = base64.b64encode(b"".join(psbt_parts)).decode("ascii")
    return psbt_b64, raw_tx.hex(), txid


def run_quickstart_mock() -> Dict[str, Any]:
    """Run a self-contained PSBT governance authorization against a mock regtest RPC."""
    txid_in = "11" * 32

    input_addr = _encode_segwit_address("bcrt", 0, hashlib.sha256(b"demo-p2wsh").digest())
    dest_addr = _encode_segwit_address("bcrt", 0, hashlib.sha256(b"demo-dest").digest()[:20])

    with tempfile.TemporaryDirectory(prefix="ailee-psbt-quickstart-") as td:
        root = Path(td)
        app1 = AsymmetricIntentApprover.generate(
            "approver-1", algorithm=IntentApprovalAlgorithm.ML_DSA_65
        )
        app2 = AsymmetricIntentApprover.generate(
            "approver-2", algorithm=IntentApprovalAlgorithm.ML_DSA_65
        )
        rec1 = AsymmetricIntentApprover.generate(
            "recovery-1", algorithm=IntentApprovalAlgorithm.ML_DSA_65
        )
        q_intent = QuorumIntentVerifier(
            (app1.public_descriptor(), app2.public_descriptor()), min_quorum=2
        )
        witness_a = FileContinuityWitness(
            root / "witness-a.json", b"quickstart-witness-a-secret-32b!"
        )
        witness_b = FileContinuityWitness(
            root / "witness-b.json", b"quickstart-witness-b-secret-32b!"
        )
        qw = QuorumContinuityWitness((witness_a, witness_b), min_quorum=2)

        sk = ecdsa.SigningKey.generate(curve=ecdsa.SECP256k1)
        classical_pub = sk.get_verifying_key().to_string("compressed").hex()
        pq_signer = AsymmetricIntentApprover.generate(
            "quickstart-pq-signer", algorithm=IntentApprovalAlgorithm.ML_DSA_65
        )
        policy = create_kappa2_hardened_policy(
            enrolled_classical_pubkeys=(classical_pub,),
            enrolled_pq_pubkeys=(pq_signer.pubkey_hex,),
        )
        gov = create_phase5c_governor(
            root / "state",
            wallet_id="psbt-quickstart-wallet",
            classical_verifier=Secp256k1EcdsaVerifier(),
            pq_verifier=StandardsPQVerifier(),
            intent_approvers=(app1.public_descriptor(), app2.public_descriptor()),
            recovery_approvers=(rec1.public_descriptor(),),
            intent_min_quorum=2,
            recovery_min_quorum=1,
            policy=policy,
            authority_secret=b"quickstart-auth-secret-32bytes!!",
            integrity_key=b"quickstart-int-key-32bytes!!!!!!",
            witness=qw,
            require_witness=True,
            min_intent_quorum_floor=2,
            min_recovery_quorum_floor=1,
            known_bitcoin_pubkeys=(classical_pub,),
        )

        inp = TxInputSpec(
            txid=txid_in,
            vout=0,
            amount_sats=100_000,
            script_type=ScriptType.P2WSH,
            pubkey_hex=classical_pub,
            address=input_addr,
        )
        out = TxOutputSpec(
            address=dest_addr,
            amount_sats=98_500,
            is_change=False,
            script_type=ScriptType.P2WPKH_UNEXPOSED,
        )
        psbt_b64, raw_hex, txid_out = _build_psbt_and_raw((inp,), (out,))

        # Issue fresh approvals after key generation and setup, not a fixed clock.
        now_ms = time.time_ns() // 1_000_000
        bound_request_id = psbt_request_id(psbt_b64)
        draft = WalletCandidateTx(
            request_id=bound_request_id,
            network=NetworkMode.REGTEST,
            action_kind=WalletActionKind.SPEND,
            inputs=(inp,),
            outputs=(out,),
            fee_sats=1_500,
            tx_vbytes=168,
            nonce=1,
            created_at_ms=now_ms,
            policy_version_claimed=1,
            classical_pubkey_hex=classical_pub,
            classical_signature_hex="00" * 64,
            pq_algorithm=PQSignatureAlgorithm.ML_DSA_65.value,
            pq_pubkey_hex=pq_signer.pubkey_hex,
            pq_signature_hex="00" * 16,
        )
        intent_rec = IntentRecord(
            request_id=bound_request_id,
            expected_recipient_address=dest_addr,
            expected_spend_sats=98_500,
            max_fee_sats=2_000,
            owned_change_addresses=(),
            required_quorum_approvals=2,
            environment_attested_clean=True,
            current_time_ms=now_ms,
            expected_inputs_digest=compute_inputs_commitment_hex(draft.inputs),
            expected_outputs_digest=compute_outputs_commitment_hex(draft.outputs),
        )
        auth = assemble_quorum_intent(
            approvers=[app1, app2],
            intent_id="intent-quickstart-001",
            wallet_id="psbt-quickstart-wallet",
            network=NetworkMode.REGTEST,
            action_kind=WalletActionKind.SPEND,
            issued_at_ms=now_ms - 50,
            expires_at_ms=now_ms + 60_000,
            intent=intent_rec,
            policy_epoch=1,
        )

        msg = compute_governed_signing_message(
            draft, auth, policy_epoch=1, require_hybrid_binding=True
        )
        signed_tx = replace(
            draft,
            classical_signature_hex=sk.sign_digest(
                hashlib.sha256(msg).digest(),
                sigencode=ecdsa.util.sigencode_der,
            ).hex(),
            pq_signature_hex=pq_signer.sign_commitment(msg).signature_hex,
        )

        def mock_rpc(method: str, *params: Any) -> Any:
            if method == "getblockchaininfo":
                return {"chain": "regtest"}
            if method == "getnetworkinfo":
                return {"networkactive": False}
            if method == "getconnectioncount":
                return 0
            if method == "decodepsbt":
                return {"tx": {"txid": txid_out}}
            if method == "finalizepsbt":
                return {"complete": True, "hex": raw_hex}
            if method == "decoderawtransaction":
                return {
                    "txid": txid_out,
                    "vsize": 168,
                    "vin": [{"txid": txid_in, "vout": 0}],
                    "vout": [
                        {
                            "value": Decimal("0.00098500"),
                            "scriptPubKey": {"address": dest_addr},
                        }
                    ],
                }
            if method == "gettxout":
                return {
                    "value": Decimal("0.00100000"),
                    "scriptPubKey": {
                        "type": "witness_v0_scripthash",
                        "address": input_addr,
                    },
                }
            if method == "testmempoolaccept":
                return [
                    {
                        "txid": txid_out,
                        "allowed": True,
                        "fees": {"base": Decimal("0.00001500")},
                    }
                ]
            raise RuntimeError(f"Unexpected RPC method: {method}")

        # Local demo provisioning only; deployments pin Domain B public keys
        # out-of-band and run the daemon in a separate trust domain.
        with DomainBProcessHandle.start(
            socket_path=root / "domain-b.sock", state_dir=root / "domain-b",
            wallet_id="psbt-quickstart-wallet", policy=policy,
            psbt_execution_only=True,
        ) as domain_b:
            adapter = PSBTGovernanceAdapter(
                gov, mock_rpc, domain_b=domain_b,
                domain_b_approvers=domain_b.registered_approvers(),
                verifier=CrossRuntimeVerifier(),
            )
            result = adapter.authorize(signed_tx, auth, psbt_b64, psbt_b64)
            return result.to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description="AILEE PSBTGovernanceAdapter quickstart")
    parser.add_argument(
        "--mock-rpc",
        action="store_true",
        default=True,
        help="Run against an in-process isolated regtest mock RPC (default).",
    )
    args = parser.parse_args()
    if args.mock_rpc:
        out = run_quickstart_mock()
        print(json.dumps(out, indent=2))
        if not out.get("accepted") or out.get("broadcast") is not False:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
