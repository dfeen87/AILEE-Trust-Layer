"""Local, network-disabled Bitcoin regtest metadata/Phase 5C simulator smoke.

This starts only a fresh child bitcoind with a temporary datadir and RPC cookie.
It never opens an existing wallet, signs Bitcoin transactions, or broadcasts.
The Phase 5C candidate uses a synthetic signer and regtest-only UTXO metadata.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
from typing import Any, Dict

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    FileContinuityWitness,
    HmacTestFixtureVerifier,
    IntentRecord,
    NetworkMode,
    ScriptType,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    assemble_quorum_intent,
    create_phase5c_governor,
)


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise RuntimeError(detail)


def _local_rpc_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _sats(amount: Decimal) -> int:
    value = amount * 100_000_000
    require(value == value.to_integral_value(), "Non-integral regtest satoshi amount")
    return int(value)


def run() -> Dict[str, Any]:
    node = shutil.which("bitcoind")
    client = shutil.which("bitcoin-cli")
    if not node or not client:
        raise RuntimeError("Bitcoin Core bitcoind and bitcoin-cli are required")
    version = subprocess.run(
        [node, "-version"], capture_output=True, text=True, check=True, timeout=10
    ).stdout.splitlines()[0]
    with tempfile.TemporaryDirectory(prefix="ailee-phase6-regtest-only-") as directory:
        root = Path(directory)
        datadir = root / "bitcoin-regtest"
        datadir.mkdir()
        cookie = root / "fixture-rpc.cookie"
        port = _local_rpc_port()
        argv = [
            node,
            "-regtest",
            f"-datadir={datadir}",
            "-conf=/dev/null",
            "-nosettings",
            "-server=1",
            "-daemon=0",
            "-printtoconsole=1",
            "-networkactive=0",
            "-listen=0",
            "-connect=0",
            "-dnsseed=0",
            "-fixedseeds=0",
            "-discover=0",
            "-listenonion=0",
            "-natpmp=0",
            "-persistmempool=0",
            "-rpcbind=127.0.0.1",
            "-rpcallowip=127.0.0.1",
            f"-rpcport={port}",
            f"-rpccookiefile={cookie}",
        ]
        cli = [
            client,
            "-regtest",
            f"-datadir={datadir}",
            "-conf=/dev/null",
            "-rpcconnect=127.0.0.1",
            f"-rpcport={port}",
            f"-rpccookiefile={cookie}",
            "-rpcclienttimeout=10",
        ]

        def rpc(
            method: str, *args: str, wallet: bool = False, wait: bool = False
        ) -> Any:
            flags = ["-rpcwallet=phase6-fixture"] if wallet else []
            if wait:
                flags += ["-rpcwait", "-rpcwaittimeout=10"]
            result = subprocess.run(
                cli + flags + [method, *args],
                capture_output=True,
                text=True,
                check=True,
                timeout=20,
            )
            raw = result.stdout.strip()
            try:
                return json.loads(raw, parse_float=Decimal)
            except json.JSONDecodeError:
                return raw

        logpath = root / "node.log"
        with logpath.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                argv, cwd=root, stdout=log, stderr=subprocess.STDOUT
            )
            try:
                info = rpc("getblockchaininfo", wait=True)
                net = rpc("getnetworkinfo")
                require(proc.poll() is None, "Fresh node did not remain running")
                require(
                    info["chain"] == "regtest" and info["blocks"] == 0,
                    "Expected an empty isolated regtest chain",
                )
                require(
                    net["networkactive"] is False and net["connections"] == 0,
                    "Regtest network must be disabled",
                )
                require(rpc("getconnectioncount") == 0, "Unexpected peer connection")

                # Fresh, disposable test wallet only. Generate local fixture blocks;
                # there is no actual Bitcoin transaction signing or submission.
                created = rpc("createwallet", "phase6-fixture")
                require(created["name"] == "phase6-fixture", "Unexpected wallet name")
                miner = rpc("getnewaddress", "", "bech32", wallet=True)
                recipient = rpc("getnewaddress", "", "bech32", wallet=True)
                change = rpc("getnewaddress", "", "bech32", wallet=True)
                require(
                    all(str(a).startswith("bcrt1") for a in (miner, recipient, change)),
                    "Fixture addresses must be regtest",
                )
                blocks = rpc("generatetoaddress", "101", miner)
                require(
                    len(blocks) == 101 and rpc("getblockcount") == 101,
                    "Regtest fixture blocks missing",
                )
                unspent = rpc("listunspent", wallet=True)
                mature = [
                    u
                    for u in unspent
                    if u.get("spendable") and u["confirmations"] >= 101
                ]
                require(bool(mature), "No mature disposable regtest UTXO")
                sample = mature[0]
                initial_utxo = rpc("gettxout", sample["txid"], str(sample["vout"]))
                require(
                    bool(initial_utxo) and initial_utxo["coinbase"],
                    "Expected a regtest coinbase UTXO",
                )
                input_sats = _sats(sample["amount"])
                spend_sats, fee_sats = 100_000, 2_000
                require(
                    input_sats > spend_sats + fee_sats, "Fixture input insufficient"
                )

                # A metadata-only mapping into the offline simulator. Its HMAC
                # signature and public-key fixture ARE NOT Bitcoin credentials.
                # No serialized Bitcoin transaction is created or submitted.
                signer = HmacTestFixtureVerifier(b"regtest-metadata-synthetic-signer")
                synthetic_pubkey = "02" + "11" * 32
                now = 1_700_000_000_200
                draft = WalletCandidateTx(
                    request_id="regtest-metadata-fixture",
                    network=NetworkMode.REGTEST,
                    action_kind=WalletActionKind.SPEND,
                    inputs=(
                        TxInputSpec(
                            sample["txid"],
                            sample["vout"],
                            input_sats,
                            ScriptType.P2WPKH_UNEXPOSED,
                            synthetic_pubkey,
                            sample["address"],
                        ),
                    ),
                    outputs=(
                        TxOutputSpec(recipient, spend_sats),
                        TxOutputSpec(
                            change, input_sats - spend_sats - fee_sats, is_change=True
                        ),
                    ),
                    fee_sats=fee_sats,
                    tx_vbytes=200,
                    nonce=1,
                    created_at_ms=now - 1,
                    policy_version_claimed=2,
                    classical_pubkey_hex=synthetic_pubkey,
                    classical_signature_hex="00",
                )
                candidate = replace(
                    draft,
                    classical_signature_hex=signer.sign(
                        draft.canonical_message_bytes(), synthetic_pubkey
                    ),
                )
                intent = IntentRecord(
                    request_id=candidate.request_id,
                    expected_recipient_address=recipient,
                    expected_spend_sats=spend_sats,
                    max_fee_sats=fee_sats,
                    owned_change_addresses=(change,),
                    required_quorum_approvals=2,
                    obtained_quorum_approvals=2,
                    environment_attested_clean=True,
                    current_time_ms=now,
                )
                intent_approvers = [
                    AsymmetricIntentApprover.generate(f"fixture-intent-{i}")
                    for i in range(3)
                ]
                recovery_approvers = [
                    AsymmetricIntentApprover.generate(f"fixture-recovery-{i}")
                    for i in range(3)
                ]
                governor = create_phase5c_governor(
                    root / "simulator",
                    classical_verifier=signer,
                    wallet_id="regtest-metadata-fixture",
                    intent_approvers=[a.public_descriptor() for a in intent_approvers],
                    intent_min_quorum=2,
                    recovery_approvers=[
                        a.public_descriptor() for a in recovery_approvers
                    ],
                    recovery_min_quorum=2,
                    min_intent_quorum_floor=2,
                    min_recovery_quorum_floor=2,
                    authority_secret=b"phase6-disposable-containment-fixture",
                    integrity_key=b"phase6-disposable-integrity-fixture",
                    witness=FileContinuityWitness(
                        root / "witness" / "checkpoint.json",
                        b"phase6-disposable-witness-fixture",
                    ),
                )
                auth = assemble_quorum_intent(
                    intent_id="regtest-metadata-intent",
                    wallet_id="regtest-metadata-fixture",
                    intent=intent,
                    approvers=intent_approvers[:2],
                    policy_epoch=1,
                )
                decision = governor.evaluate(candidate, auth, current_time_ms=now)
                require(
                    decision.execution_authorized,
                    "Offline simulator metadata fixture was not authorized",
                )
                status = governor.status()
                require(
                    status.witness_verified is True
                    and status.rolling_spent_sats == spend_sats,
                    "Offline simulator commit did not match fixture",
                )
                # Check the actual isolated chain did NOT change as a result.
                require(
                    rpc("gettxout", sample["txid"], str(sample["vout"]))
                    == initial_utxo,
                    "Node UTXO changed during offline mapping",
                )
                require(
                    rpc("getrawmempool") == [],
                    "Unexpected transaction in fixture mempool",
                )
                require(
                    rpc("getblockcount") == 101 and rpc("getconnectioncount") == 0,
                    "Unexpected chain or peer change",
                )
                require(
                    rpc("getnetworkinfo")["networkactive"] is False,
                    "Node network no longer disabled",
                )
                report = {
                    "protocol": "phase6-isolated-regtest-metadata-smoke/v1",
                    "node_version": version,
                    "chain": "regtest",
                    "network_disabled_before_and_after": True,
                    "peer_connections": 0,
                    "fresh_fixture_blocks": 101,
                    "mature_disposable_utxo_count": len(mature),
                    "offline_metadata_mapping_authorized": True,
                    "offline_witness_commit_verified": True,
                    "node_utxo_unchanged": True,
                    "node_mempool_empty": True,
                    "bitcoin_signing_or_broadcast_performed": False,
                    "scope": "regtest node/wallet functional smoke plus metadata-only offline simulator mapping; not Bitcoin signing or custody integration",
                }
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                log.flush()
                diagnostic = logpath.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()[-8:]
                raise RuntimeError(
                    "Isolated regtest RPC failed; fresh child log tail: "
                    + " | ".join(diagnostic)
                ) from exc
            finally:
                if proc.poll() is None:
                    try:
                        rpc("stop")
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                        proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10)
        report["fresh_child_stopped"] = proc.poll() is not None
    report["temporary_state_removed"] = not root.exists()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
