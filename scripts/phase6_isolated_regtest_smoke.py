"""Local, network-disabled Bitcoin regtest metadata/Phase 5C simulator smoke.

This starts only a fresh child bitcoind with a temporary datadir and RPC cookie.
It never opens an existing wallet or broadcasts. The default is a metadata-only
smoke; an explicit --psbt-check additionally validates native signing of a
disposable fixture PSBT, then checks mempool admissibility without submission.
The Phase 5C candidate still uses a synthetic signer.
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
    value = Decimal(str(amount)) * 100_000_000
    require(value == value.to_integral_value(), "Non-integral regtest satoshi amount")
    return int(value)


def _amount_string(sats: int) -> str:
    return format(Decimal(sats) / Decimal(100_000_000), ".8f")


def _check_fixture_tx(tx, sample, expected_outputs, input_sats, fee_sats):
    require(len(tx["vin"]) == 1, "Fixture must have one input")
    vin = tx["vin"][0]
    require(
        vin["txid"] == sample["txid"] and vin["vout"] == sample["vout"],
        "Decoded input does not match the disposable fixture",
    )
    require(len(tx["vout"]) == len(expected_outputs), "Unexpected output count")
    outputs = {v["scriptPubKey"]["address"]: _sats(v["value"]) for v in tx["vout"]}
    require(outputs == expected_outputs, "Decoded outputs differ from approved fixture")
    require(
        input_sats - sum(outputs.values()) == fee_sats,
        "Decoded fee differs from approved fixture",
    )


def run(*, psbt_check: bool = False) -> Dict[str, Any]:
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

                # Fresh, disposable test wallet only. Generate local fixture blocks.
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
                request_id = "regtest-metadata-fixture"
                unsigned_psbt = None
                unsigned_txid = None
                expected_outputs = {
                    recipient: spend_sats,
                    change: input_sats - spend_sats - fee_sats,
                }
                if psbt_check:
                    # The only accepted input and outputs are the freshly generated
                    # fixture coinbase and addresses; no caller-supplied PSBT/keys.
                    raw_psbt = rpc(
                        "createpsbt",
                        json.dumps([{"txid": sample["txid"], "vout": sample["vout"]}]),
                        json.dumps(
                            [
                                {addr: _amount_string(sats)}
                                for addr, sats in expected_outputs.items()
                            ]
                        ),
                        "0",
                        "false",
                    )
                    unsigned_psbt = rpc(
                        "walletprocesspsbt", raw_psbt, "false", wallet=True
                    )["psbt"]
                    decoded = rpc("decodepsbt", unsigned_psbt)
                    _check_fixture_tx(
                        decoded["tx"], sample, expected_outputs, input_sats, fee_sats
                    )
                    require(
                        _sats(decoded["inputs"][0]["witness_utxo"]["amount"])
                        == input_sats,
                        "PSBT's input metadata differs from isolated node UTXO",
                    )
                    unsigned_txid = decoded["tx"]["txid"]
                    request_id = "regtest-psbt:" + unsigned_txid

                # A metadata-only mapping into the offline simulator. Its HMAC
                # signature and public-key fixture ARE NOT Bitcoin credentials.
                # In optional PSBT mode, the unsigned transaction ID also binds
                # the independently approved fixture request identifier.
                signer = HmacTestFixtureVerifier(b"regtest-metadata-synthetic-signer")
                synthetic_pubkey = "02" + "11" * 32
                now = 1_700_000_000_200
                draft = WalletCandidateTx(
                    request_id=request_id,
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
                if psbt_check:
                    # Ordinary missing approval must remain non-authorizing. No
                    # signer call occurs in this branch; it uses an ordinary fixture.
                    denied = governor.evaluate(candidate, None, current_time_ms=now)
                    require(
                        not denied.execution_authorized
                        and governor.status().rolling_spent_sats == 0,
                        "Missing approval must leave simulation ledger unchanged",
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
                if psbt_check:
                    if not isinstance(unsigned_psbt, str) or not isinstance(
                        unsigned_txid, str
                    ):
                        raise RuntimeError("Fixture unsigned PSBT missing")
                    require(
                        rpc("getblockchaininfo")["chain"] == "regtest"
                        and rpc("getnetworkinfo")["networkactive"] is False
                        and rpc("getconnectioncount") == 0,
                        "Signing requires the isolated network-disabled regtest child",
                    )
                    # This local fixture signing call is reached only after the
                    # governed simulation has committed. No broadcast is performed.
                    processed = rpc(
                        "walletprocesspsbt", unsigned_psbt, "true", wallet=True
                    )
                    finalized = rpc("finalizepsbt", processed["psbt"])
                    require(
                        finalized["complete"] is True, "Disposable PSBT not finalized"
                    )
                    signed_hex = finalized["hex"]
                    actual = rpc("decoderawtransaction", signed_hex)
                    _check_fixture_tx(
                        actual, sample, expected_outputs, input_sats, fee_sats
                    )
                    require(
                        actual["txid"] == unsigned_txid,
                        "Final transaction differs from approved unsigned ID",
                    )
                    require(
                        actual["vsize"] > 0
                        and fee_sats / actual["vsize"]
                        <= governor.simulator.policy.max_fee_rate_sat_vb,
                        "Final fixture fee rate outside the reviewed limit",
                    )
                    checked = rpc("testmempoolaccept", json.dumps([signed_hex]))
                    require(
                        len(checked) == 1
                        and checked[0]["allowed"] is True
                        and checked[0]["txid"] == unsigned_txid,
                        "Isolated node did not accept the nominal signed fixture in its dry run",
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
                if psbt_check:
                    report.update(
                        protocol="phase6-isolated-regtest-psbt-conformance/v1",
                        missing_approval_denied_without_spending=True,
                        unsigned_psbt_metadata_verified=True,
                        witness_commit_before_fixture_signing=True,
                        signed_psbt_finalized=True,
                        final_transaction_fields_and_id_match=True,
                        final_fee_rate_within_limit=True,
                        isolated_node_dry_run_allowed=True,
                        bitcoin_signing_or_broadcast_performed=True,
                        bitcoin_signing_performed=True,
                        bitcoin_broadcast_performed=False,
                        scope="nominal disposable regtest PSBT signing and node dry-run after offline simulator authorization; no actual signing boundary or production custody claim",
                    )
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
    parser.add_argument(
        "--psbt-check",
        action="store_true",
        help="Sign only the fresh isolated regtest fixture and dry-run node acceptance; never submit",
    )
    args = parser.parse_args()
    report = run(psbt_check=args.psbt_check)
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
