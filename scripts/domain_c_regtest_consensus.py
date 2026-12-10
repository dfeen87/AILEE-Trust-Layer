"""Disposable Core regtest consensus test; not integrated governed signing."""
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile

from coincurve import PrivateKey
from ailee.domains.wallet_governance.domain_c_descriptor import build_domain_c_descriptor

GENESIS = "0f9188f13cb7b2c71f2a335e3a4fc328bf5beb436012afca590b1a11466e2206"


def h(data):
    return hashlib.sha256(data).digest()


def tagged(tag, data):
    prefix = h(tag)
    return h(prefix + prefix + data)


def compact(data):
    assert len(data) < 253
    return bytes([len(data)]) + data


def main():
    node, cli, output = [Path(x).resolve() for x in sys.argv[1:]]
    report = {"schema": 1, "scope": "descriptor_consensus_only",
              "integrated_governed_live_signing": False, "checks": []}

    def record(label, **details):
        report["checks"].append({"check": label, "passed": True, **details})
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    with tempfile.TemporaryDirectory(prefix="ailee-core-regtest-") as temp:
        root = Path(temp)
        datadir = root / "chain"
        datadir.mkdir(mode=0o700)
        cookie = root / "rpc.cookie"
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        common = ["-regtest", f"-datadir={datadir}", "-conf=/dev/null",
                  f"-rpccookiefile={cookie}", f"-rpcport={port}"]
        client = [str(cli), *common, "-rpcconnect=127.0.0.1", "-rpcclienttimeout=10"]
        args = [str(node), *common, "-nosettings", "-server=1", "-daemon=0",
                "-networkactive=0", "-listen=0", "-connect=0", "-dnsseed=0",
                "-fixedseeds=0", "-discover=0", "-listenonion=0", "-persistmempool=0",
                "-rpcbind=127.0.0.1", "-rpcallowip=127.0.0.1", "-fallbackfee=0.0001"]

        def call(method, *values, wallet=False, wait=False):
            flags = ["-rpcwallet=fixture"] if wallet else []
            if wait:
                flags += ["-rpcwait", "-rpcwaittimeout=15"]
            return subprocess.run(client + flags + [method, *map(str, values)],
                                  capture_output=True, text=True, timeout=30)

        def rpc(method, *values, **kwargs):
            r = call(method, *values, **kwargs)
            assert r.returncode == 0, (method, r.stderr)
            raw = r.stdout.strip()
            try:
                return json.loads(raw, parse_float=Decimal)
            except json.JSONDecodeError:
                return raw

        def isolated():
            assert rpc("getblockchaininfo")["chain"] == "regtest"
            assert rpc("getblockhash", 0) == GENESIS
            network = rpc("getnetworkinfo")
            assert network["networkactive"] is False and network["connections"] == 0
            assert rpc("getconnectioncount") == 0

        with (root / "node.log").open("w") as log:
            proc = subprocess.Popen(args, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            try:
                assert rpc("getblockchaininfo", wait=True)["blocks"] == 0
                isolated()
                report["core_version"] = rpc("getnetworkinfo")["subversion"]
                report["core_binary_sha256"] = h(node.read_bytes()).hex()
                keys = [PrivateKey() for _ in range(5)]
                roles = [k.public_key_xonly.format().hex() for k in keys]
                d = build_domain_c_descriptor(roles[0], roles[1], tuple(roles[2:]))
                core_desc = rpc("getdescriptorinfo", d.canonical_descriptor)["descriptor"]
                address = rpc("deriveaddresses", core_desc)[0]
                assert address.startswith("bcrt1p")
                assert rpc("validateaddress", address)["scriptPubKey"] == d.script_pubkey_hex
                record("core_descriptor_agreement", descriptor_sha256=d.descriptor_sha256)
                rpc("createwallet", "fixture")
                miner = rpc("getnewaddress", "", "bech32", wallet=True)
                destination = rpc("getnewaddress", "", "bech32", wallet=True)
                assert miner.startswith("bcrt1") and destination.startswith("bcrt1")
                dest = bytes.fromhex(rpc("validateaddress", destination)["scriptPubKey"])
                rpc("generatetoaddress", 101, miner)
                points = []
                for _ in range(2):
                    txid = rpc("sendtoaddress", address, "0.00200000", wallet=True)
                    tx = rpc("decoderawtransaction", rpc("gettransaction", txid, wallet=True)["hex"])
                    matches = [v for v in tx["vout"] if v["scriptPubKey"]["hex"] == d.script_pubkey_hex
                               and v["value"] == Decimal("0.00200000")]
                    assert len(matches) == 1
                    points.append((txid, matches[0]["n"]))
                rpc("generatetoaddress", 1, miner)
                isolated()
                for txid, vout in points:
                    prev = rpc("gettxout", txid, vout)
                    assert prev["value"] == Decimal("0.00200000")
                    assert prev["scriptPubKey"]["hex"] == d.script_pubkey_hex
                    assert prev["confirmations"] == 1 and not prev["coinbase"]
                record("independent_funded_utxo_observation", count=2, amount_sats=200000)

                def transaction(point, recovery, included, mutate=False):
                    txid, vout = point
                    prev = rpc("gettxout", txid, vout)
                    assert prev and prev["scriptPubKey"]["hex"] == d.script_pubkey_hex
                    amount = int(prev["value"] * 100_000_000)
                    outpoint = bytes.fromhex(txid)[::-1] + struct.pack("<I", vout)
                    seq = struct.pack("<I", 10 if recovery else 0xfffffffd)
                    version, locktime = struct.pack("<I", 2), bytes(4)
                    out = struct.pack("<Q", amount - 1000) + compact(dest)
                    script = bytes.fromhex(d.recovery_script_hex if recovery else d.operational_script_hex)
                    control = bytes.fromhex(d.recovery_control_block_hex if recovery else d.operational_control_block_hex)
                    leaf = tagged(b"TapLeaf", b"\xc0" + compact(script))
                    msg = (b"\x00\x00" + version + locktime + h(outpoint)
                           + h(struct.pack("<Q", amount)) + h(compact(bytes.fromhex(d.script_pubkey_hex)))
                           + h(seq) + h(out) + b"\x02" + bytes(4)
                           + leaf + b"\x00" + b"\xff" * 4)
                    digest = tagged(b"TapSighash", msg)
                    order = (4, 3, 2) if recovery else (1, 0)
                    stack = [keys[i].sign_schnorr(digest) if i in included else b"" for i in order]
                    if mutate:
                        out = struct.pack("<Q", amount - 1001) + compact(dest)
                    witness = bytes([len(stack) + 2]) + b"".join(map(compact, [*stack, script, control]))
                    return (version + b"\x00\x01\x01" + outpoint + b"\x00" + seq
                            + b"\x01" + out + witness + locktime).hex()

                def assess(label, tx, expected):
                    isolated()
                    height, tip = rpc("getblockcount"), rpc("getbestblockhash")
                    mem = rpc("testmempoolaccept", json.dumps([tx]))[0]
                    assert mem["allowed"] is expected, (label, mem)
                    result = call("generateblock", miner, json.dumps([tx]))
                    assert (result.returncode == 0) is expected, (label, result.stderr)
                    details = {"mempool_allowed": mem["allowed"]}
                    if expected:
                        block_hash = json.loads(result.stdout)["hash"]
                        assert rpc("getblockcount") == height + 1
                        txid = rpc("decoderawtransaction", tx)["txid"]
                        assert txid in rpc("getblock", block_hash)["tx"]
                        details["block_hash"] = block_hash
                    else:
                        assert rpc("getblockcount") == height and rpc("getbestblockhash") == tip
                        # Core 28.1 uses testBlockValidity (lowercase t).
                        # Require the actual RPC verification error and diagnostic,
                        # not merely a failed CLI process or transport error.
                        diagnostic = result.stderr.lower()
                        assert "error code: -25" in diagnostic.splitlines(), result.stderr
                        assert "testblockvalidity failed:" in diagnostic, result.stderr
                        details["block_rejection"] = result.stderr.strip()[:500]
                    assert rpc("getrawmempool") == []
                    record(label, **details)

                assess("operator_only_denied", transaction(points[0], False, {1}), False)
                assess("enforcer_only_denied", transaction(points[0], False, {0}), False)
                assess("modified_output_denied", transaction(points[0], False, {0, 1}, True), False)
                assess("immature_two_key_recovery_denied", transaction(points[1], True, {2, 3}), False)
                assess("operational_two_key_spend_mined", transaction(points[0], False, {0, 1}), True)
                assert rpc("gettxout", *points[0]) in (None, "")
                rpc("generatetoaddress", 10, miner)
                assess("mature_single_key_recovery_denied", transaction(points[1], True, {2}), False)
                assess("mature_two_key_recovery_mined", transaction(points[1], True, {2, 3}), True)
                assert rpc("gettxout", *points[1]) in (None, "")
                isolated()
                record("isolated_chain_and_spent_utxos_verified", final_height=rpc("getblockcount"))
                report["qualified"] = True
                output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            finally:
                if proc.poll() is None:
                    call("stop")
                    try:
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
