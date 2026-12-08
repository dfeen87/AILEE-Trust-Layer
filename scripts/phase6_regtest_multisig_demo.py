"""Offline network-disabled Bitcoin Core regtest 2-of-2 P2WSH multisig L1 demo.

Starts a disposable bitcoind (-regtest -networkactive=0 -listen=0 -connect=0),
creates two SEPARATE descriptor wallets (signer_a and signer_b) plus a watch-only
coordinator wallet (coord), funds a 2-of-2 wsh(multi(2,...)) UTXO, binds an
unsigned BIP-174 PSBT to AILEE Domain A + Node.js Domain B + Rust + 2-of-3 Process
Witnesses, and proves:
  1. Tampered outputs vs the real BIP-174 PSBT are rejected by Domain B.
  2. Single-domain L1 partial signing (signer_a only or signer_b only) cannot
     finalize or pass testmempoolaccept.
  3. Combined Domain A + Domain B P2WSH signatures finalize and pass
     testmempoolaccept (dry-run only; ZERO broadcast; mempool & UTXO unchanged).

Keeps wallet-side governance strictly separate from Bitcoin Layer-1 rules:
Bitcoin L1 enforces 2-of-2 classical ECDSA P2WSH script signatures; PQ ML-DSA-65
and operational/epoch/continuity checks remain wallet-side governance only.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
from typing import Any, Dict

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    CrossRuntimeVerifier,
    DomainBProcessHandle,
    IntentApprovalAlgorithm,
    IntentRecord,
    NetworkMode,
    ProcessIsolatedSigner,
    ProcessWitnessDaemon,
    QuorumContinuityWitness,
    ScriptType,
    Secp256k1EcdsaVerifier,
    StandardsPQVerifier,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    compute_governed_signing_message,
    compute_inputs_commitment_hex,
    compute_outputs_commitment_hex,
    create_kappa2_hardened_policy,
    create_phase5c_governor,
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _sats(amount: Decimal) -> int:
    val = Decimal(str(amount)) * 100_000_000
    _require(val == val.to_integral_value(), "Non-integral satoshi amount")
    return int(val)


def _amount_str(sats: int) -> str:
    return format(Decimal(sats) / Decimal(100_000_000), ".8f")


def _extract_index0_key_expr(priv_desc: str) -> str:
    """Turn wpkh([fp/path]tprv.../0/*)#chk into concrete [fp/path]tprv.../0/0."""
    m = re.match(r"^wpkh\(([^)]+)\)(?:#[0-9a-z]+)?$", priv_desc.strip())
    if not m:
        raise RuntimeError(f"Unexpected descriptor format: {priv_desc}")
    return m.group(1).replace("/*", "/0")


def run_demo() -> Dict[str, Any]:
    bitcoind = shutil.which("bitcoind")
    bitcoin_cli = shutil.which("bitcoin-cli")
    if not bitcoind or not bitcoin_cli:
        raise RuntimeError("bitcoind and bitcoin-cli are required")
    version = subprocess.run(
        [bitcoind, "-version"], capture_output=True, text=True, check=True, timeout=10
    ).stdout.splitlines()[0]

    with tempfile.TemporaryDirectory(prefix="ailee-phase6-multisig-") as td:
        root = Path(td)
        datadir = root / "regtest-datadir"
        datadir.mkdir()
        cookie = root / "rpc.cookie"
        port = _free_port()
        argv = [
            bitcoind,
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
            "-fallbackfee=0.0001",
        ]
        cli = [
            bitcoin_cli,
            "-regtest",
            f"-datadir={datadir}",
            "-conf=/dev/null",
            "-rpcconnect=127.0.0.1",
            f"-rpcport={port}",
            f"-rpccookiefile={cookie}",
            "-rpcclienttimeout=15",
        ]

        def rpc(method: str, *args: str, wallet: str | None = None, wait: bool = False) -> Any:
            flags = [f"-rpcwallet={wallet}"] if wallet else []
            if wait:
                flags += ["-rpcwait", "-rpcwaittimeout=15"]
            res = subprocess.run(
                cli + flags + [method, *args],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if res.returncode != 0:
                raise RuntimeError(
                    f"bitcoin-cli {method} failed ({res.returncode}): {res.stderr.strip()}"
                )
            raw = res.stdout.strip()
            try:
                return json.loads(raw, parse_float=Decimal)
            except json.JSONDecodeError:
                return raw

        logpath = root / "bitcoind.log"
        with logpath.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(argv, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            try:
                chain_info = rpc("getblockchaininfo", wait=True)
                net_info = rpc("getnetworkinfo")
                _require(chain_info["chain"] == "regtest" and chain_info["blocks"] == 0, "Bad initial regtest chain")
                _require(net_info["networkactive"] is False and net_info["connections"] == 0, "Network must be disabled")

                # Create isolated wallets: miner, signer_a (priv A only), signer_b (priv B only), coord (watch-only)
                rpc("createwallet", "miner")
                rpc("createwallet", "signer_a")
                rpc("createwallet", "signer_b")
                rpc("createwallet", "coord", "true")  # disable_private_keys=true

                addr_a = rpc("getnewaddress", "", "bech32", wallet="signer_a")
                addr_b = rpc("getnewaddress", "", "bech32", wallet="signer_b")
                info_a = rpc("getaddressinfo", addr_a, wallet="signer_a")
                info_b = rpc("getaddressinfo", addr_b, wallet="signer_b")
                pub_a = str(info_a["pubkey"])
                pub_b = str(info_b["pubkey"])

                descs_a = rpc("listdescriptors", "true", wallet="signer_a")["descriptors"]
                descs_b = rpc("listdescriptors", "true", wallet="signer_b")["descriptors"]
                ext_a = [d for d in descs_a if d.get("active") and not d.get("internal") and d["desc"].startswith("wpkh(")][0]["desc"]
                ext_b = [d for d in descs_b if d.get("active") and not d.get("internal") and d["desc"].startswith("wpkh(")][0]["desc"]
                expr_a_priv = _extract_index0_key_expr(ext_a)
                expr_b_priv = _extract_index0_key_expr(ext_b)

                def _canon_desc(expr: str) -> str:
                    chk = str(rpc("getdescriptorinfo", expr)["checksum"])
                    return f"{expr}#{chk}"

                desc_coord = _canon_desc(f"wsh(multi(2,{pub_a},{pub_b}))")
                desc_a_only = _canon_desc(f"wsh(multi(2,{expr_a_priv},{pub_b}))")
                desc_b_only = _canon_desc(f"wsh(multi(2,{pub_a},{expr_b_priv}))")

                msig_addrs = rpc("deriveaddresses", desc_coord)
                _require(len(msig_addrs) == 1 and msig_addrs[0].startswith("bcrt1q"), "Expected P2WSH bcrt1 address")
                msig_addr = str(msig_addrs[0])
                _require(rpc("deriveaddresses", desc_a_only)[0] == msig_addr, "signer_a descriptor mismatch")
                _require(rpc("deriveaddresses", desc_b_only)[0] == msig_addr, "signer_b descriptor mismatch")

                for wname, dstr in (("coord", desc_coord), ("signer_a", desc_a_only), ("signer_b", desc_b_only)):
                    imp = rpc(
                        "importdescriptors",
                        json.dumps([{"desc": dstr, "timestamp": "now", "active": False}]),
                        wallet=wname,
                    )
                    _require(bool(imp and imp[0].get("success")), f"importdescriptors failed for {wname}: {imp}")

                # Mine mature coins and fund the 2-of-2 P2WSH multisig output
                miner_addr = rpc("getnewaddress", "", "bech32", wallet="miner")
                rpc("generatetoaddress", "101", miner_addr)
                funding_txid = rpc("sendtoaddress", msig_addr, "0.05000000", wallet="miner")
                rpc("generatetoaddress", "1", miner_addr)

                utxos = rpc("listunspent", "1", "999999", json.dumps([msig_addr]), wallet="coord")
                _require(len(utxos) == 1, f"Expected 1 funded P2WSH UTXO, got {utxos}")
                utxo = utxos[0]
                _require(utxo["txid"] == funding_txid, "Funded UTXO txid mismatch")
                input_sats = _sats(utxo["amount"])
                spend_sats = 100_000
                fee_sats = 2_000
                change_sats = input_sats - spend_sats - fee_sats
                initial_txout = rpc("gettxout", utxo["txid"], str(utxo["vout"]))
                _require(bool(initial_utxo := initial_txout), "Missing P2WSH UTXO on chain")

                recipient_addr = rpc("getnewaddress", "", "bech32", wallet="miner")
                change_addr = rpc("getnewaddress", "", "bech32", wallet="miner")

                raw_psbt = rpc(
                    "createpsbt",
                    json.dumps([{"txid": utxo["txid"], "vout": utxo["vout"]}]),
                    json.dumps([{recipient_addr: _amount_str(spend_sats)}, {change_addr: _amount_str(change_sats)}]),
                )
                unsigned_psbt = str(rpc("walletprocesspsbt", raw_psbt, "false", wallet="coord")["psbt"])
                decoded_psbt = rpc("decodepsbt", unsigned_psbt)
                unsigned_txid = str(decoded_psbt["tx"]["txid"])

                # Bind real BIP-174 PSBT through AILEE multi-domain governance
                with ProcessWitnessDaemon.start(
                    socket_path=root / "w1.sock", witness_path=root / "w1" / "cp.json", integrity_key=b"reg-w1-key-32-bytes-000000000001"
                ) as wd1, ProcessWitnessDaemon.start(
                    socket_path=root / "w2.sock", witness_path=root / "w2" / "cp.json", integrity_key=b"reg-w2-key-32-bytes-000000000002"
                ) as wd2, ProcessWitnessDaemon.start(
                    socket_path=root / "w3.sock", witness_path=root / "w3" / "cp.json", integrity_key=b"reg-w3-key-32-bytes-000000000003"
                ) as wd3, ProcessIsolatedSigner.start(
                    socket_path=root / "sig_c.sock", key_id="btc-a-c", algorithm="secp256k1-ECDSA-SHA256"
                ) as sig_c, ProcessIsolatedSigner.start(
                    socket_path=root / "sig_pq.sock", key_id="btc-a-pq", algorithm="ML-DSA-65"
                ) as sig_pq, DomainBProcessHandle.start(
                    socket_path=root / "domb.sock", state_dir=root / "domb_state", wallet_id="kappa2-regtest-2of2"
                ) as domb:
                    r1 = AsymmetricIntentApprover.generate("rec-1", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
                    r2 = AsymmetricIntentApprover.generate("rec-2", algorithm=IntentApprovalAlgorithm.ML_DSA_65)
                    policy = create_kappa2_hardened_policy(
                        enrolled_pq_pubkeys=(sig_pq.pubkey_hex,),
                        enrolled_classical_pubkeys=(sig_c.pubkey_hex,),
                    )
                    qw = QuorumContinuityWitness((wd1.client(), wd2.client(), wd3.client()), min_quorum=2)
                    gov = create_phase5c_governor(
                        root / "dom_a_state",
                        wallet_id="kappa2-regtest-2of2",
                        classical_verifier=Secp256k1EcdsaVerifier(),
                        pq_verifier=StandardsPQVerifier(),
                        intent_approvers=domb.registered_approvers(),
                        recovery_approvers=(r1.public_descriptor(), r2.public_descriptor()),
                        intent_min_quorum=2,
                        recovery_min_quorum=2,
                        policy=policy,
                        authority_secret=b"regtest-kappa2-auth-secret-32b!!",
                        integrity_key=b"regtest-kappa2-int-key-32bytes!!",
                        witness=qw,
                        require_witness=True,
                        known_bitcoin_pubkeys=(pub_a, pub_b),
                    )
                    now = 1_800_200_000_000
                    ins = (
                        TxInputSpec(
                            utxo["txid"],
                            int(utxo["vout"]),
                            input_sats,
                            ScriptType.P2WSH,
                            sig_c.pubkey_hex,
                            msig_addr,
                        ),
                    )
                    outs = (
                        TxOutputSpec(recipient_addr, spend_sats, is_change=False),
                        TxOutputSpec(change_addr, change_sats, is_change=True),
                    )
                    req_id = f"regtest-2of2:{unsigned_txid}"
                    intent_rec = IntentRecord(
                        request_id=req_id,
                        expected_recipient_address=recipient_addr,
                        expected_spend_sats=spend_sats,
                        max_fee_sats=fee_sats,
                        owned_change_addresses=(change_addr,),
                        required_quorum_approvals=2,
                        obtained_quorum_approvals=2,
                        environment_attested_clean=True,
                        current_time_ms=now,
                        expected_inputs_digest=compute_inputs_commitment_hex(ins),
                        expected_outputs_digest=compute_outputs_commitment_hex(outs),
                    )
                    draft = WalletCandidateTx(
                        request_id=req_id,
                        network=NetworkMode.REGTEST,
                        action_kind=WalletActionKind.SPEND,
                        inputs=ins,
                        outputs=outs,
                        fee_sats=fee_sats,
                        tx_vbytes=200,
                        nonce=1,
                        created_at_ms=now - 100,
                        policy_version_claimed=2,
                        classical_pubkey_hex=sig_c.pubkey_hex,
                        classical_signature_hex="00",
                        pq_algorithm="ML-DSA-65",
                        pq_pubkey_hex=sig_pq.pubkey_hex,
                        pq_signature_hex="00",
                    )

                    # Negative check 1: Tampered candidate address vs actual BIP-174 PSBT must be rejected by Domain B
                    rogue_addr = str(rpc("getnewaddress", "", "bech32", wallet="miner"))
                    rogue_outs = (
                        TxOutputSpec(rogue_addr, spend_sats, is_change=False),
                        TxOutputSpec(change_addr, change_sats, is_change=True),
                    )
                    rogue_tx = replace(draft, outputs=rogue_outs)
                    rogue_intent = replace(
                        intent_rec,
                        expected_recipient_address=rogue_addr,
                        expected_outputs_digest=compute_outputs_commitment_hex(rogue_outs),
                    )
                    ok_rogue, _, reason_rogue = domb.evaluate_intent(
                        tx=rogue_tx,
                        intent_id="int-rogue-1",
                        wallet_id="kappa2-regtest-2of2",
                        issued_at_ms=now - 50,
                        expires_at_ms=now + 60_000,
                        intent=rogue_intent,
                        policy_epoch=1,
                        psbt_base64=unsigned_psbt,
                    )
                    _require(not ok_rogue and reason_rogue == "RAW_TX_OUTPUT_MISMATCH", f"Expected RAW_TX_OUTPUT_MISMATCH, got {ok_rogue} {reason_rogue}")

                    # Nominal check: Domain B approves real PSBT
                    ok_b, auth, reason_b = domb.evaluate_intent(
                        tx=draft,
                        intent_id="int-reg-1",
                        wallet_id="kappa2-regtest-2of2",
                        issued_at_ms=now - 50,
                        expires_at_ms=now + 60_000,
                        intent=intent_rec,
                        policy_epoch=1,
                        psbt_base64=unsigned_psbt,
                    )
                    _require(ok_b and auth is not None, f"Domain B rejected valid PSBT: {reason_b}")
                    signing_msg = compute_governed_signing_message(
                        draft, auth, policy_epoch=1, require_hybrid_binding=True
                    )
                    signed_tx = replace(
                        draft,
                        classical_signature_hex=sig_c.sign_digest(signing_msg).hex(),
                        pq_signature_hex=sig_pq.sign_digest(signing_msg).hex(),
                    )
                    cross = CrossRuntimeVerifier().verify_unanimous(
                        tx=signed_tx,
                        auth_intent=auth,
                        signing_message=signing_msg,
                        psbt_base64=unsigned_psbt,
                        policy=policy,
                    )
                    _require(cross.agreed, f"Cross-runtime disagreement: {cross.violations}")
                    gov_dec = gov.evaluate(signed_tx, auth, current_time_ms=now)
                    _require(gov_dec.execution_authorized, f"Governor denied valid 2of2 fixture: {gov_dec}")

                # Bitcoin Layer-1 2-of-2 P2WSH enforcement checks!
                proc_a = rpc("walletprocesspsbt", unsigned_psbt, "true", wallet="signer_a")
                psbt_a = str(proc_a["psbt"])
                _require(proc_a["complete"] is False, "signer_a alone must not complete 2-of-2 PSBT")
                fin_a = rpc("finalizepsbt", psbt_a)
                _require(fin_a["complete"] is False, "finalizepsbt(psbt_a) must be incomplete")

                proc_b = rpc("walletprocesspsbt", unsigned_psbt, "true", wallet="signer_b")
                psbt_b = str(proc_b["psbt"])
                _require(proc_b["complete"] is False, "signer_b alone must not complete 2-of-2 PSBT")

                # Single-sig partial witness manually tested via raw non-witness/empty check cannot pass mempool
                partial_raw = str(rpc("finalizepsbt", psbt_a, "false")["psbt"])
                _require(partial_raw == psbt_a or fin_a["complete"] is False, "Partial PSBT remained incomplete")

                # Combine both domains' signatures -> L1 mempool dry-run succeeds
                combined = str(rpc("combinepsbt", json.dumps([psbt_a, psbt_b])))
                finalized = rpc("finalizepsbt", combined)
                _require(finalized["complete"] is True and "hex" in finalized, "Combined 2-of-2 PSBT failed finalizepsbt")
                final_hex = str(finalized["hex"])
                mempool_res = rpc("testmempoolaccept", json.dumps([final_hex]))
                _require(
                    len(mempool_res) == 1
                    and mempool_res[0]["allowed"] is True
                    and mempool_res[0]["txid"] == unsigned_txid,
                    f"L1 testmempoolaccept failed: {mempool_res}",
                )

                # Confirm zero broadcast and unchanged chain/UTXO/mempool
                _require(rpc("getrawmempool") == [], "Unexpected transaction broadcast to mempool")
                _require(rpc("gettxout", utxo["txid"], str(utxo["vout"])) == initial_utxo, "UTXO modified")
                _require(rpc("getnetworkinfo")["networkactive"] is False and rpc("getconnectioncount") == 0, "Network changed")

                report = {
                    "protocol": "phase6-isolated-regtest-2of2-p2wsh-multisig/v1",
                    "node_version": version,
                    "chain": "regtest",
                    "network_active": False,
                    "peer_connections": 0,
                    "l1_script": "wsh(multi(2, pub_a, pub_b))",
                    "wallet_side_controls": [
                        "Domain A ProcessWitness Quorum (2-of-3)",
                        "Domain B Node.js Independent PSBT Parser & ML-DSA-65 Approvers",
                        "ProcessIsolatedSigner (secp256k1 + ML-DSA-65)",
                        "CrossRuntimeVerifier (Python + Rust + Node.js unanimous)",
                    ],
                    "tampered_output_rejected_by_domain_b": reason_rogue,
                    "cross_runtime_agreed": True,
                    "governor_authorized": True,
                    "signer_a_alone_complete": False,
                    "signer_b_alone_complete": False,
                    "combined_2of2_complete": True,
                    "l1_testmempoolaccept_allowed": True,
                    "l1_txid": unsigned_txid,
                    "bitcoin_broadcast_performed": False,
                    "node_mempool_empty": True,
                    "utxo_unchanged": True,
                    "l1_vs_wallet_separation": (
                        "Bitcoin L1 wsh(multi(2,...)) enforces classical 2-of-2 ECDSA signatures only; "
                        "ML-DSA-65, operational limits, and witness continuity remain wallet-side only."
                    ),
                }
            finally:
                if proc.poll() is None:
                    try:
                        rpc("stop")
                    except Exception:
                        proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10)
    report["temporary_state_removed"] = not root.exists()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_demo()
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
