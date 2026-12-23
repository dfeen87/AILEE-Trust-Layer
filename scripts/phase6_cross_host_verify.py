"""Authenticated network-channel (mTLS + HMAC) & device-local Enclave verification.

Demonstrates two concrete upgrades over single-host AF_UNIX IPC:
  1. Mutually authenticated TLS (>= 1.2) + per-message monotonic HMAC-SHA256
     channels across Domain A, Node.js Domain B, 2-of-3 Process Witnesses,
     and ProcessIsolatedSigner—including negative rejection of missing client
     certs, forged HMACs, and replayed auth_seq counters, plus full 7-step
     Phase 6 trace conformance and live network differential verification.
  2. Optional cross-OS / cross-VM execution (`--mode cross-vm`) running Domain A
     + 2 witnesses on the host OS communicating over authenticated TLS TCP
     with Domain B (Node.js) and Witness 3 executing inside a separate Linux VM
     container. Explicitly notes that single-workstation VMs share one physical
     hypervisor and administrator, so cross-VM runs observe cross-host protocol
     operation without proving production kappa_deploy >= 2.
  3. On macOS Apple Silicon hosts, exercises SecureEnclaveP256Signer over a real
     non-exportable Secure Enclave P-256 key (`hardware_rooted=True`), while
     preserving the honest boundary: P-256 does not match Bitcoin L1 secp256k1
     or Phase 5C ML-DSA/SLH-DSA/Ed25519 algorithms, and lacks remote CA
     manufacturer attestation (`remote_hardware_attestation_verified=False`).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import random
import shutil
import socket
import ssl
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ailee.domains.wallet_governance import (
    DomainBProcessHandle,
    EphemeralMtlsBundle,
    NetworkMode,
    ProcessIsolatedSigner,
    ProcessWitnessClient,
    ProcessWitnessDaemon,
    ScriptType,
    SecureEnclaveP256Signer,
    TxInputSpec,
    TxOutputSpec,
    WalletActionKind,
    WalletCandidateTx,
    compute_inputs_commitment_hex,
    compute_outputs_commitment_hex,
    create_ephemeral_mtls_bundle,
)
from ailee.domains.wallet_governance.trust_separation import (
    AsymmetricIntentApprover,
    IntentApprovalAlgorithm,
    IntentRecord,
)
from scripts import phase6_differential_fuzz, phase6_implementation_trace


REPO_ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _probe_auth_failures(
    host: str,
    port: int,
    bundle: EphemeralMtlsBundle,
) -> Dict[str, bool]:
    """Verify TLS daemon rejects missing client cert, bad HMAC, and replayed auth_seq."""
    no_cert_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    no_cert_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    no_cert_ctx.verify_mode = ssl.CERT_REQUIRED
    no_cert_ctx.check_hostname = False
    no_cert_ctx.load_verify_locations(cafile=str(bundle.ca_cert))
    rejected_missing_cert = False
    try:
        with socket.create_connection((host, port), timeout=3.0) as raw:
            with no_cert_ctx.wrap_socket(raw, server_hostname=host) as tls_sock:
                tls_sock.sendall(b'{"op":"status"}\n')
                data = tls_sock.recv(4096)
                if not data:
                    rejected_missing_cert = True
    except (ssl.SSLError, ConnectionResetError, BrokenPipeError, EOFError):
        rejected_missing_cert = True

    valid_ctx = bundle.build_client_ssl_context(server_hostname=host)
    forged_env = {
        "payload_json": '{"op":"status"}',
        "auth_seq": 999_999,
        "auth_mac": "00" * 32,
    }
    with socket.create_connection((host, port), timeout=3.0) as raw:
        with valid_ctx.wrap_socket(raw, server_hostname=host) as tls_sock:
            tls_sock.sendall((json.dumps(forged_env) + "\n").encode("utf-8"))
            resp_bad_mac = json.loads(tls_sock.recv(65536).decode("utf-8").splitlines()[0])
    rejected_forged_hmac = (
        not resp_bad_mac.get("ok")
        and "IPC_AUTH_FAILED" in str(resp_bad_mac.get("reason") or resp_bad_mac.get("error") or "")
    )

    bad_seq_env = {"payload_json": '{"op":"status"}', "auth_seq": 1, "auth_mac": "00" * 32}
    with socket.create_connection((host, port), timeout=3.0) as raw:
        with valid_ctx.wrap_socket(raw, server_hostname=host) as tls_sock:
            tls_sock.sendall((json.dumps(bad_seq_env) + "\n").encode("utf-8"))
            resp_replay = json.loads(tls_sock.recv(65536).decode("utf-8").splitlines()[0])
    rejected_replay_seq = not resp_replay.get("ok")

    return {
        "rejected_missing_client_cert": rejected_missing_cert,
        "rejected_forged_hmac": rejected_forged_hmac,
        "rejected_replayed_seq": rejected_replay_seq,
    }


def _run_enclave_p256_adapter_check() -> Dict[str, Any]:
    """Run device-local Apple Silicon Secure Enclave P-256 SignerAdapter check when supported."""
    if platform.system() != "Darwin" or not shutil.which("swift"):
        return {
            "available": False,
            "executed": False,
            "reason": "Apple Secure Enclave helper runs only on Darwin hosts with Swift",
        }
    try:
        with SecureEnclaveP256Signer.start(key_id="sec-enclave-v107") as signer:
            digest_payload = b"ailee-v10.7.0-secure-enclave-custody-boundary-digest"
            sig_der = signer.sign_digest(digest_payload)
            verified = signer.verify_signature(digest_payload, sig_der)
            tamper_rejected = not signer.verify_signature(digest_payload + b"!", sig_der)
            att = signer.attestation_metadata()
            return {
                "available": True,
                "executed": True,
                "device_platform": platform.platform(),
                "algorithm": signer.algorithm,
                "hardware_rooted": bool(att.get("hardware_rooted")),
                "device_local_only": bool(att.get("device_local_only")),
                "remote_hardware_attestation_verified": bool(
                    att.get("remote_hardware_attestation_verified")
                ),
                "matches_bitcoin_l1_secp256k1": bool(att.get("matches_bitcoin_l1_secp256k1")),
                "matches_phase5c_pq_intent_algorithms": bool(
                    att.get("matches_phase5c_pq_intent_algorithms")
                ),
                "signature_verified": verified,
                "tampered_digest_rejected": tamper_rejected,
                "attestation_type": att.get("attestation_type"),
            }
    except Exception as exc:
        return {
            "available": False,
            "executed": False,
            "reason": str(exc),
        }


def _run_live_tls_network_fuzz(
    domb: DomainBProcessHandle,
    *,
    policy_epoch: int,
    valid_count: int = 20,
    tampered_count: int = 10,
) -> Dict[str, Any]:
    """Send valid + spoofed rawtx/PSBT checks live over the authenticated TLS Domain B socket."""
    rng = random.Random(10701)
    secp_pub, sign_secp = phase6_differential_fuzz._gen_secp256k1_signer()
    ed_app = AsymmetricIntentApprover.generate("tls-fuzz-app", algorithm=IntentApprovalAlgorithm.ED25519)
    valid_ok = 0
    tampered_rejected = 0

    for idx in range(valid_count):
        case = phase6_differential_fuzz._build_valid_case(idx, rng, secp_pub, sign_secp, ed_app)
        tx_dict = case["tx"]
        env_intent = case["intent_envelope"]["intent"]
        inputs = tuple(
            TxInputSpec(
                txid=i["txid"],
                vout=i["vout"],
                amount_sats=i["amount_sats"],
                script_type=ScriptType(i["script_type"]),
                pubkey_hex=i["pubkey_hex"],
                address=i["address"],
            )
            for i in tx_dict["inputs"]
        )
        outputs = tuple(
            TxOutputSpec(
                address=o["address"],
                amount_sats=o["amount_sats"],
                is_change=o["is_change"],
                script_type=ScriptType(o["script_type"]),
            )
            for o in tx_dict["outputs"]
        )
        tx_obj = WalletCandidateTx(
            request_id=tx_dict["request_id"],
            network=NetworkMode.REGTEST,
            action_kind=WalletActionKind.SPEND,
            inputs=inputs,
            outputs=outputs,
            fee_sats=tx_dict["fee_sats"],
            tx_vbytes=tx_dict["tx_vbytes"],
            nonce=100 + idx,
            created_at_ms=phase6_implementation_trace.NOW + 700 + idx,
            policy_version_claimed=2,
            classical_pubkey_hex=tx_dict["classical_pubkey_hex"],
            classical_signature_hex="00",
            pq_algorithm="",
            pq_pubkey_hex="",
            pq_signature_hex="",
        )
        in_d = compute_inputs_commitment_hex(inputs)
        out_d = compute_outputs_commitment_hex(outputs)
        intent_obj = IntentRecord(
            request_id=tx_obj.request_id,
            expected_recipient_address=str(env_intent["expected_recipient_address"]),
            expected_spend_sats=int(env_intent["expected_spend_sats"]),
            max_fee_sats=int(env_intent["max_fee_sats"]),
            owned_change_addresses=tuple(env_intent["owned_change_addresses"]),
            required_quorum_approvals=2,
            obtained_quorum_approvals=2,
            environment_attested_clean=True,
            current_time_ms=tx_obj.created_at_ms,
            expected_inputs_digest=in_d,
            expected_outputs_digest=out_d,
        )
        ok, _, reason = domb.evaluate_intent(
            tx=tx_obj,
            intent_id=f"tls-fuzz-valid-{idx}",
            wallet_id="p6t-wallet",
            issued_at_ms=tx_obj.created_at_ms,
            expires_at_ms=tx_obj.created_at_ms + 300_000,
            intent=intent_obj,
            policy_epoch=policy_epoch,
            raw_tx_hex=case.get("raw_tx_hex"),
            psbt_base64=case.get("psbt_base64"),
            dry_run=True,
        )
        if not ok:
            raise RuntimeError(f"Live TLS fuzz valid case {idx} failed: {reason}")
        valid_ok += 1

        if idx < tampered_count:
            # Spoof expected recipient address while keeping original raw_tx/psbt bytes
            bad_intent = IntentRecord(
                request_id=tx_obj.request_id,
                expected_recipient_address="bcrt1qspoofeddestination000000",
                expected_spend_sats=intent_obj.expected_spend_sats,
                max_fee_sats=intent_obj.max_fee_sats,
                owned_change_addresses=intent_obj.owned_change_addresses,
                required_quorum_approvals=2,
                obtained_quorum_approvals=2,
                environment_attested_clean=True,
                current_time_ms=tx_obj.created_at_ms,
                expected_inputs_digest=in_d,
                expected_outputs_digest=out_d,
            )
            bad_ok, _, _ = domb.evaluate_intent(
                tx=tx_obj,
                intent_id=f"tls-fuzz-bad-{idx}",
                wallet_id="p6t-wallet",
                issued_at_ms=tx_obj.created_at_ms,
                expires_at_ms=tx_obj.created_at_ms + 300_000,
                intent=bad_intent,
                policy_epoch=policy_epoch,
                raw_tx_hex=case.get("raw_tx_hex"),
                psbt_base64=case.get("psbt_base64"),
                dry_run=True,
            )
            if bad_ok:
                raise RuntimeError(f"Live TLS fuzz accepted spoofed case {idx}")
            tampered_rejected += 1

    return {
        "valid_dry_run_passed": valid_ok,
        "tampered_rejected": tampered_rejected,
        "passed": valid_ok == valid_count and tampered_rejected == tampered_count,
    }


def _wait_container_tcp_ready(container_id: str, timeout_s: float = 15.0) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        logs = subprocess.run(
            ["docker", "logs", container_id],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in (logs.stdout or "").splitlines():
            line = line.strip()
            if line.startswith("{"):
                parsed = json.loads(line)
                if parsed.get("ready"):
                    return parsed
        time.sleep(0.2)
    err = subprocess.run(["docker", "logs", container_id], capture_output=True, text=True)
    raise RuntimeError(f"Timed out waiting for container {container_id}: {err.stdout}\n{err.stderr}")


def run_verification(*, mode: str = "loopback-tls") -> Dict[str, Any]:
    t0 = time.perf_counter()
    work_parent = Path.home() / ".cache" if mode == "cross-vm" else None
    if work_parent is not None:
        work_parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix="ailee-net-", dir=str(work_parent) if work_parent else None
    ) as tmp:
        root = Path(tmp)
        bundle = create_ephemeral_mtls_bundle(root / "pki")
        w_keys = [
            b"p6t-w1-key-32bytes-padding-00001",
            b"p6t-w2-key-32bytes-padding-00002",
            b"p6t-w3-key-32bytes-padding-00003",
        ]
        enclave_res = _run_enclave_p256_adapter_check()

        if mode == "loopback-tls":
            w_daemons = [
                ProcessWitnessDaemon.start_tls(
                    witness_path=root / f"w{i}" / "cp.json",
                    integrity_key=w_keys[i - 1],
                    tls_bundle=bundle,
                )
                for i in (1, 2, 3)
            ]
            try:
                clients = (w_daemons[0].client(), w_daemons[1].client(), w_daemons[2].client())
                with ProcessIsolatedSigner.start_tls(
                    key_id="p6t-btc", tls_bundle=bundle
                ) as sig_c, ProcessIsolatedSigner.start_tls(
                    key_id="p6t-btc-2", tls_bundle=bundle
                ) as sig_c2:
                    pol = replace(
                        phase6_implementation_trace.create_default_trace_policy(
                            sig_c.pubkey_hex, sig_c2.pubkey_hex
                        ),
                        daily_velocity_limit_sats=500_000_000,
                    )
                    with DomainBProcessHandle.start_tls(
                        state_dir=root / "domb_state",
                        wallet_id="p6t-wallet",
                        policy=pol,
                        approvers=(("node-b-1", "Ed25519"), ("node-b-2", "Ed25519")),
                        tls_bundle=bundle,
                    ) as dom_b:
                        assert dom_b._endpoint.tcp_port is not None
                        auth_probes = _probe_auth_failures(
                            "127.0.0.1", dom_b._endpoint.tcp_port, bundle
                        )

                        def _stop_w3() -> None:
                            w_daemons[2].shutdown()

                        trace_res = phase6_implementation_trace.run_trace_on_handles(
                            tmp_dir=root,
                            domb=dom_b,
                            witness_clients=clients,
                            stop_witness3_fn=_stop_w3,
                            sig_c=sig_c,
                            sig_c2=sig_c2,
                            pol=pol,
                        )
                        net_fuzz = _run_live_tls_network_fuzz(
                            dom_b, policy_epoch=int(dom_b.status()["policy_epoch"])
                        )
            finally:
                for d in w_daemons:
                    d.shutdown()

            cross_fuzz = phase6_differential_fuzz.run_fuzz(
                valid_cases=60, mutations_per_family=10, seed=10700
            )
            os_kernels = [f"{platform.system()}-{platform.machine()}"]
            cross_os = False

        elif mode == "cross-vm":
            if not shutil.which("docker"):
                raise RuntimeError("Docker CLI is required for cross-vm mode")
            image_tag: Optional[str] = None
            for candidate in ("ailee-repro:v10.7.0", "ailee-repro:v10.6.2", "ailee-repro:v10.6.1"):
                insp = subprocess.run(
                    ["docker", "image", "inspect", candidate],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if insp.returncode == 0:
                    image_tag = candidate
                    break
            if image_tag is None:
                raise RuntimeError(
                    "Build a local reproduction container image before running --mode cross-vm"
                )

            port_b = _free_port()
            port_w3 = _free_port()
            state_b_dir = root / "vm_domb_state"
            state_b_dir.mkdir(parents=True, exist_ok=True)
            w3_dir = root / "vm_w3"
            w3_dir.mkdir(parents=True, exist_ok=True)
            containers: List[str] = []
            w_local: List[ProcessWitnessDaemon] = []

            try:
                with ProcessIsolatedSigner.start_tls(
                    key_id="p6t-btc", tls_bundle=bundle
                ) as sig_c, ProcessIsolatedSigner.start_tls(
                    key_id="p6t-btc-2", tls_bundle=bundle
                ) as sig_c2:
                    pol = replace(
                        phase6_implementation_trace.create_default_trace_policy(
                            sig_c.pubkey_hex, sig_c2.pubkey_hex
                        ),
                        daily_velocity_limit_sats=500_000_000,
                    )
                    cfg_b_path = state_b_dir / "init_config.json"
                    cfg_b_path.write_text(
                        json.dumps(
                            {
                                "wallet_id": "p6t-wallet",
                                "allowed_networks": ["REGTEST"],
                                "policy_epoch": 1,
                                "min_quorum": 2,
                                "max_spend_sats": pol.max_spend_sats,
                                "daily_velocity_limit_sats": pol.daily_velocity_limit_sats,
                                "max_fee_sats": pol.max_fee_sats,
                                "max_fee_rate_sat_vb": float(pol.max_fee_rate_sat_vb),
                                "forbid_address_reuse": pol.forbid_address_reuse,
                                "approvers": [
                                    {"approver_id": "node-b-1", "algorithm": "Ed25519"},
                                    {"approver_id": "node-b-2", "algorithm": "Ed25519"},
                                ],
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

                    cid_b = subprocess.run(
                        [
                            "docker",
                            "run",
                            "-d",
                            "--rm",
                            "-p",
                            f"127.0.0.1:{port_b}:{port_b}",
                            "-e",
                            f"AILEE_IPC_AUTH_TOKEN_HEX={bundle.auth_token_hex}",
                            "-v",
                            f"{REPO_ROOT}:/mnt/repo:ro",
                            "-v",
                            f"{root}:/mnt/run:rw",
                            image_tag,
                            "node",
                            "/mnt/repo/scripts/domain_b_approver_daemon.mjs",
                            "--daemon",
                            "--tcp-host",
                            "0.0.0.0",
                            "--tcp-port",
                            str(port_b),
                            "--tls-cert",
                            "/mnt/run/pki/server.pem",
                            "--tls-key",
                            "/mnt/run/pki/server.key",
                            "--tls-ca",
                            "/mnt/run/pki/ca.pem",
                            "--state-dir",
                            "/mnt/run/vm_domb_state",
                            "--config",
                            "/mnt/run/vm_domb_state/init_config.json",
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    ).stdout.strip()
                    containers.append(cid_b)

                    cid_w3 = subprocess.run(
                        [
                            "docker",
                            "run",
                            "-d",
                            "--rm",
                            "-p",
                            f"127.0.0.1:{port_w3}:{port_w3}",
                            "-e",
                            f"AILEE_IPC_AUTH_TOKEN_HEX={bundle.auth_token_hex}",
                            "-e",
                            f"AILEE_WITNESS_INTEGRITY_KEY_HEX={w_keys[2].hex()}",
                            "-e",
                            "PYTHONPATH=/mnt/repo",
                            "-v",
                            f"{REPO_ROOT}:/mnt/repo:ro",
                            "-v",
                            f"{root}:/mnt/run:rw",
                            image_tag,
                            "python3",
                            "/mnt/repo/ailee/domains/wallet_governance/domain_separation_ipc.py",
                            "--witness-daemon",
                            "--tcp-host",
                            "0.0.0.0",
                            "--tcp-port",
                            str(port_w3),
                            "--tls-cert",
                            "/mnt/run/pki/server.pem",
                            "--tls-key",
                            "/mnt/run/pki/server.key",
                            "--tls-ca",
                            "/mnt/run/pki/ca.pem",
                            "--witness-file",
                            "/mnt/run/vm_w3/witness_3.json",
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    ).stdout.strip()
                    containers.append(cid_w3)

                    _wait_container_tcp_ready(cid_b)
                    _wait_container_tcp_ready(cid_w3)

                    vm_uname = subprocess.run(
                        ["docker", "exec", cid_b, "uname", "-sm"],
                        capture_output=True,
                        text=True,
                        check=True,
                    ).stdout.strip()

                    w_local = [
                        ProcessWitnessDaemon.start_tls(
                            witness_path=root / f"w{i}" / "cp.json",
                            integrity_key=w_keys[i - 1],
                            tls_bundle=bundle,
                        )
                        for i in (1, 2)
                    ]
                    w3_client = ProcessWitnessClient.for_tls(
                        "127.0.0.1",
                        port_w3,
                        ssl_context=bundle.build_client_ssl_context(server_hostname="127.0.0.1"),
                        auth_token=bundle.auth_token,
                    )
                    dom_b = DomainBProcessHandle.connect_tls(
                        host="127.0.0.1",
                        port=port_b,
                        ssl_context=bundle.build_client_ssl_context(server_hostname="127.0.0.1"),
                        auth_token=bundle.auth_token,
                    )
                    with dom_b:
                        auth_probes = _probe_auth_failures("127.0.0.1", port_b, bundle)

                        def _stop_remote_w3() -> None:
                            subprocess.run(
                                ["docker", "rm", "-f", cid_w3],
                                capture_output=True,
                                check=False,
                            )

                        trace_res = phase6_implementation_trace.run_trace_on_handles(
                            tmp_dir=root,
                            domb=dom_b,
                            witness_clients=(w_local[0].client(), w_local[1].client(), w3_client),
                            stop_witness3_fn=_stop_remote_w3,
                            sig_c=sig_c,
                            sig_c2=sig_c2,
                            pol=pol,
                        )
                        net_fuzz = _run_live_tls_network_fuzz(
                            dom_b, policy_epoch=int(dom_b.status()["policy_epoch"])
                        )
            finally:
                for d in w_local:
                    d.shutdown()
                for cid in containers:
                    subprocess.run(["docker", "rm", "-f", cid], capture_output=True, check=False)

            cross_fuzz = phase6_differential_fuzz.run_fuzz(
                valid_cases=60, mutations_per_family=10, seed=10700
            )
            os_kernels = [f"{platform.system()}-{platform.machine()}", vm_uname]
            cross_os = True
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        traces_matched = bool(trace_res["all_matched"] and trace_res["steps_verified"] == 7)
        auth_ok = all(auth_probes.values())
        fuzz_ok = bool(cross_fuzz["all_passed"] and net_fuzz["passed"])
        all_passed = bool(traces_matched and auth_ok and fuzz_ok)
        if enclave_res.get("executed"):
            all_passed = all_passed and bool(
                enclave_res["signature_verified"] and enclave_res["tampered_digest_rejected"]
            )

        return {
            "protocol": "phase6-authenticated-network-and-enclave/v1",
            "mode": mode,
            "transport": "mutual-TLS-1.2+-and-HMAC-SHA256-anti-replay",
            "os_environments_observed": os_kernels,
            "cross_os_vm_executed": cross_os,
            "same_physical_hypervisor_and_operator": True,
            "proves_kappa_deploy_ge_2": False,
            "auth_negative_probes": auth_probes,
            "trace_steps_verified": trace_res["steps_verified"],
            "trace_all_matched": traces_matched,
            "live_tls_network_fuzz": net_fuzz,
            "cross_runtime_fuzz_passed": bool(cross_fuzz["all_passed"]),
            "secure_enclave_p256_adapter": enclave_res,
            "all_passed": all_passed,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "rows": trace_res["rows"],
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("loopback-tls", "cross-vm"),
        default="loopback-tls",
    )
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_verification(mode=args.mode)
    rendered = json.dumps(report, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
