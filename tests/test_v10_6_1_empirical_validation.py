# Copyright (c) Don Michael Feeney Jr.
# Licensed under the MIT License.
"""Empirical validation tests for v10.6.1: dependency hypergraph cuts,
cross-runtime differential fuzzing, parser fail-closed edge cases, and
direct Phase 6 SMT trace conformance.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import pytest

from ailee.domains.wallet_governance.domain_separation_ipc import (
    NODE_DAEMON_SCRIPT,
    find_rust_verifier_binary,
)


def _has_secp256k1_backend() -> bool:
    return (
        importlib.util.find_spec("cryptography") is not None
        or importlib.util.find_spec("ecdsa") is not None
    )


def _has_ed25519_verify_backend() -> bool:
    return (
        importlib.util.find_spec("cryptography") is not None
        or shutil.which("openssl") is not None
    )


def _has_node_and_rust() -> bool:
    return shutil.which("node") is not None and find_rust_verifier_binary() is not None


def _has_z3() -> bool:
    return any(
        cand is not None and Path(cand).is_file()
        for cand in (
            shutil.which("z3"),
            "/opt/homebrew/bin/z3",
            "/usr/local/bin/z3",
            "/usr/bin/z3",
        )
    )


def test_dependency_hypergraph_cut_solver_and_non_transitivity():
    from scripts import phase6_hypergraph_cut

    res = phase6_hypergraph_cut.run_analysis()
    assert res["all_expected_cuts_matched"] is True
    nt = res["non_transitivity_check"]
    assert nt["u_rel_v"] is True
    assert nt["v_rel_w"] is True
    assert nt["u_rel_w"] is False
    assert nt["is_transitive"] is False
    assert res["summary_cuts"] == {
        "v10_5_baseline_shared_host": 1,
        "v10_6_localhost_ipc_full": 1,
        "v10_6_localhost_pruned_protocol": 2,
        "target_separated_deployment": 2,
        "diagnostic_shared_cloud_iam_collapse": 1,
    }


@pytest.mark.skipif(
    not (shutil.which("node") is not None and NODE_DAEMON_SCRIPT.is_file()),
    reason="Requires Node.js runtime and Domain B daemon script",
)
def test_node_psbt_and_rawtx_parser_fail_closed_edge_cases():
    node_bin = shutil.which("node")
    assert node_bin is not None
    edge_cases = [
        {
            "tx": {
                "network": "REGTEST",
                "action_kind": "SPEND",
                "request_id": "edge-unsafe-int",
                "nonce": 1,
                "created_at_ms": 1800000000000,
                "policy_version_claimed": 2,
                "fee_sats": 1000,
                "tx_vbytes": 200,
                "inputs": [
                    {
                        "txid": "aa" * 32,
                        "vout": 0,
                        "amount_sats": (1 << 53) + 5,
                        "script_type": "P2WPKH_UNEXPOSED",
                        "address": "bcrt1qyy6nh65g",
                    }
                ],
                "outputs": [
                    {
                        "address": "bcrt1qyy6nh65g",
                        "amount_sats": (1 << 53) + 5 - 1000,
                        "is_change": False,
                        "script_type": "P2WPKH_UNEXPOSED",
                    }
                ],
            }
        },
        {
            "tx": {
                "network": "REGTEST",
                "action_kind": "SPEND",
                "request_id": "edge-bad-hex",
                "nonce": 1,
                "created_at_ms": 1800000000000,
                "policy_version_claimed": 2,
                "fee_sats": 1000,
                "tx_vbytes": 200,
                "inputs": [
                    {
                        "txid": "aa" * 32,
                        "vout": 0,
                        "amount_sats": 10000,
                        "script_type": "P2WPKH_UNEXPOSED",
                        "address": "bcrt1qyy6nh65g",
                    }
                ],
                "outputs": [
                    {
                        "address": "bcrt1qyy6nh65g",
                        "amount_sats": 9000,
                        "is_change": False,
                        "script_type": "P2WPKH_UNEXPOSED",
                    }
                ],
            },
            "raw_tx_hex": "deadbeefzz",
        },
    ]
    ndjson = "".join(json.dumps(c) + "\n" for c in edge_cases)
    proc = subprocess.run(
        [node_bin, str(NODE_DAEMON_SCRIPT), "--verify-only", "--batch"],
        input=ndjson,
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[0]["ok"] is False and "invalid_input_amount_sats" in rows[0]["violations"]
    assert rows[1]["ok"] is False and any(v.startswith("raw_tx_parse_error:") for v in rows[1]["violations"])


@pytest.mark.skipif(
    not (_has_node_and_rust() and _has_secp256k1_backend() and _has_ed25519_verify_backend()),
    reason="Requires Node.js, Rust verifier binary, secp256k1, and Ed25519 verification backend",
)
def test_cross_runtime_differential_fuzz_bounded():
    from scripts import phase6_differential_fuzz

    rep = phase6_differential_fuzz.run_fuzz(valid_cases=60, mutations_per_family=10, seed=10601)
    assert rep["all_passed"] is True
    assert rep["valid_unanimous_ok"] == 60
    assert rep["valid_digest_mismatches"] == 0
    assert rep["cross_runtime_rejected_total"] == rep["mutated_cases"]
    assert rep["silent_false_accepts"] == 0


@pytest.mark.skipif(
    not (_has_z3() and _has_node_and_rust() and _has_secp256k1_backend() and _has_ed25519_verify_backend()),
    reason="Requires z3, Node.js, Rust verifier binary, secp256k1, and Ed25519 verification backend",
)
def test_phase6_kappa2_observed_trace_conformance():
    from scripts import phase6_implementation_trace

    rep = phase6_implementation_trace.run_trace()
    assert rep["all_matched"] is True
    assert rep["steps_verified"] == 7


@pytest.mark.skipif(
    not _has_z3(),
    reason="Requires z3 binary",
)
def test_deployment_gate_hypergraph_and_z3_modeled():
    from scripts import phase6_deploy_verify, phase6_hypergraph_cut

    hyp = phase6_hypergraph_cut.run_deployment_analysis()
    assert hyp["all_expected_cuts_matched"] is True
    assert hyp["summary_cuts"] == {
        "deploy_separated_isolated": 2,
        "deploy_diagnostic_shared_cloud_iam": 1,
        "deploy_diagnostic_shared_supply_chain": 1,
        "deploy_diagnostic_shared_admin": 1,
        "deploy_diagnostic_shared_hsm_vendor": 1,
    }

    dep = phase6_deploy_verify.run_verification()
    assert dep["all_passed"] is True
    assert dep["smt_passed"] is True
    assert dep["safety_unsat_count"] == 3 and dep["safety_total"] == 3
    assert dep["witness_sat_count"] == 7 and dep["witness_total"] == 7
    assert dep["checks"]["deploy_single_infra_fault_cannot_unauth_exec_or_rotate"] == "unsat"
    assert dep["checks"]["deploy_dual_host_fault_blocked_from_raw_l1_key_extraction"] == "unsat"
    assert dep["checks"]["deploy_collapse_shared_cloud_iam_cut_1"] == "sat"
    assert dep["checks"]["deploy_collapse_shared_supply_chain_cut_1"] == "sat"
    assert dep["checks"]["deploy_collapse_shared_admin_cut_1"] == "sat"
    assert dep["checks"]["deploy_collapse_shared_hsm_vendor_cut_1"] == "sat"


@pytest.mark.skipif(
    not (_has_z3() and _has_node_and_rust() and shutil.which("openssl") is not None),
    reason="Requires z3, node, Rust verifier binary, and openssl",
)
def test_authenticated_tls_network_channels_and_enclave_adapter():
    from scripts import phase6_cross_host_verify

    rep = phase6_cross_host_verify.run_verification(mode="loopback-tls")
    assert rep["all_passed"] is True
    assert rep["proves_kappa_deploy_ge_2"] is False
    assert rep["auth_negative_probes"] == {
        "rejected_missing_client_cert": True,
        "rejected_forged_hmac": True,
        "rejected_replayed_seq": True,
    }
    assert rep["trace_steps_verified"] == 7
    assert rep["trace_all_matched"] is True
    assert rep["live_tls_network_fuzz"]["passed"] is True
    assert rep["cross_runtime_fuzz_passed"] is True
