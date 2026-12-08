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
