"""One-command empirical reproducibility runner for AILEE Trust Layer v10.7.0.

Executes Rust, Node.js, C++, Z3 formal models, dependency-hypergraph cut
enumeration, Phase 5E/5F/6 observed-trace conformance, cross-runtime Python /
Rust / Node.js differential fuzzing, Python test suites, optional TypeScript
checks, and offline Bitcoin Core regtest demonstrations without modifying
tracked files in benchmarks/.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _probe_version(cmd: List[str]) -> Optional[str]:
    if not shutil.which(cmd[0]):
        return None
    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = (proc.stdout or proc.stderr or "").strip().splitlines()
    return output[0].strip() if output else ""


def _run_step(
    name: str,
    cmd: List[str],
    *,
    cwd: Path = REPO_ROOT,
    env: Optional[Dict[str, str]] = None,
    json_artifact: Optional[Path] = None,
) -> Dict[str, Any]:
    started = time.perf_counter()
    full_env = dict(os_environ_base())
    if env:
        full_env.update(env)
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=full_env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = round(time.perf_counter() - started, 3)
    if proc.returncode != 0:
        # Keep pytest failure tracebacks as well as the final summary; a long
        # warnings section otherwise hides the actual cause in CI logs.
        output = (proc.stdout + "\n" + proc.stderr).strip().splitlines()
        failure_start = next((i for i, line in enumerate(output) if "=== FAILURES ===" in line or "=== ERRORS ===" in line), None)
        diagnostics = output[failure_start:failure_start + 180] + output[-30:] if failure_start is not None else output[-100:]
        raise RuntimeError(f"Step '{name}' failed (exit {proc.returncode}):\n" + "\n".join(diagnostics))
    payload: Dict[str, Any] = {
        "name": name,
        "command": " ".join(cmd),
        "elapsed_seconds": elapsed,
        "passed": True,
    }
    if json_artifact is not None and json_artifact.exists():
        payload["artifact_data"] = _load_json(json_artifact)
    return payload


def os_environ_base() -> Dict[str, str]:
    import os

    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    if repo_str not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}".rstrip(os.pathsep)
    return env


def _assert_equal(label: str, observed: Any, expected: Any) -> None:
    if observed != expected:
        raise AssertionError(
            f"Parity mismatch for {label}:\n  observed: {observed!r}\n  expected: {expected!r}"
        )


def run_reproduction(
    *,
    python_exe: str,
    valid_cases: int,
    mutations_per_family: int,
    seed: int,
    skip_full_pytest: bool,
    require_bitcoind: bool,
    require_ts: bool,
    require_cpp: bool,
) -> Dict[str, Any]:
    started_all = time.perf_counter()
    toolchain = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "rustc": _probe_version(["rustc", "--version"]),
        "cargo": _probe_version(["cargo", "--version"]),
        "node": _probe_version(["node", "--version"]),
        "z3": _probe_version(["z3", "-version"]),
        "openssl": _probe_version(["openssl", "version"]),
        "cmake": _probe_version(["cmake", "--version"]),
        "bitcoind": _probe_version(["bitcoind", "-version"]),
    }

    steps: List[Dict[str, Any]] = []
    parity_checks: Dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="ailee-repro-") as tmp:
        tmpdir = Path(tmp)

        # 1. Rust checks & locked verifier binary
        for step_name, cmd in [
            ("rust_fmt", ["cargo", "fmt", "--all", "--", "--check"]),
            (
                "rust_clippy",
                [
                    "cargo",
                    "clippy",
                    "--all-targets",
                    "--all-features",
                    "--locked",
                    "--",
                    "-D",
                    "warnings",
                ],
            ),
            (
                "rust_build_verifier",
                ["cargo", "build", "--bin", "ailee_commitment_check", "--locked"],
            ),
            ("rust_tests", ["cargo", "test", "--all-targets", "--locked", "--quiet"]),
        ]:
            steps.append(_run_step(step_name, cmd))

        # 2. JS & Python bytecode syntax checks
        steps.append(
            _run_step(
                "node_syntax",
                ["node", "--check", "scripts/domain_b_approver_daemon.mjs"],
            )
        )
        steps.append(
            _run_step(
                "python_compileall",
                [python_exe, "-m", "compileall", "-q", "ailee", "tests", "scripts"],
            )
        )

        # 3. C++ provenance build & CTest inside temporary directory
        if shutil.which("cmake") and shutil.which("ctest"):
            cpp_build = tmpdir / "cpp-build"
            steps.append(
                _run_step(
                    "cpp_cmake_configure",
                    [
                        "cmake",
                        "-S",
                        str(REPO_ROOT),
                        "-B",
                        str(cpp_build),
                        "-DCMAKE_BUILD_TYPE=Release",
                    ],
                )
            )
            steps.append(
                _run_step(
                    "cpp_cmake_build",
                    ["cmake", "--build", str(cpp_build), "--config", "Release"],
                )
            )
            steps.append(
                _run_step(
                    "cpp_ctest",
                    [
                        "ctest",
                        "--test-dir",
                        str(cpp_build),
                        "--build-config",
                        "Release",
                        "--output-on-failure",
                    ],
                )
            )
        elif require_cpp:
            raise RuntimeError("cmake and ctest are required when --require-cpp is set")
        else:
            steps.append({"name": "cpp_ctest", "skipped": True, "reason": "cmake missing"})

        # 4. TypeScript package verification when locked node_modules are staged
        ts_dir = REPO_ROOT / "packages" / "ailee-ts"
        if (ts_dir / "node_modules").exists():
            steps.append(_run_step("ts_typecheck", ["npm", "run", "typecheck"], cwd=ts_dir))
            steps.append(_run_step("ts_build", ["npm", "run", "build"], cwd=ts_dir))
            steps.append(_run_step("ts_test", ["npm", "test"], cwd=ts_dir))
        elif require_ts:
            raise RuntimeError("packages/ailee-ts/node_modules missing with --require-ts")
        else:
            steps.append(
                {
                    "name": "ts_package",
                    "skipped": True,
                    "reason": "packages/ailee-ts/node_modules not installed",
                }
            )

        # 5. Z3 formal models
        p5e_out = tmpdir / "phase5e_model.json"
        s5e = _run_step(
            "z3_phase5e_model",
            [python_exe, "scripts/phase5e_check_model.py", "--output", str(p5e_out)],
            json_artifact=p5e_out,
        )
        d5e = s5e.pop("artifact_data")
        _assert_equal("phase5e.all_expected", d5e["all_expected"], True)
        _assert_equal("phase5e.safety", d5e["safety_obligations_discharged"], 15)
        _assert_equal("phase5e.nonvacuity", d5e["nonvacuity_checks_satisfiable"], 3)
        parity_checks["z3_phase5e_model"] = True
        steps.append(s5e)

        p5f_out = tmpdir / "phase5f_model.json"
        s5f = _run_step(
            "z3_phase5f_cfr_model",
            [python_exe, "scripts/phase5f_verify_cfr.py", "--output", str(p5f_out)],
            json_artifact=p5f_out,
        )
        d5f = s5f.pop("artifact_data")
        a5f = _load_json(BENCHMARKS_DIR / "phase5f_cfr_hardened_results.json")
        _assert_equal("phase5f.all_expected", d5f["all_expected"], True)
        _assert_equal("phase5f.checks", d5f["checks"], a5f["checks"])
        parity_checks["z3_phase5f_cfr_model"] = True
        steps.append(s5f)

        p6_out = tmpdir / "phase6_model.json"
        s6 = _run_step(
            "z3_phase6_kappa2_model",
            [python_exe, "scripts/phase6_kappa2_verify.py", "--json-out", str(p6_out)],
            json_artifact=p6_out,
        )
        d6 = s6.pop("artifact_data")
        a6 = _load_json(BENCHMARKS_DIR / "phase6_kappa2_multidomain_results.json")
        _assert_equal("phase6.all_passed", d6["all_passed"], True)
        _assert_equal("phase6.checks", d6["checks"], a6["checks"])
        parity_checks["z3_phase6_kappa2_model"] = True
        steps.append(s6)

        # 6. Dependency-hypergraph cut solver
        hyp_out = tmpdir / "phase6_hypergraph_cuts.json"
        shyp = _run_step(
            "hypergraph_cut_solver",
            [python_exe, "scripts/phase6_hypergraph_cut.py", "--json-out", str(hyp_out)],
            json_artifact=hyp_out,
        )
        dhyp = shyp.pop("artifact_data")
        ahyp = _load_json(BENCHMARKS_DIR / "phase6_hypergraph_cuts.json")
        _assert_equal("hypergraph.all_expected", dhyp["all_expected_cuts_matched"], True)
        _assert_equal("hypergraph.non_transitivity", dhyp["non_transitivity_check"], ahyp["non_transitivity_check"])
        _assert_equal("hypergraph.summary_cuts", dhyp["summary_cuts"], ahyp["summary_cuts"])
        parity_checks["hypergraph_cut_solver"] = True
        steps.append(shyp)

        dep_out = tmpdir / "phase6_deployment_modeled.json"
        sdep = _run_step(
            "deployment_architecture_modeled",
            [python_exe, "scripts/phase6_deploy_verify.py", "--json-out", str(dep_out)],
            json_artifact=dep_out,
        )
        ddep = sdep.pop("artifact_data")
        adep = _load_json(BENCHMARKS_DIR / "phase6_deployment_modeled_results.json")
        _assert_equal("deploy.all_passed", ddep["all_passed"], True)
        _assert_equal("deploy.checks", ddep["checks"], adep["checks"])
        _assert_equal(
            "deploy.hypergraph_summary",
            ddep["hypergraph_deployment"]["summary_cuts"],
            adep["hypergraph_deployment"]["summary_cuts"],
        )
        parity_checks["deployment_architecture_modeled"] = True
        steps.append(sdep)

        # 7. Observed implementation traces (Phase 5E, 5F, 6)
        t5e_out = tmpdir / "trace5e.json"
        st5e = _run_step(
            "trace_phase5e",
            [python_exe, "scripts/phase5e_implementation_trace.py", "--output", str(t5e_out)],
            json_artifact=t5e_out,
        )
        dt5e = st5e.pop("artifact_data")
        _assert_equal("trace5e.exact_matches", dt5e["exact_matches"], 11)
        _assert_equal("trace5e.exact_total", dt5e["exact_total"], 11)
        _assert_equal("trace5e.untrusted_restart_contained", dt5e["untrusted_restart_contained"], True)
        parity_checks["trace_phase5e"] = True
        steps.append(st5e)

        t5f_out = tmpdir / "trace5f.json"
        st5f = _run_step(
            "trace_phase5f",
            [python_exe, "scripts/phase5f_implementation_trace.py", "--json-out", str(t5f_out)],
            json_artifact=t5f_out,
        )
        dt5f = st5f.pop("artifact_data")
        at5f = _load_json(BENCHMARKS_DIR / "phase5f_observed_transition_results.json")
        _assert_equal("trace5f.all_matched", dt5f["all_matched"], True)
        _assert_equal("trace5f.steps_verified", dt5f["steps_verified"], at5f["steps_verified"])
        _assert_equal(
            "trace5f.row_solvers",
            [(r["name"], r["matched"], r["solver"]) for r in dt5f["rows"]],
            [(r["name"], r["matched"], r["solver"]) for r in at5f["rows"]],
        )
        parity_checks["trace_phase5f"] = True
        steps.append(st5f)

        t6_out = tmpdir / "trace6.json"
        st6 = _run_step(
            "trace_phase6",
            [python_exe, "scripts/phase6_implementation_trace.py", "--json-out", str(t6_out)],
            json_artifact=t6_out,
        )
        dt6 = st6.pop("artifact_data")
        at6 = _load_json(BENCHMARKS_DIR / "phase6_observed_transition_results.json")
        _assert_equal("trace6.all_matched", dt6["all_matched"], True)
        _assert_equal("trace6.steps_verified", dt6["steps_verified"], at6["steps_verified"])
        _assert_equal("trace6.rows", dt6["rows"], at6["rows"])
        parity_checks["trace_phase6"] = True
        steps.append(st6)

        net_out = tmpdir / "phase6_cross_host_network.json"
        snet = _run_step(
            "authenticated_tls_network_and_enclave",
            [
                python_exe,
                "scripts/phase6_cross_host_verify.py",
                "--mode",
                "loopback-tls",
                "--json-out",
                str(net_out),
            ],
            json_artifact=net_out,
        )
        dnet = snet.pop("artifact_data")
        anet = _load_json(BENCHMARKS_DIR / "phase6_cross_host_network_results.json")
        _assert_equal("net.all_passed", dnet["all_passed"], True)
        _assert_equal("net.auth_negative_probes", dnet["auth_negative_probes"], anet["auth_negative_probes"])
        _assert_equal("net.trace_steps_verified", dnet["trace_steps_verified"], anet["trace_steps_verified"])
        _assert_equal("net.trace_all_matched", dnet["trace_all_matched"], True)
        _assert_equal("net.live_tls_network_fuzz", dnet["live_tls_network_fuzz"], anet["live_tls_network_fuzz"])
        _assert_equal("net.rows", dnet["rows"], anet["rows"])
        parity_checks["authenticated_tls_network_and_enclave"] = True
        steps.append(snet)

        # 8. Cross-runtime differential fuzzing
        fuzz_out = tmpdir / "fuzz.json"
        sfuzz = _run_step(
            "differential_fuzz",
            [
                python_exe,
                "scripts/phase6_differential_fuzz.py",
                "--valid-cases",
                str(valid_cases),
                "--mutations-per-family",
                str(mutations_per_family),
                "--seed",
                str(seed),
                "--json-out",
                str(fuzz_out),
            ],
            json_artifact=fuzz_out,
        )
        dfuzz = sfuzz.pop("artifact_data")
        _assert_equal("fuzz.all_passed", dfuzz["all_passed"], True)
        _assert_equal("fuzz.valid_unanimous_ok", dfuzz["valid_unanimous_ok"], valid_cases)
        _assert_equal("fuzz.valid_digest_mismatches", dfuzz["valid_digest_mismatches"], 0)
        _assert_equal(
            "fuzz.cross_runtime_rejected_total",
            dfuzz["cross_runtime_rejected_total"],
            12 * mutations_per_family,
        )
        _assert_equal("fuzz.silent_false_accepts", dfuzz["silent_false_accepts"], 0)
        if valid_cases == 400 and mutations_per_family == 50 and seed == 10601:
            afuzz = _load_json(BENCHMARKS_DIR / "phase6_differential_fuzz_results.json")
            _assert_equal("fuzz.mutation_families", dfuzz["mutation_families"], afuzz["mutation_families"])
        parity_checks["differential_fuzz"] = True
        steps.append(sfuzz)

        # 9. Focused & full pytest verification
        focused_pytest = [
            python_exe,
            "-m",
            "pytest",
            "-v",
            "tests/test_kappa2_multidomain_prototype.py",
            "tests/test_v10_6_1_empirical_validation.py",
            "tests/test_v10_5_cfr_remediation.py",
            "tests/test_wallet_persistent_containment_phase5c.py",
            "tests/test_wallet_trust_separation_phase5b.py",
            "tests/test_phase5d_implementation_conformance.py",
            "tests/test_phase5e_implementation_trace.py",
            "tests/test_release_metadata.py",
            "tests/test_governance_v1.py",
        ]
        steps.append(_run_step("pytest_phase5_phase6_focused", focused_pytest))
        if not skip_full_pytest:
            steps.append(_run_step("pytest_full_suite", [python_exe, "-m", "pytest", "-q"]))

        # 10. Isolated offline Bitcoin Core regtest demonstrations
        if shutil.which("bitcoind") and shutil.which("bitcoin-cli"):
            smoke_out = tmpdir / "regtest_smoke.json"
            ssmoke = _run_step(
                "regtest_isolated_smoke",
                [
                    python_exe,
                    "scripts/phase6_isolated_regtest_smoke.py",
                    "--psbt-check",
                    "--output",
                    str(smoke_out),
                ],
                json_artifact=smoke_out,
            )
            dsmoke = ssmoke.pop("artifact_data")
            _assert_equal("regtest_smoke.network_disabled", dsmoke["network_disabled_before_and_after"], True)
            _assert_equal("regtest_smoke.dry_run_allowed", dsmoke["isolated_node_dry_run_allowed"], True)
            _assert_equal("regtest_smoke.no_broadcast", dsmoke["bitcoin_broadcast_performed"], False)
            _assert_equal("regtest_smoke.stopped", dsmoke["fresh_child_stopped"], True)
            _assert_equal("regtest_smoke.cleaned", dsmoke["temporary_state_removed"], True)
            parity_checks["regtest_isolated_smoke"] = True
            steps.append(ssmoke)

            ms_out = tmpdir / "regtest_2of2.json"
            sms = _run_step(
                "regtest_2of2_p2wsh_demo",
                [python_exe, "scripts/phase6_regtest_multisig_demo.py", "--output", str(ms_out)],
                json_artifact=ms_out,
            )
            dms = sms.pop("artifact_data")
            ams = _load_json(BENCHMARKS_DIR / "phase6_regtest_2of2_multisig.json")
            for key in (
                "chain",
                "network_active",
                "peer_connections",
                "l1_script",
                "tampered_output_rejected_by_domain_b",
                "cross_runtime_agreed",
                "governor_authorized",
                "signer_a_alone_complete",
                "signer_b_alone_complete",
                "combined_2of2_complete",
                "l1_testmempoolaccept_allowed",
                "bitcoin_broadcast_performed",
                "node_mempool_empty",
                "utxo_unchanged",
            ):
                _assert_equal(f"regtest_2of2.{key}", dms[key], ams[key])
            _assert_equal("regtest_2of2.cleaned", dms["temporary_state_removed"], True)
            parity_checks["regtest_2of2_p2wsh_demo"] = True
            steps.append(sms)
        elif require_bitcoind:
            raise RuntimeError("bitcoind and bitcoin-cli are required when --require-bitcoind is set")
        else:
            steps.append(
                {
                    "name": "regtest_demos",
                    "skipped": True,
                    "reason": "bitcoind/bitcoin-cli not installed",
                }
            )

    return {
        "protocol": "ailee-v10.7.0-empirical-reproduction/v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "toolchain": toolchain,
        "fuzz_config": {
            "valid_cases": valid_cases,
            "mutations_per_family": mutations_per_family,
            "seed": seed,
        },
        "parity_checks": parity_checks,
        "all_passed": True,
        "total_elapsed_seconds": round(time.perf_counter() - started_all, 3),
        "steps": steps,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--valid-cases", type=int, default=400)
    parser.add_argument("--mutations-per-family", type=int, default=50)
    parser.add_argument("--seed", type=int, default=10601)
    parser.add_argument("--skip-full-pytest", action="store_true")
    parser.add_argument("--require-bitcoind", action="store_true")
    parser.add_argument("--require-ts", action="store_true")
    parser.add_argument("--require-cpp", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    summary = run_reproduction(
        python_exe=args.python,
        valid_cases=args.valid_cases,
        mutations_per_family=args.mutations_per_family,
        seed=args.seed,
        skip_full_pytest=args.skip_full_pytest,
        require_bitcoind=args.require_bitcoind,
        require_ts=args.require_ts,
        require_cpp=args.require_cpp,
    )
    rendered = json.dumps(summary, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
