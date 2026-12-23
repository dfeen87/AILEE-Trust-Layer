"""Run the complete Phase III adversarial verification and hardened benchmark suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from .phase3_audit import audit_edge_cases_and_certificates, audit_manuscript_and_eq10
from .phase3_hardened_bench import (
    audit_completeness_and_correlated_omissions,
    audit_expanded_crypto_conditioning,
    run_factor_sweeps,
)
from .runner import collect_environment_metadata


def run_phase3_audit(timeout_s: float = 3.0) -> Dict[str, Any]:
    env = collect_environment_metadata()
    edge_and_cert = audit_edge_cases_and_certificates()
    manuscript_and_eq10 = audit_manuscript_and_eq10()
    sweeps = run_factor_sweeps(timeout_s=timeout_s)
    crypto = audit_expanded_crypto_conditioning()
    completeness = audit_completeness_and_correlated_omissions()

    return {
        "protocol": "comparative-trust-domain-phase3-audit/v1",
        "environment": env,
        "timeout_s": timeout_s,
        "edge_cases_and_certificates": edge_and_cert,
        "manuscript_and_eq10_audit": manuscript_and_eq10,
        "hardened_factor_sweeps": sweeps,
        "expanded_crypto_conditioning": crypto,
        "completeness_and_correlated_omissions": completeness,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase III adversarial audit and benchmarks.")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("benchmarks/comparative_trust_domain_phase3_results.json"),
    )
    parser.add_argument("--timeout-s", type=float, default=3.0)
    args = parser.parse_args()

    report = run_phase3_audit(timeout_s=args.timeout_s)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Phase III audit results to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
