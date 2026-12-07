"""Check concrete offline public-API transitions against the Phase 5E SMT relation.

This is finite observed trace conformance, not a universal refinement proof.
Inputs and approval actions are disposable, ordinary control fixtures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Dict, List

from ailee.domains.wallet_governance import (
    AsymmetricIntentApprover,
    PolicyTransitionRequest,
    WalletDenialReason,
    assemble_policy_transition,
    create_phase5_policy,
)
from scripts.phase5_control_fixtures import (
    AMOUNT,
    NOW,
    WALLET,
    ControlFixture,
    candidate,
)

MODEL = (
    Path(__file__).resolve().parents[1] / "verification" / "phase5e_containment.smt2"
)
STATE_MAP = {
    "K": "containment_active",
    "T": "integrity_compromised",
    "S": "state_seq",
    "P_epoch": "policy_epoch",
    "K_epoch": "containment_epoch",
    "txn_nonce": "last_tx_nonce",
    "recovery_nonce": "last_recovery_nonce",
    "spent": "rolling_spent_sats",
}
NEXT_NAMES = dict(
    K="K_next",
    T="T_next",
    S="S_next",
    P_epoch="P_next",
    K_epoch="Ke_next",
    txn_nonce="Xn_next",
    recovery_nonce="Rn_next",
    spent="spent_next",
)
DEFAULT_INPUT = dict(
    crypto_ok=True,
    intent_ok=True,
    permission_ok=True,
    freshness_ok=True,
    primary_commit_ok=True,
    witness_commit_ok=True,
    denial_requests_hold=False,
    restart_trusted=True,
    quorum_ok=True,
    recovery_bound=True,
    environment_clean=True,
    recovery_fresh=True,
    policy_quorum_ok=True,
    policy_bound=True,
    policy_rules_ok=True,
    candidate_nonce=0,
    requested_recovery_nonce=0,
    amount=0,
)


def _literal(value):
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int and value >= 0:
        return str(value)
    raise TypeError("Trace values must be Boolean or nonnegative integers")


def _state(status) -> Dict[str, Any]:
    return {name: getattr(status, attribute) for name, attribute in STATE_MAP.items()}


def _assert_equal(name, value):
    return f"(assert (= {name} {_literal(value)}))"


def _solve(smt: str) -> List[str]:
    result = subprocess.run(
        ["z3", "-in", "-smt2"],
        input=smt,
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def run():
    prefix = MODEL.read_text(encoding="utf-8").split("; Each unsat result", 1)[0]
    if "(check-sat)" in prefix:
        raise RuntimeError("Unexpected model prefix")
    rows = []
    with tempfile.TemporaryDirectory(
        prefix="ailee-phase5e-observed-trace-"
    ) as directory:
        fixture = ControlFixture(Path(directory))
        gov = fixture.create()
        initial = _state(gov.status())
        init_query = (
            prefix
            + "\n"
            + "\n".join(_assert_equal(k, v) for k, v in initial.items())
            + "\n(assert Init)\n(check-sat)\n"
        )
        if _solve(init_query) != ["sat"]:
            raise RuntimeError("Observed initial state not in model")

        def check(
            name,
            before,
            after,
            op,
            *,
            execution=False,
            recovery=False,
            policy_update=False,
            **overrides,
        ):
            inputs = {**DEFAULT_INPUT, "op": op, **overrides}
            before_state, after_state = _state(before), _state(after)
            fixed = {**before_state, **inputs}
            query = (
                prefix
                + "\n(assert (Inv K T S P_epoch K_epoch txn_nonce recovery_nonce spent))\n"
            )
            query += (
                "\n".join(_assert_equal(k, v) for k, v in fixed.items())
                + "\n(check-sat)\n"
            )
            observed = {NEXT_NAMES[k]: v for k, v in after_state.items()}
            observed.update(E=execution, R=recovery, update_policy=policy_update)
            equalities = " ".join(
                f"(= {key} {_literal(value)})" for key, value in observed.items()
            )
            query += f"(assert (not (and {equalities})))\n(check-sat)\n"
            result = _solve(query)
            matched = result == ["sat", "unsat"]
            rows.append(
                dict(
                    name=name,
                    op=op,
                    before=before_state,
                    after=after_state,
                    inputs=inputs,
                    outcomes=dict(
                        execution=execution,
                        recovery=recovery,
                        policy_update=policy_update,
                    ),
                    solver=result,
                    matched=matched,
                )
            )

        before = gov.status()
        tx, auth = fixture.authorize(nonce=1)
        result = gov.evaluate(tx, auth, current_time_ms=NOW)
        check(
            "nominal_authorization",
            before,
            gov.status(),
            0,
            execution=result.execution_authorized,
            candidate_nonce=1,
            amount=AMOUNT,
        )

        before = gov.status()
        gov = fixture.reopen()
        check("healthy_restart", before, gov.status(), 2)

        before = gov.status()
        tx, _ = candidate(2)
        result = gov.evaluate(tx, None, current_time_ms=NOW)
        check(
            "missing_intent_denial",
            before,
            gov.status(),
            0,
            execution=result.execution_authorized,
            candidate_nonce=2,
            amount=AMOUNT,
            intent_ok=False,
        )

        before = gov.status()
        if not gov.simulator.record_governed_denial(
            WalletDenialReason.ENVIRONMENT_COMPROMISED,
            trigger_containment=True,
            containment_reason="operator_hold",
        ):
            raise RuntimeError("Could not establish operator hold")
        check("operator_hold", before, gov.status(), 1)

        before = gov.status()
        tx, auth = fixture.authorize(nonce=2)
        result = gov.evaluate(tx, auth, current_time_ms=NOW)
        check(
            "held_ordinary_candidate",
            before,
            gov.status(),
            0,
            execution=result.execution_authorized,
            candidate_nonce=2,
            amount=AMOUNT,
        )

        before = gov.status()
        gov = fixture.reopen()
        check("contained_restart", before, gov.status(), 2)

        before = gov.status()
        recovered = gov.recover_with_quorum(
            fixture.recovery_authorization(before), current_time_ms=NOW
        )
        check(
            "ordinary_quorum_recovery",
            before,
            gov.status(),
            3,
            recovery=recovered.recovered,
            requested_recovery_nonce=before.last_recovery_nonce + 1,
        )

        before = gov.status()
        new = AsymmetricIntentApprover.generate("intent-replacement")
        req = PolicyTransitionRequest(
            transition_id="validation-rotate",
            wallet_id=WALLET,
            expected_state_seq=before.state_seq,
            expected_policy_epoch=before.policy_epoch,
            target_policy_epoch=before.policy_epoch + 1,
            new_policy=create_phase5_policy(max_spend_sats=500_000),
            add_intent_approvers=(new.public_descriptor(),),
            revoke_intent_approver_ids=(fixture.intent[0].approver_id,),
            issued_at_ms=NOW - 1,
            expires_at_ms=NOW + 1,
        )
        transition = gov.transition_policy(
            assemble_policy_transition(
                request=req, recovery_approvers=fixture.recovery[:2]
            ),
            current_time_ms=NOW,
        )
        check(
            "authorized_policy_rotation",
            before,
            gov.status(),
            4,
            policy_update=transition.transitioned,
        )

        before = gov.status()
        gov = fixture.reopen()
        check("policy_restart", before, gov.status(), 2)

        before = gov.status()
        tx, auth = fixture.authorize(
            nonce=2, epoch=2, approvers=(new, fixture.intent[1])
        )
        result = gov.evaluate(tx, auth, current_time_ms=NOW)
        check(
            "post_rotation_authorization",
            before,
            gov.status(),
            0,
            execution=result.execution_authorized,
            candidate_nonce=2,
            amount=AMOUNT,
        )

        before = gov.status()
        tx, auth = fixture.authorize(
            nonce=3, epoch=2, approvers=(new, fixture.intent[1])
        )
        fixture.witness.unavailable = True
        result = gov.evaluate(tx, auth, current_time_ms=NOW)
        check(
            "witness_commit_unavailable",
            before,
            gov.status(),
            0,
            execution=result.execution_authorized,
            candidate_nonce=3,
            amount=AMOUNT,
            witness_commit_ok=False,
        )

        # The model does not relate concrete untrusted disk recovery counters to
        # memory high-water values. Only verify the claimed observable flags here.
        fixture.witness.unavailable = False
        reopened = fixture.reopen()
        loss = reopened.status()
        loss_flags = loss.containment_active and loss.integrity_compromised
    return dict(
        protocol="phase5e-observed-transition-conformance/v1",
        initial_state_satisfiable=True,
        exact_matches=sum(row["matched"] for row in rows),
        exact_total=len(rows),
        unresolved_restart_counter_refinement=True,
        untrusted_restart_contained=loss_flags,
        rows=rows,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    for row in report["rows"]:
        print(f"{row['name']}: {', '.join(row['solver'])}")
    return (
        0
        if report["exact_matches"] == report["exact_total"]
        and report["untrusted_restart_contained"]
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
