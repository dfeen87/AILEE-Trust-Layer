# Phase 5D: matched offline control comparison (local validation)

## Predeclared comparison protocol

Research question: does the Phase 5C decision model differ from conventional
wallet control abstractions when controls and inputs really are matched?
This is a decision-level synthetic comparison, not a benchmark against
implemented third-party wallets, consensus multisignature scripts, or hardware.

Each architecture receives the identical twelve declarative observations:
whether a credential is verified, intent is present, 0–3 distinct approvals
are available, operational and freshness checks are satisfied, operator
containment is active, and the primary/witness commits are available. All
architectures use the same policy, clock/freshness interpretation, containment
and primary-commit requirement. Observations are Boolean or bounded counts;
there is no transaction, attack, network, key extraction, or fault injection.

| Configuration | Minimum approvals | Separate witness commit required |
| --- | ---: | --- |
| Single-approval local policy abstraction | 1 of 3 | No |
| Threshold local policy abstraction | 2 of 3 | No |
| Control-equivalent threshold abstraction | 2 of 3 | Yes |
| Phase 5C authorization abstraction | 2 of 3 | Yes |

The first two model control *configurations*, not any deployed product. The
control-equivalent reference evaluates the predicates with a straightforward
logical conjunction. The Phase 5C row calls the repository's public Boolean
invariant helper and additionally requires the primary and witness commits.
No assumption of an actual multisignature implementation or custody boundary
is made.

## Evaluation criteria (fixed before running)

1. Configured-control conformance: count decisions matching the independently
   enumerated expected outcome for each configuration, denominator 12.
2. Target-control agreement: count denials for the ten observations which
   lack evidence required by the 2-of-3 + witness target profile. This measures
   policy choice, not prevented attacks or vulnerability severity.
3. Nominal availability: count affirmative decisions in the two fully ready
   observations. Degraded availability: count affirmative decisions in the
   three observations with reduced approval or witness readiness.
4. Matched-control parity: count exact decision agreements between Phase 5C
   and the control-equivalent threshold reference, denominator 12. A result
   of 12/12 is evidence of **no difference in this model**, not proof that real
   implementations have equal security.

No latency or production security metric is inferred: the baseline is a
logical abstraction, and measuring its Python execution against the complete
wallet implementation would confound controls and implementation cost. A later
regtest or hardware study needs explicitly matched implementations, workloads,
authorization boundaries, and resource measurements. Negative results and
availability/control tradeoffs are retained.

Run from the local validation branch:

```sh
python -m scripts.phase5d_matched_control_model --output benchmarks/phase5d_matched_control_model.json
python -m pytest -q tests/test_phase5d_matched_control_model.py
```
