# Phase 5D: matched-control model results

Local experiment on the predeclared protocol in
[PHASE5D_MATCHED_CONTROL_PROTOCOL.md](./PHASE5D_MATCHED_CONTROL_PROTOCOL.md).
The exact twelve decision rows are archived in
[`benchmarks/phase5d_matched_control_model.json`](../benchmarks/phase5d_matched_control_model.json).

| Configuration | Configured matches | Target denials | Nominal available | Degraded available |
| --- | ---: | ---: | ---: | ---: |
| Single approval, local | 12/12 | 7/10 | 2/2 | 3/3 |
| 2-of-3 threshold, local | 12/12 | 9/10 | 2/2 | 1/3 |
| 2-of-3 threshold with witness | 12/12 | 10/10 | 2/2 | 0/3 |
| Phase 5C decision abstraction | 12/12 | 10/10 | 2/2 | 0/3 |

**Negative finding:** Phase 5C agreed with the control-equivalent threshold
reference in 12/12 observations. There is no model-level decision advantage
over a baseline with the same controls. The additional target denials versus
less constrained configurations derive from the prescribed quorum and witness
requirements, not from demonstrated defenses against security incidents.
Those requirements also reduce availability when approvals or the witness
are unavailable: zero of the three degraded observations was accepted.

Verification: the deterministic script completed and both independent pytest
checks passed. This is a small synthetic decision-model experiment, not a
comparison with deployed or independently implemented wallet architectures.
It does not establish a runtime, economic, consensus, or production security
advantage. A later empirical comparison needs truly matched control settings,
implementation-level integration, resource cost and representative workloads.
