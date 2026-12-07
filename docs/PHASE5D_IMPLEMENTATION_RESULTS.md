# Phase 5D: matched implementation comparison results

The [predeclared protocol](./PHASE5D_IMPLEMENTATION_PROTOCOL.md) ran 210
observations on Python 3.13.13, Darwin arm64: seven ordinary control cases,
ten repeated fresh-state fixtures per case, three configurations. The
[complete rows and latency measurements](../benchmarks/phase5d_matched_implementation_results.json)
are archived (no keys or real transaction data).

| Configuration | Intended decisions | Target-profile denials | Nominal approved | Denied ledger unchanged | Nominal median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 5B local | 70/70 | 50/60 | 10/10 | 50/50 | 4.025 ms |
| Phase 5B + witness | 70/70 | 60/60 | 10/10 | 60/60 | 5.687 ms |
| Phase 5C | 70/70 | 60/60 | 10/10 | 60/60 | 6.092 ms |

Every observation matched the configured expected decision and all 170 actual
denials preserved the transaction accounting fields. **Phase 5C and the
matched 2-of-3 + witness Phase 5B configuration agreed on 70/70 decisions.**
The extra target denials over the local-only configuration reflect the added
witness requirement. The witness-required configurations decline all ten
ordinary witness-outage observations; the local-only configuration authorizes
those ten because the witness is not required by its policy.

Nominal Phase 5C evaluation was 0.405 ms slower at the median than the
witness-equipped comparator in this single run; the p95 nearest-rank values
were 6.732, 6.820 and 5.256 ms for Phase 5C, witness-equipped Phase 5B and
local Phase 5B, respectively. Ten measurements per case is a small sample and
p95 is the maximum here. These times include evaluation and local persistence,
not setup or approval issuance. They are not portable performance rankings.

The negative result is consistent with the [earlier abstract comparison](./PHASE5D_MATCHED_CONTROL_RESULTS.md):
no authorization advantage was observed when the applicable controls were
matched. The additional policy/credential lifecycle and independent recovery
capabilities are not exercised by these authorization observations. A claim
of advantage over independently implemented or deployed wallet architectures
still requires a genuinely matched external baseline and broader empirical
study; this experiment does not establish one.

Reproduce from the local validation branch:

```sh
python -m scripts.phase5d_implementation_comparison --output benchmarks/phase5d_matched_implementation_results.json
```
