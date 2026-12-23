# Phase 5D follow-up: matched implementation conformance

This follow-up compares actual in-repository public governor interfaces, not
third-party wallet products. It tests the existing Phase 5B 2-of-3 local
configuration, that same configuration with a required file witness, and
Phase 5C with the required file witness and persisted policy epoch. All use
the same HMAC test transaction fixtures, Ed25519 approver cohort, fixed
synthetic clock, spending limits, temporary filesystem, and evaluation entry
point. There are no real transactions, external targets or security incidents.

## Predeclared cases and metrics

Ten repetitions per case per configuration, using a fresh independent wallet
state for each observation; architecture order rotates across repetitions.
Approve the two-approval nominal candidate, decline requests missing intent,
with one available approval, outside the configured spend limit, with an
expired authorization, or under an operator hold. An ordinary witness
service outage occurs only after initialization: witness-required designs
must decline the candidate, while a local-only design need not consult that
service. This is a configured availability difference, not a vulnerability
claim. These expectations are fixed before evaluation.

For each architecture, record intended decision conformance out of 70,
nominal availability out of ten, target-profile denials out of sixty, and
median/p95 wall-clock evaluation time for each case. Count exact decision
agreement between the two witness-required configurations over 70 cases.
Timing includes evaluation and local persistence, excludes wallet creation,
key generation, intent assembly, and operator-hold preparation. It is an
observational single-Mac result, subject to OS/filesystem scheduling and
Python variance; no cross-platform latency claim follows.

The decision-level comparison cannot establish an advantage over Bitcoin
Core, hardware wallets, or other independent implementations. In particular,
the counterpart with the same recovery and lifecycle controls would need its
own separately reviewed implementation-level study. Preserve agreement and
negative results; do not attribute configuration differences to a universal
architectural advantage.
