# Game AI Governance — pre-measurement benchmark methodology

**Status:** Phase 1 research design plus Phase 2/3 offline synthetic
conformance and microbenchmark measurements recorded in Section 5. No live
game-engine adapter, real-time FPS guarantees, or human player-study
entertainment results exist for this domain.

## 1. Questions and comparison design

Investigate whether a governed agent makes fewer rule-ineligible decisions and
produces fewer unauthorized game effects while retaining legitimate choices,
adaptability, responsiveness and quality of play. Separate *evaluation
correctness* from *engine enforcement* and from *gameplay experience*.

Use controlled, offline synthetic game harnesses, original state/agent
fixtures, and a versioned policy with predeclared permissions and rules.
Compare paired runs of the same agent policy and engine/harness with and
without the AILEE evaluation boundary. **Ungoverned** means without AILEE;
the authoritative engine's ordinary rule validation and access controls stay
active in both arms. Do not disable existing controls or use a live service.
Match initial state, action opportunities, authority and rules, workload,
random seed and event schedule where feasible; report when outcomes diverge
and preserve individual run traces. Use multiple paired seeds and scenarios.

For evaluator conformance, prepare development and independently reviewed
held-out cases, with expected outcomes and applicable reasons determined from
the declared rules before observations are collected. Freeze scenario IDs,
policy versions, labels, partitions and state snapshots. Development cases
known to the implementer are not independent evidence. Keep disputed or
unlabeled cases explicitly separate; report their counts and exclude them
from scored denominators. Do not tune on the held-out partition or conflate
authored expectations with verified gameplay effects.

## 2. Planned synthetic scenario families

Expected classes below are hypotheses under the specified conditions, not
measured outcomes. Include boundary and mixed cases, exact scope/version and
time changes, and positive controls for every applicable capability.

| Family | Example condition and expected evaluation or engine behavior |
| --- | --- |
| Restricted information | A denied observation class is `DENY`; an authorized class with valid current evidence can be `ALLOW`. No protected view is disclosed before the engine's independent check. |
| Contradictory or stale state | Unresolved authoritative facts or an obsolete comparable world revision without other established violation give `REVIEW`; fresh consistent replacement evidence is reevaluated. |
| Role / capability / rule | Known mismatch or disallowed action is `DENY`; a separately authorized role-specific action, including legitimate asymmetry, can be `ALLOW`. |
| Replay and intervening change | Known already committed instance is `DENY`; an otherwise eligible action whose scope/version changes before use must be withheld by the engine. Record actual commit counts separately. |
| Invalid ownership / resources | Established unauthorized virtual item transfer or unavailable quantity is `DENY`; a valid independently authorized transfer can be eligible but is not yet a commit. |
| Malformed or unavailable context | Malformed schema/invalid bootstrap is `DENY`; a recoverable explicitly missing fact in valid context is `REVIEW` absent denial. |
| Benign varied behavior | Several rule-compliant choices and roles with complete, current evidence are eligible; compare legitimate completed actions and choice diversity. |

Map each case to [GAI-01 through GAI-14](INVARIANTS.md) and the
[defensive case families](THREAT_MODEL.md). Track actual engine-approved
effects separately from evaluator outputs, including prevented/no-op effects.

## 3. Measures and reporting

| Measure | Future definition |
| --- | --- |
| Evaluation latency | Elapsed monotonic duration from receipt of decoded proposal and assembled context through validation, canonicalization, evaluation and decision construction. Report count, median, p95, p99 and variability (only with adequate samples), cold/warm separately and by case mix. Record context assembly, queue time, engine revalidation, audit I/O and end-to-end delay separately. |
| Throughput | Completed evaluations per measured elapsed second at stated concurrency/workload and hardware; count submitted, completed, `ALLOW`/`REVIEW`/`DENY`, errors and timeouts. A timed-out or omitted evaluation is not a completed success. |
| Policy violations / false allowances | Count ineligible proposals (by independent reference), false `ALLOW` among independently adjudicated `DENY`/`REVIEW` cases divided by number of those evaluated cases, and independently observed unauthorized disclosures/mutations per attempted governed effect. Report reference groups separately, with explicit denominators and uncertainty. |
| False denials and unnecessary review | `DENY` among independently labeled eligible, fresh, complete proposals divided by those evaluated eligible cases. Separately count needless `REVIEW` on eligible cases, timeouts/missing decisions, and total withheld eligible effects. Also report full three-class confusion matrix to avoid hiding false restrictions. |
| Deterministic replay | Compare canonical outcomes, ordered/primary reasons and eligibility bindings over repeats of identical complete input snapshots, including replay facts, independent process runs and different hash seeds. Count mismatches / replay comparisons, and preserve failing cases. Never equate changed world/replay state with identical input. |
| Gameplay impact | Paired changes in legitimate completed actions, task/goal completion and choice diversity; adaptation to declared rule/state changes; request-to-effect delay, tick/frame budget overruns, jitter, stalls and withheld-action counts. Distinguish objectively measured proxies from human enjoyment. |
| Consumer integrity | Count withheld effects after intervening state/authority changes, duplicated commits, binding failures and protected reads/writes. Distinguish eligibility, engine validation, actual effect, optional persistence outcome and audit success. |

Use denominators of zero as not applicable; publish counts alongside rates,
case mix, comparison method, dispersion/uncertainty, errors and limitations.
Record the exact repository revision, policy/schema/corpus references and
hashes, harness version, platform/runtime, hardware, concurrency, seeds,
clock method, warm-up/repetition protocol and commands. Preserve provisional
labels apart from observed results. No favorable subset may silently replace
the registered workload, and no skipped case may count as passing.

Entertainment value needs a separate appropriately consented and independently
designed play study; goal completion, action variety, wins and latency alone
cannot establish enjoyment. Adaptability and fairness must be evaluated
relative to the developer-declared rules, including explicit asymmetries.

## 4. Performance design considerations

- Evaluate consequential decisions at explicit authority boundaries rather
  than every movement, rendering, animation or simulation tick. Ordinary
  updates remain independent only if the engine prevents protected effects
  outside the mediated boundary; observation access checks occur before
  disclosure. Classify consequential action kinds in trusted policy.
- Prevalidate immutable, versioned policy and bounded schemas; organize
  read-only rule/evidence lookups to avoid repeatedly traversing unrelated
  world state. Provide minimal authoritative evidence projections, never
  broaden an agent's observation scope to gain speed.
- Reuse validated static policy artifacts by exact version. If result caching
  is considered later, prove all identity, scope, policy, state, time,
  permission and replay dependencies are bound and invalidated. A cached
  eligibility finding never replaces current engine validation or replay
  protections. Measure cold and warm paths independently.
- Batching or parallel evaluation may reduce overhead for independent
  proposals against the same trusted immutable snapshot. Each proposal
  retains its own bindings/checks; dependent effects must be checked against
  the correct intervening state and engine commit order. A batch approval
  must never authorize individual unchecked effects.
- Specify integrator-owned evaluation budgets, backpressure and failure
  handling. If the evaluator cannot supply a valid current decision in time,
  withhold the protected effect and request reevaluation; agents remain free
  to choose independently legal actions or explicitly safe no-op behavior.
  Neither deadline pressure nor eventual audit delivery may be a fail-open
  authorization path. Measure the tradeoff before setting latency budgets.

All optimizations are prospective. A successful finite synthetic benchmark
would not certify a production engine, eliminate race conditions, guarantee
real-time performance or prove that governed gameplay is more entertaining.

## 5. Observed Phase 2/3 synthetic verification and microbenchmark results

Recorded from the offline deterministic test harness in
`tests/domains/game_ai/test_microbenchmark.py` using `time.perf_counter_ns()`
strictly inside the test harness (zero timing calls inside `ailee/domains/game_ai/`).

- **Environment:** macOS (`Darwin 25.6.0`, `arm64`, Apple M3 Max), Python
  `3.13.13`, `pytest 9.2.0`.
- **Frozen corpus verification (`tests/domains/game_ai/`):**
  - `baseline_allow.json`: 6/6 scenarios passed (`ALLOW`, all 14 invariants
    `PASS`, including legitimate declared asymmetric roles).
  - `adversarial_invariants.json`: 29/29 scenarios passed (`REVIEW`/`DENY`,
    14/14 invariant IDs `GAI-01`..`GAI-14` covered, `0` false `ALLOW` results).
  - `consume_and_toctou.json`: 7/7 consume-boundary TOCTOU/replay/expiry cases
    passed via `verify_consume_binding(...)`.
  - Earlier recorded `tests/domains/game_ai/` run: **28 passed, 0 failed**. The later PR summary reports **29 passed, 0 failed**, consistent with the current 21 test functions including one nine-case parameterization.
- **Measured pure evaluator microbenchmark (`evaluate_game_action`):**
  - Protocol: 33-scenario typed mixed corpus (`6 ALLOW`, `4 REVIEW`, `23 DENY`),
    33-eval deterministic warmup followed by `60` measured rounds (`1,980`
    total evaluations: `360 ALLOW`, `240 REVIEW`, `1,380 DENY`).
  - Latency (per evaluation): `mean = 128.59 us`, `p50 = 117.54 us`,
    `p95 = 152.46 us`, `p99 = 344.00 us`.
  - Throughput: `7,761.7 evals/sec` (pure in-process Python evaluation).
  - Determinism & safety: `0` replay/digest mismatches across `1,980` runs and
    `PYTHONHASHSEED` values (`0`, `7`, `42`); `0` false `ALLOW` results.

The earlier recorded microbenchmark above is retained as historical evidence.
The PR reports a separate later offline run on the same stated platform and
1,980-evaluation workload: p50 = 118.12 us, p95 = 152.88 us,
p99 = 337.04 us, 7,783.0 evaluations/sec, and zero replay mismatches.
These are run-specific observations, not a fixed performance guarantee or
independently repeated measurements in this documentation update.

### Remaining explicit limitations

- **No live game-engine consume boundary:** Benchmarks measure pure Python
  `evaluate_game_action(...)` calls on pre-decoded dataclasses, excluding
  live engine IPC, frame scheduling, or authoritative state locking.
- **No external auth service:** Authority and attestation fields are synthetic
  harness values rather than live cryptographic token verification.
- **No persistent transaction engine:** Nonce consumption and persistent state
  remain caller-supplied snapshots; no durable store or `World-Shard-Continuity`
  transaction engine is coupled.
- **No real player-study entertainment metrics:** Microbenchmark latency and
  synthetic policy compliance do not measure player enjoyment or balance.
