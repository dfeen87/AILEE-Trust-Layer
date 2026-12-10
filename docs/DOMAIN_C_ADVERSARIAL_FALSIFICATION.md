# Integrated adversarial falsification (A-04.8)

Research scope: the existing synthetic, never-funded fixed transaction and
public test Bitcoin key. No real custody integration or live Bitcoin Core.

Four deterministic mutation seeds (11, 37, 101, 271) each exercise twelve
classes against the authenticated IPC and real independent evidence path.
Each case starts from the same fresh valid authorization for that seed;
exactly one receipt, quorum, evidence, PSBT, operator signature, amount,
or role/quorum predicate is modified. Expected result: nonzero exit,
no response bytes, and byte-identical state and checkpoint files. A valid
positive control follows each batch and independently verifies both
returned signatures and unchanged non-signature PSBT maps. Thus universal
denial due to an expired batch cannot pass. The JSONL report records seed,
class, outcome and state-change check, not secrets. This is 48 planned
mutation attempts plus four positive controls, not a statistical security
bound. Fresh cryptographic keys and time remain nondeterministic.

Additional experiments hold the anchor lock during a valid request, kill
a server after the challenge but before authenticated request submission,
and race eight identical release attempts against containment. At most
one release is permitted; either lock ordering may be valid. Once
containment is acknowledged, challenge and release must fail. The race
does not prove all interleavings or physical power-loss safety. Earlier
snapshot rollback and concurrent release experiments remain. Separate
persisted clock-fault tests exercise boot change, backward and forward
wall divergence and clock-independent containment without setting host time.
The clock-fault harness uses unanchored public-only state to isolate the
temporal predicate; it is not a real clock fault or independent anchor test.

Supply-chain blocker: the verified audit artifact 16360398924 from run
48458659542 (archive SHA256
5dca99b6ec8778b6a9354f8a4db79b272a58e99a2b8a1fb83d7562b3dbfee9c3)
reports RUSTSEC-2026-0659, RUSTSEC-2026-0650 and RUSTSEC-2026-0649
for serde_json 1.0.145. The maximum patched minimum is 1.0.157.
No advisory is ignored. Functional experiments precede RustSec so they
can run even when the audit fails; the audit still gates workflow success.
A separate CI job resolves a 1.0.157 candidate using Cargo in its isolated
checkout and preserves the generated lock for review. The existing
committed lock is not modified until the candidate is obtained and
verified. Root lockfile is not assessed by this audit. No deployment
or release readiness claim until the advisory blocker is remediated.

Limitations: no exhaustive state-space exploration, actual power failure,
postcommit network delivery failure, independent host isolation, external
clock/anchor, live UTXO truth, or mainnet use. Counts are planned test
cases until CI reports results. Unexpected acceptance fails qualification.
