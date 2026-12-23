# Domain C temporal resilience (A-04.8)

Linux state schema 2 persists original and latest boot identity, kernel
uptime in milliseconds (centisecond resolution) and wall-clock samples.
Schema 1 state is rejected rather than migrated or reset. Continuity
checkpoints bind the latest sample explicitly; state digest binds origin.
Samples taking over 100 ms are rejected. Challenge and consumption compare
elapsed wall and boot clocks against the original and latest samples.
Backward clocks, changed boot identity and divergence exceeding 2000 ms
fail closed. The immutable origin prevents cumulative per-step drift.

Challenges have exclusive wall and boot-relative 60-second deadlines.
Receipt and evidence freshness use actual time and the conservative maximum
of actual and origin-projected wall time. Checks occur before and after
cryptographic work and after durable consumption before any response.
A failed postcommit check never refunds the nonce. Stateless PQ verification
compares wall and process monotonic elapsed time. Existing IPC monotonic
session deadlines remain; boot-relative transport checks are separate work.
Containment requires no current clock sample if persisted state and anchor
remain consistent. Native unit tests cover malformed uptime, rollback,
forward jump, frozen wall, boot change, cumulative drift and exclusive
expiry. Existing integrated fixture tests exercise the new state schema.

This is local temporal consistency, not authenticated UTC or a protected
external clock. Trusted kernel, launcher, initial clock and filesystem
remain assumptions. Small deviations may go undetected. Long-running drift
and reboot may halt service; no online rebase or recovery. Independent
continuity/time sources and offline recovery remain deployment requirements.
No real signing or live Bitcoin consensus is enabled.

## Persistent transition and delivery hardening

State schema 3 records boot-relative consumption time in addition to wall
time. The validator requires exact sequence cardinality (one increment per
challenge, consumption, or first containment), and checks historical
challenge and consumption timestamps against the origin and latest samples.
Existing schema 2 state is rejected; no online migration or reset. Every
mutation re-reads the prior state under the locks, verifies its checkpoint,
and validates a single permitted append-only transition. Existing challenge
and consumption records and clock origin may not change or disappear.
A contained state cannot transition again. First containment preserves the
prior clock sample.

After synchronized state and checkpoint writes, both files are re-opened
and checked against intended committed values while the locks remain held.
No affirmative response is released if durable read-back disagrees.
This confirms observed filesystem bytes, not resistance to a lying storage
device or physical power failure. A postcommit failure never refunds the
nonce. Native unit tests exercise allowed transitions, mutation/deletion
of old records, reopening containment and boot-time expiry. Process tests
add sequence cardinality and impossible challenge boot time. All existing
integrated fixture qualification remains required.

This remains a same-host dual-store reference: coordinated restoration of
both stores or a compromised trusted kernel/administrator defeats the local
model. No external monotonic counter, remote anchor, real key signing or
reboot recovery is introduced. IPC session reads, writes and flush now compare wall and boot elapsed
time against a local session-start sample and use the earlier of the
process-monotonic and boot-relative 10-second deadlines. Boot identity
changes and excessive clock divergence deny further I/O. This is not
hard preemption of an in-flight system call; endpoint and kernel trust
remain assumptions. The accept timeout remains process-monotonic.
