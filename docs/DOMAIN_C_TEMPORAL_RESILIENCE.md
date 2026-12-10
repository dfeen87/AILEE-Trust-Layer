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
