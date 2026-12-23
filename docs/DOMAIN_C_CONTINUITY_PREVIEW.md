# Domain C state continuity qualification (A-04.8)

Linux-only dual-store research reference. An independently placed private
directory is explicitly initialized with --anchor-init; kernel randomness
creates a 256-bit anchor identity. The identity is pinned in the exact
local enrollment bytes as continuity_anchor_id. The trusted launcher
supplies the anchor directory as the final state-operation CLI argument.
Missing, extra, substituted, nested or identical anchor paths fail closed.
The synthetic co-signature mode now requires an enrolled anchor. Earlier
unanchored public-only consume experiments remain for compatibility.

A permanent lock in the anchor directory is acquired before the primary
state lock, and both are held through any synthetic signature delivery.
Initial provisioning binds an unbound checkpoint to the exact enrollment
digest and state sequence zero; already bound anchors cannot initialize
another state. Every subsequent mutation requires exact checkpoint
agreement on enrollment digest, sequence, state digest, clock high-water
and containment. The next checkpoint advances exactly one sequence,
records the predecessor state digest and cannot decrease time or undo
containment. The canonical checksums detect accidental corruption but
are not cryptographic authentication against malicious writers.

State replacement is synchronized first, followed by checkpoint replacement
and directory synchronization. No audit or fixture signature is emitted
before both complete. A crash between stores or leftover pending file
causes denial on restart; there is no auto-reconciliation, rollback,
refunding, or reset. An interrupted update can permanently halt service
until an offline incident review. This is fail-closed, not a distributed
atomic commit or availability guarantee.

CI tests valid snapshot rollback of each store, same-sequence fork with
recomputed state checksum, wrong anchor, interrupted writes, lost
checkpoint, insecure permissions, bound-anchor reuse and containment.
Integrated co-signature tests restore pre-release and pre-containment
state snapshots and require no signature output. A separate synthetic
challenge-only negative control demonstrates that simultaneous restoration
of both stores defeats this local prototype.

The checkpoint directory is separate, not an independently administered
service: the same Rust process writes both stores and both are accessible
to the trusted local account. A malicious same-UID/root process, coordinated
snapshot restoration, compromised kernel or storage lies are out of scope.
An externally authenticated monotonic anchor, protected counter or separate
administrative host must remain current and inaccessible to the rollback
attacker for stronger claims. This does not implement remote authenticated
checkpoint exchange or hardware-backed rollback resistance. No real
Bitcoin key or mainnet capability is introduced.
