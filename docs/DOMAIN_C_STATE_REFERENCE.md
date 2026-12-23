# Domain C persistent state reference (A-04.5)

Public-only Python reference; no Bitcoin private key or signing authority.
SQLite rollback-journal transactions use BEGIN IMMEDIATE and synchronous=EXTRA
on a trusted local POSIX filesystem. An explicit offline provision operation
creates a private database once, pins wallet/descriptor/leaf/signer/policy/epoch
and distinct PQ enrollment, and syncs the containing directory. Normal opening
uses mode=rw and refuses missing state, unexpected schema, integrity failure,
incorrect pins, or insecure file/directory permissions. No automatic recovery,
reset, key migration or policy transition.

A locally generated 32-byte random challenge is persisted before return, with
a 60-second lifetime. The verification transaction serializes containment,
freshness, challenge and nonce checks with real PQ authorization verification.
The nonce and challenge are consumed together, along with the clock high-water
mark, before any successful audit result is returned. Invalid requests roll
back. The fixed epoch is pinned rather than permitting an unimplemented
policy transition. Nonces and challenges are not pruned. Containment is
persisted even if the clock has rolled back; no operational reset exists.

The returned AuthorizationVerification is an audit record ONLY. It is not
a transferable signing permit. The future Rust signer must reimplement
the gate in its isolated boundary and serialize actual signature release
against containment and freshness, rather than sign using a prior result.

Scope: ordinary restart, same-database concurrency, and SQLite crash recovery.
SQLite integrity checks do not authenticate all contents. An attacker with
filesystem write access or the ability to restore a valid snapshot can defeat
local state; independently protected continuity/rollback anchoring and key
custody remain mandatory for stronger claims. The local directory and its
ancestors must be under trusted administrative control. This is not a
distributed atomic transaction with Domain B, an authenticated clock, or a
proof of durability under arbitrary storage or power failures. Unbounded
state growth and denial-of-service limits remain open.

Tests cover replay across restart, eight simultaneous attempts, persistent
containment, exact epoch and pin binding, clock rollback, invalid signatures,
challenge reuse/expiry, missing/corrupt/insecure state and actual SQLite
process death before commit. The crash test exercises storage recovery only,
not an isolated Bitcoin signing process. Dedicated CI requires native PQ
support and runs this suite on POSIX. No real funds or broadcasting.
