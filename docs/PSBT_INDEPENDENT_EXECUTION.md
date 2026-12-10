# A-04: independent authorization reservation (regtest only)

The PSBT adapter now requires a dedicated Domain B daemon configured with
`psbt_execution_only=True`, and at least two distinct PQ public keys pinned
out-of-band by the adapter operator. The daemon independently evaluates the
transaction artifacts, its own policy limits, containment, freshness, epoch
and replay state. It consumes a reservation in its own ledger and fsyncs the
state before signing a domain-separated receipt. The receipt binds the wallet,
intent, nonce, policy epoch, candidate commitment, signed intent commitment,
expiry, exact finalized SHA-256 and a fresh adapter challenge. Python verifies
the receipt against the configured keys before committing Domain A governance.
The two domains must use separate keys; local provisioning in the mock example
is for demonstration, not proof of independent administration.

The reservation is intentionally **not** an atomic distributed commit. If the
receipt is lost, Domain A subsequently denies, or the host crashes between
commits, Domain B may have consumed the reservation. Never automatically retry
or roll back the independent ledger; reconcile both domains under operator
control. Dedicated mode disables legacy intent signing and remote containment
clear/coauthorization operations. A separate recovery and policy migration
protocol for this mode is not yet implemented. File fsync does not establish
independent rollback resistance or hardware-backed state continuity.

This is an independently signed **authorization gate**, not a non-bypassable
Bitcoin execution path. The adapter accepts an already-signed PSBT and never
broadcasts or holds a Bitcoin signing key. An external wallet can bypass the
adapter if it controls sufficient signing keys or a finalized transaction.
A real enforcement claim requires a Bitcoin script/signing architecture that
makes an independently controlled signer indispensable, or a genuinely
non-bypassable execution boundary. That remains unimplemented. Keep this
regtest-only and do not claim quantum-safe Bitcoin consensus or mainnet
enforcement. Host/process integrity, pinned key provisioning, and Domain B
state isolation remain deployment assumptions.
