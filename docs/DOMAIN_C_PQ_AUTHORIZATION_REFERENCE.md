# Domain C public authorization verification reference

This module is a Python reference for the future isolated signer, not a
Bitcoin signing gate or a deployed Domain B service. It uses native
cryptography ML-DSA-65 (cryptography >=47) with exact raw 1952-byte public
keys and 3309-byte signatures, pure ML-DSA and empty context. The signed
message is the full canonical receipt bytes. No generic verifier callback,
algorithm negotiation, external executable fallback or classical downgrade.

Trusted local enrollment: 2–16 distinct reservation keys, quorum at least
2; three distinct evidence keys (policy, chain, runtime) disjoint from
reservation keys and from each other. IDs are SHA-256 of raw public keys.
All supplied approvals must be valid, pinned and distinct. Enrollment
does not itself prove administrative independence.

Evidence statements use a separate domain, ASCII
ailee-btc-presign-evidence/v1 followed by NUL, then one role byte
(1 policy, 2 chain, 3 runtime), SHA-256 of the full receipt bytes,
and positive u64 big-endian observation time in milliseconds.
Each role's signature is an affirmative attestation for that exact context:
policy: independently verified classical/PQ intent, policy and containment;
chain: independently verified chain identity and ordered unspent prevouts;
runtime: independently verified transaction binding, cross-runtime agreement
and the applicable pre-sign RPC boundary. No finalized or mempool
acceptance claim is required before signing. Evidence authorities must
actually implement those checks; this commit does not implement them.

The trusted local caller must reconstruct the expected receipt from exact
T/U and locally pinned descriptor, intent, policy and challenge. The public
reference compares canonical bytes; it cannot itself establish those
facts or prevent an untrusted caller from supplying both contexts.
Future Rust TCB must perform reconstruction internally and must not
expose this reference as a generic signing authorization IPC endpoint.

Freshness: use host clock internally; issuance <= now < expiry, max receipt
TTL 60 seconds, evidence observations at or after issuance and no more than
30 seconds old, no future observations. Check before and after PQ work,
reject observed clock rollback below supplied trusted high-water or start
time. The watermark must be persisted by the future isolated boundary.
This is not independent time, nonce consumption or synchronized containment.

Dedicated CI requires native ML-DSA capability (no skips in that job) and
tests real signatures, forged/duplicate/unknown approvals, separate evidence
role pins, context substitution, expiry and clock rollback, and native
Node/Python signing and verification interoperability. No private Bitcoin
key or signing authority introduced. Rust-native PQ verification, evidence
producers, local context reconstruction, persistent state and actual key
isolation are still required before any Bitcoin signature release.
