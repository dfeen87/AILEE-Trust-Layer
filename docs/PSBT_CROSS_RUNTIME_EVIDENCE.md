# A-03: cross-runtime Bitcoin artifact evidence

The PSBT adapter requires the new `require_psbt_evidence` verifier mode.
Python, Rust and Node.js independently derive the non-witness transaction ID
from the supplied PSBTs and finalized transaction, and derive SHA-256 of the
full finalized byte stream. Rust receives the two complete PSBT byte streams
as hex; Node receives their original Base64 strings. Both receive the complete
finalized transaction bytes and the signed request ID context.

The Python coordinator requires both verifiers to return the matching
`bitcoin_txid` and `finalized_sha256` fields in addition to successful
verification. An older binary or script omitting these fields cannot pass.
The legacy structured-only research verifier API remains compatible when
the new mode is explicitly not required.

The signed request ID binds the non-witness transaction only. The finalized
artifact digest is independently compared, not independently signed by the
approvers. Consensus and witness-script validation remain Bitcoin Core's
responsibility. Rust verifies commitment and artifact structure, not Bitcoin
or PQ signatures; Python and Node perform their existing signature checks.
These are distinct implementations, not independent administrative domains:
runtime provenance, process isolation, persistent Domain B approval and
non-bypassable execution remain separate gates. Full PSBT map validation is
also separate. This implementation is for native SegWit regtest only.
