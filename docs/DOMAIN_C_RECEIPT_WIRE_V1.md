# Domain C pre-signing receipt wire format v1

Status: public-only codec and interoperability test; no PQ signing, key
custody, receipt authentication or authorization. This is not Stage I's
finalized-transaction receipt. A separate domain prevents cross-protocol
signature reuse.

## Exact message bytes

The signing input is the entire concatenation below, not its SHA-256.
No JSON serialization, whitespace, signature or envelope is signed instead.

| Field | Encoding |
|---|---|
| Domain | ASCII ailee-btc-presign-reservation/v1 followed by 00 |
| schema_version | one byte 01 |
| network_genesis_hash | 32 decoded bytes, regtest display-order genesis hash |
| wallet_id | u16 big-endian ASCII byte length, then 1–64 bytes [A-Za-z0-9._-] |
| descriptor_sha256 | 32 decoded bytes in field order |
| operational_tapleaf_hash | 32 decoded bytes in field order |
| domain_c_key_id | 32 decoded bytes in field order |
| unsigned_txid | 32 decoded bytes in field order |
| sha_prevouts | 32 decoded bytes in field order |
| sha_amounts | 32 decoded bytes in field order |
| sha_scriptpubkeys | 32 decoded bytes in field order |
| sha_sequences | 32 decoded bytes in field order |
| sha_outputs | 32 decoded bytes in field order |
| intent_commitment_sha256 | 32 decoded bytes in field order |
| policy_commitment_sha256 | 32 decoded bytes in field order |
| policy_epoch | positive u64 big-endian |
| reservation_nonce | positive u64 big-endian |
| issued_at_ms | positive u64 big-endian |
| expires_at_ms | positive u64 big-endian |
| domain_c_challenge | 32 decoded bytes |
| sighash_type | one byte 00 (SIGHASH_DEFAULT) |

Hex strings must be exactly 64 lowercase ASCII hex digits; unsigned_txid
is Bitcoin display order, while BIP-341 component hashes are digest bytes
without reversal. domain_c_key_id denotes a pinned signer identifier;
its derivation/enrollment must be specified at the key-verification gate.
All four integer fields are canonical positive decimal strings at the
JSON interface, with no leading zero, so all runtimes preserve u64 values.
Expiration must strictly exceed issuance. Actual freshness, allowed TTL,
epoch and replay checks are separate stateful gates.

Exactly the specified fields are required. The one-shot Rust and Node
test CLIs accept only compact JSON in the table's field order (no newline),
reject duplicate keys, missing/unknown fields, noncanonical transport and
inputs larger than 4096 bytes. Python accepts a validated dictionary;
a future raw transport parser must reject duplicate fields before forming it.
The output is lowercase message hex. Transport framing is not part of
the signing message. The future authenticated IPC transport is not implemented.

## Golden vector

Synthetic fields and fixed timestamps, 502 bytes, SHA-256:
`1d3f40f41dac65e289568a393744607b2d28d1b5a89ff7ff82950d9eeddbfc25`.

The test vector includes an epoch above JavaScript's safe integer limit
and the maximum u64 nonce. Tests compare complete bytes in Python, Rust
and Node, reject invalid fields and assert binding of each mutable field.
These are protocol test fixtures, not real authorization credentials.

## Remaining trust requirements

Encoding commits to supplied digest values; it does not derive them from
transactions, prove UTXO authenticity, verify PQ signatures, establish
governance evidence, enforce freshness or confer signing authority.
Domain B and C must independently reconstruct commitments and authenticate
the same full bytes using a pinned ML-DSA-65 quorum. The public-key and
signature encoding, policy evidence and key enrollment rules remain
future gates. No signer or network functionality is introduced.
