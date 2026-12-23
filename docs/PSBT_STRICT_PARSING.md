# A-06: strict PSBT v0 structural validation

All three runtime implementations consume exactly one global map and the
input/output map counts derived from the unsigned transaction. They reject
truncated data, duplicate full keys within each map, noncanonical CompactSize
(including key types), invalid singleton key data for selected standardized
fields, v2-only fields, nonzero versions, missing maps and trailing bytes.
They validate selected nested encodings: witness UTXO amount and script
length, sighash field length, and finalized witness stack framing.
Python and Node additionally enforce canonical Base64; Rust receives the
decoded bytes as hex. Unknown key/value pairs remain opaque and may appear
in separate maps. The adapter retains its native SegWit/regtest restriction.

This is structural validation, not exhaustive BIP-174 field-semantic validation.
Bitcoin Core remains responsible for interpreting other standardized fields,
UTXO authenticity, signature and witness-script validity, and mempool rules.
PSBT v2 is intentionally unsupported. The regression matrix submits malformed
signed PSBTs to each real runtime independently; the positive control prevents
a universally rejecting parser from passing. The tests do not spend funds.
