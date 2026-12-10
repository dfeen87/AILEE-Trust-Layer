# Domain C restricted PSBT structure inspection

Public-only extension of ailee_domain_c_signer. New inspect_psbt operation
accepts lowercase hex PSBT v0, exactly five ordered public role-key
encodings, and a canonical pre-sign receipt. It independently constructs
both fixed Miniscript leaf byte sequences, their BIP-341 tagged hashes,
sorted branch root and descriptor digest. No secp256k1 implementation
is added: public-key encodings are range/length checked, not curve-lift
verified. Output-key tweak and control-block parity verification remain
mandatory later gates. The supplied role keys are not trusted enrollment.

This intentionally narrow BIP-174/371 profile requires one global unsigned
transaction, complete input/output maps, witness UTXO, exactly one
operator Taproot script signature (64 bytes, matching key and leaf),
one operational leaf with the expected NUMS internal key and sibling hash,
and empty output maps. Optional explicit default sighash, internal key and
merkle root must agree. Unknown keys, duplicate keys, key-path signatures,
finalized fields, extra leaves, PSBT v2, alternate sighash, noncanonical
CompactSize, and trailing data fail. All six transaction commitments are
independently reconstructed from the PSBT's actual transaction and witness
UTXO data and compared to the receipt.

This is structural inspection only. The test deliberately uses synthetic
prevouts and zero-filled signatures to demonstrate that structure is not
cryptographic validity. Actual UTXO existence, enrolled descriptor
ownership, point lifting, output tweak, control block parity, change
ownership, operator signature authenticity, native PQ and state checks
remain unimplemented in Rust. Both success flags remain false.
No key loading or signing API is introduced.

The deterministic Python fixture reconstructs leaf bytes and commitments
without invoking the Rust implementation. Dedicated CI exercises the
real executable with positive and malformed cases.
