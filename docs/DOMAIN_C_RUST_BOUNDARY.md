# Domain C restricted Rust boundary — public binding stage

This commit adds a restricted Rust executable, not an operational signer.
The only operations are status and inspect_binding. Both explicitly report
signing_enabled=false and authorization_granted=false. No key loading, private
key material, signature generation, generic signing or state mutation exists.
Unsupported operations and unknown request fields are rejected.

The inspector reconstructs the display-order unsigned transaction ID and
all five BIP-341 transaction-wide component hashes independently from exact
non-witness unsigned transaction bytes and the ordered supplied prevout
records. It validates the canonical v1 receipt using the same Rust codec as
the existing interoperability checker, then compares all six commitments.
The test computes the reference independently with Python hashlib and struct.

Restricted research profile: transaction version 2, 1–128 inputs and outputs,
empty scriptSig, no witness serialization, distinct non-null outpoints,
ordered explicit prevout identities, P2TR prevout scripts, bounded canonical
CompactSize, satoshi ranges, conservation, exact EOF and request limits.
Output scripts are opaque, not policy-validated. The 64 KiB transaction cap
and 256 KiB request cap are prototype limits, not consensus limits.

Binding agreement does not authenticate the receipt, establish actual UTXO
existence, verify descriptor ownership or change, verify an operator Schnorr
signature, compute or authorize a signing digest, or prove policy compliance.
The supplied prevouts and receipt are untrusted. Regtest is a receipt profile,
not a property that raw Bitcoin transactions can prove. No signing permit
is returned. This executable is not an isolated deployed service.

Next required gates before any Bitcoin private key is introduced: independent
Rust descriptor derivation and strict PSBT parsing; pinned ML-DSA-65 quorum
and evidence verification in the isolated TCB; local trusted chain/policy
context reconstruction; Rust persistent state with serialized containment,
freshness and release; reviewed locked Bitcoin cryptographic dependencies;
operator signature verification; live regtest consensus experiments.
The Python state/authorization results cannot serve as transferable permits.

Run the dedicated CI job or build the public binary with:
    cargo build --locked --bin ailee_domain_c_signer
    AILEE_REQUIRE_PSBT_RUNTIMES=1 python -m pytest tests/test_domain_c_rust_boundary.py

No new Cargo dependencies or change to Stage I signing/RPC behavior.
