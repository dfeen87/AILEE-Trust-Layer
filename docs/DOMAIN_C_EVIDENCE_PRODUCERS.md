# Fixture-scoped independent governance evidence producers

A-04.8 research step. Three separate local process invocations use different
ML-DSA-65 private keys and role-specific local files. The operator request
contains only receipt, PSBT and reservation approvals. No caller-controlled
role, secret, local policy, chain view, executable path or observation time.
The trusted launcher selects role and local paths; the CLI checks private
regular file permissions, ownership and link count, rejects symlinks and
duplicate JSON keys, and emits no affirmative result on errors.

All three producers are strictly restricted to the existing synthetic txid,
known public test descriptor, fixed prevout amounts and regtest receipt
profile. They verify the native PQ reservation quorum and independently
reconstruct Python transaction commitments and operator Schnorr signatures.
The policy producer compares the actual ordered outputs against local intent,
checks local policy/epoch commitment, fee/spend bounds, intent time and
containment snapshot. The versioned fixture intent and policy digest
formats are not the existing Stage I intent format.

The chain producer compares all ordered input identities, amounts and
scripts against a fresh locally configured synthetic unspent snapshot.
The signed observation time is the snapshot time, not the signing time.
No Bitcoin Core connection or actual UTXO observation exists. The runtime
producer compares independently reconstructed commitments against the
pinned Rust operator inspector, verifying the executable digest before
invocation. There is no live RPC here; offline-only fixture profile.

The integrated release experiment now obtains real evidence from the three
processes rather than constructing role signatures directly in the test
harness. It also checks denial for altered local policy, intent, containment,
chain snapshot/source/time, verifier hash, wrong role key and inadequate PQ
quorum. Existing integrated release/replay/concurrency tests remain.

This is source-side validation for a fixed synthetic fixture, not production
evidence, a generic signing service or independent administration. Local
configuration, snapshot freshness/accuracy, trusted filesystem ancestors,
clock and binary immutability are assumptions. The harness creates all keys
and local files under one account; actual OS isolation, trusted policy state,
authenticated live chain producer, runtime provenance and IPC are separate
requirements. No general Bitcoin signing or mainnet operation is enabled.

## Authenticated source snapshots

The source layer is now distinct from the final policy, chain and runtime
evidence producers. Three additional ML-DSA-65 identities are enrolled,
disjoint from all reservation, evidence and IPC client keys. A trusted
local source launcher reads a private observation file, not operator stdin,
and signs a canonical domain-separated snapshot containing role, exact
canonical producer configuration digest, exact binary receipt digest,
observation time and local facts. Each producer uses an explicit expected
raw config digest supplied by its trusted supervisor, and reads the
signed snapshot from a separate private file. Operator request schema
remains unchanged. Every producer verifies the pinned source signature,
role, context and age before validating the underlying fixture facts.

The final existing v1 Domain C attestation carries the original source
observation time, not a refreshed signing timestamp. The observation
cannot predate receipt issuance; it is current for at most 30 seconds.
Chain snapshot time must agree with the signed source time. Policy intent
must remain valid until receipt expiry. Wall and monotonic elapsed time
are compared during producer validation. New tests exercise tampering,
wrong source key, role substitution, wrong configuration digest, key
overlap, receipt replay, observation mutation and a signed snapshot
predating the receipt, with a positive control and unchanged state.

Trust boundaries: this authenticates local synthetic observations, not
their real-world truth. The source launcher trusts its local observation
file, config pin selection and host clock. Source and evidence keys are
distinct but held under the same test UID. Domain C still verifies the
existing final evidence signatures rather than independently validating
the upstream envelope; a compromised producer can bypass its checks.
No source attestation can establish live chain facts, independent policy
administration, physical key isolation or real-time revocation. Runtime
executable immutability and trusted filesystem ancestors remain
assumptions. No general signer or live Bitcoin Core integration.
