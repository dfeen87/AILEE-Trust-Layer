# Domain C native ML-DSA-65 dependency qualification

This isolated, public-only Rust preview implements a minimum two-key
reservation quorum using RustCrypto ml-dsa 0.1.2. It shares the existing
canonical Rust receipt codec and uses exact FIPS 204 raw key/signature
lengths, pure ML-DSA with empty context, SHA-256 key fingerprints,
distinct locally enrolled keys and exact wallet/descriptor/leaf/signer/
policy/epoch pin comparison. Every presented signature must verify.
The enrollment path is chosen by the trusted test harness, not by an
operator request. The preview accepts no private keys and exposes no
signing operation. Successful verification is not authorization.

The root Cargo.toml, Cargo.lock and locked offline runtime are unchanged.
The separate candidate workflow resolves an initial candidate lockfile
if absent, uploads the lock and metadata for review, then builds with
--locked and runs real Python-generated ML-DSA-65 interoperability
cases. This is dependency qualification, not a reproducible release
until the generated lock is reviewed, committed, and verified on clean
builds. RustCrypto upstream states its implementation has not been
independently audited; review the entire resolved dependency graph and
security advisories before any integration into a signing TCB. No
unverified hand-written lockfile or fallback verifier is used.

The native preview establishes only receipt signature authentication
against supplied local pins. It does not yet enforce local transaction
reconstruction, independent evidence producers, evidence verification,
freshness, state, containment, Bitcoin signature verification or
private-key isolation. No release path is enabled. The Python-generated
test signatures and public keys are ephemeral and for research only.
