# Domain C — Independent Bitcoin Execution Enforcement
## A-04.1–A-04.7 proposed research specification

Status: design specification; not implemented or independently validated.
Baseline: 3fa69293f5a497c6840bcd18328d3eaf03b57eb0 (Stage I, PR #121).
Scope: isolated Bitcoin Core regtest only; no production funds or broadcasting by the adapter or signer.

### 1. A-04.1: Threat model and proof obligations

Domain A constructs transactions and holds an operator Bitcoin signing key.
Domain B independently evaluates policy and holds PQ reservation-signing keys.
Domain C holds a distinct indispensable operational Bitcoin signing key and
must not expose any arbitrary message/digest signing or key export interface.

Assume Domain A is compromised, including its supplied transaction artifacts,
RPC assertions, and purported evaluation results. The intended guarantee is
conditional on Domain C TCB integrity and key isolation, independent Domain B
policy integrity and PQ quorum unforgeability, classical Bitcoin signature
unforgeability, and the absence of alternative operational spending paths.
A shared compromised OS invalidates the key-isolation assumption.

Let T be the exact unsigned transaction; U the ordered prevout collection
(outpoint, amount in satoshis, scriptPubKey) corresponding to all its inputs;
and Gamma the context (network genesis hash, wallet, descriptor commitment,
operational leaf, signer identity, policy commitment and epoch, reservation
nonce, signer challenge, issuance and expiry). Bind all authorization evidence
to this context and to the same spending path.

Define E_BTC as the transaction/policy evaluation predicate, excluding R_B:
classical and PQ authorization evidence, authenticated intent, policy, freshness,
absence of containment, transaction binding, UTXO validation, cross-runtime
agreement, and required RPC boundary compliance. R_B is the independent
authenticated PQ reservation for this exact context. V_C comprises independent
parsing, descriptor and change verification, operator partial signature checks,
local state, and authenticated governance evidence verification. V_D is the
deployment integrity predicate (runtime, artifacts, configuration, keys,
isolation and storage). Some of V_D requires externally established evidence.

Execution-boundary obligation, at the time of release:

    S_C_new(T,U,Gamma,t) => E_BTC(T,U,Gamma,t) AND R_B(T,U,Gamma,t)
                           AND V_C(T,U,Gamma,t) AND V_D(t)

Domain C must independently establish each mandatory predicate or verify
appropriately authenticated evidence from an explicitly trusted authority.
Neither a Domain A boolean nor a PQ signature alone establishes arbitrary
off-chain claims. The pre-signing predicate must not require finalized
transaction bytes, post-signing mempool acceptance, or other circular evidence.
UTXO assertions must be tied to a trusted chain view; a signature committing
to supplied prevouts cannot alone establish their existence or unspent status.

Consensus obligation, for a new governed operational spend with no usable
previously released signature, and under stated cryptographic assumptions:

    X_operational(T,U) => S_C_usable(T,U) AND S_op_usable(T,U)
    NOT S_C_usable(T,U) => NOT X_operational(T,U)

For each governed input, the enrolled descriptor admits only the operational
leaf or the authorized recovery leaf (excluding computationally infeasible
key-path spending under classical hardness assumptions). In mixed-path
multi-input transactions the condition is per input. The initial prototype
only signs transactions spending exclusively enrolled inputs via the
operational leaf.

    X_chain(T,U) => AND_i (X_operational_i OR X_recovery_i)
    X_recovery_i => L_CSV_i AND S_cold_i

The exact contrapositive of the release obligation is that failure of ANY
mandatory predicate prevents a NEW authorized signature release. It does not
retroactively revoke previously issued usable signatures. End-to-end
non-bypassability is a conditional implication for the operational path,
not a claim that Bitcoin validates off-chain policy or that all settlement
is impossible during containment. Recovery is an intentional exception.

Bitcoin Taproot uses classical secp256k1 signatures. The independent PQ
approval layer does not make Bitcoin consensus quantum resistant. A
cryptographically relevant quantum adversary capable of solving discrete
logarithms could invalidate the classical spending assumptions.

### 2. A-04.2: Enrolled Taproot spending descriptor

Schematic descriptor, with fixed distinct x-only public keys for initial tests:

    tr(NUMS_INTERNAL_KEY,{
      and_v(v:pk(K_C),pk(K_OP)),
      and_v(v:multi_a(2,K_R1,K_R2,K_R3),older(10))
    })

Use the BIP-341 NUMS point:
50929b74c1a04954b78b4b6035e97a5e078a5a0f28ec96d547bfee9ace803ac0

Its discrete logarithm is assumed unknown, not mathematically impossible to
obtain. Pin the exact tree, ordered key roles, network identity, leaf versions
and canonical descriptor representation. Independently reconstruct output
scripts, operational TapLeaf hash and control blocks. The recovery leaf
ordering above is deliberate and must not be silently changed. Verify actual
descriptor compilation with a pinned Bitcoin Core version before adopting
any production format.

Operational path: both operator and Domain C signatures.
Recovery path: at least two of three distinct cold keys and a 10-block
relative sequence lock (regtest only). BIP-68/BIP-112 maturity is per UTXO
and requires the appropriate transaction version and input sequence.
The harness must use synthetic funds and explicitly verify maturity boundaries.
All five Bitcoin keys are distinct; Domain B PQ keys are separate.
No general-purpose signing endpoint.

### 3. A-04.3: Pre-signing PQ reservation

Use a separate protocol domain: ailee-btc-presign-reservation/v1.
Existing finalized-transaction receipts MUST NOT authorize Domain C.

Required signed payload:
- schema_version, network_genesis_hash, wallet_id, descriptor_sha256,
  operational_tapleaf_hash, domain_c_key_id;
- unsigned_txid (specify display byte order), sha_prevouts, sha_amounts,
  sha_scriptpubkeys, sha_sequences, sha_outputs, intent_commitment_sha256;
- policy_commitment_sha256, policy_epoch, reservation_nonce, issued_at_ms,
  expires_at_ms, domain_c_challenge, sighash_type (0 only).

Reconstruct all transaction and ordered-prevout commitments independently in
B and C; use BIP-341 serialization for the five SHA-256 component hashes.
Bind all other fields through the signed canonical message. Use BIP-342
script-path signature hashing including input index and operational leaf.
Reject annexes, alternative sighash modes, unexpected script paths and
unsupported PSBT fields in the initial restricted profile. Post-signing
finalized-byte digest and mempool validation are separate later checks.

Proposed initial quorum: at least two distinct pinned ML-DSA-65 approvers.
Count verified identities AND distinct key material, reject duplicate or
unknown keys, enforce enrollment and policy epoch, and never downgrade to
classical-only approval. Challenge generated by C and bound to the session.
Exact byte encoding, field lengths, integer ranges, key/signature formats,
domain separation and cross-language test vectors are a mandatory
implementation prerequisite, not yet frozen by this document. Avoid JSON
number precision mismatches and ambiguous canonicalization.

### 4. A-04.4: Independent Rust signer

Proposed crate rust/ailee-btc-signer, separate from the existing verifier.
Modules: descriptor, psbt, commitments, receipt, policy, state, signer, ipc.
Use established audited-in-scope libraries for Bitcoin, Miniscript, Schnorr,
and ML-DSA verification; lock versions and verify compatibility rather than
implementing cryptographic primitives. No network/RPC inside C.

Restricted IPC: status, create_challenge, authorize_and_cosign,
activate_containment. No generic sign_digest, key export, policy override
or operational containment reset. Authenticated bounded framing, strict
schema, explicit errors without secret disclosure.

Independently parse supported PSBT v0 + Taproot fields; reject unsupported
or ambiguous encodings. Verify all inputs, change derivations, operator
Schnorr signatures for each input, exact PQ receipt, trusted policy evidence,
and local state. Durably consume authorization before generating/releasing
signatures. Generate BIP-340 signatures with auxiliary randomness and
self-verify before returning BIP-371 PSBT_IN_TAP_SCRIPT_SIG entries for the
pinned x-only key and leaf. Do not return any partial response on failure.
Finalize and test acceptance outside C, without broadcast.

### 5. A-04.5: Persistence, replay and containment

Pin wallet, descriptor, policy and signer identities. Persist highest policy
epoch, trusted clock high-water mark, consumed nonces and challenges,
containment, state sequence and previous-state commitment. Nonce uniqueness
must be scoped to the authenticated wallet and signer context. Never silently
initialize missing enrolled state.

Serialize verification/commit/release against concurrent requests and
containment. Recheck mutable gates under exclusive lock immediately before
durable consumption and ensure freshness/containment at the release
linearization point. Containment cannot retroactively revoke signatures.
Durable state commit before any usable signature leaves C.

Crash before commit: no signature. Crash after commit: consumed reservation,
no automatic retry. Missing/corrupted state: refuse signing, enter fail-closed
condition. Persist containment through restart; no Domain A reset. A
two-domain reservation and consumption protocol is not an atomic distributed
commit. Ambiguous outcomes cannot safely trigger budget refunds or nonce
reuse merely because an acknowledgement is missing.

Filesystem durability, permissions and a hash chain do not by themselves
prevent malicious snapshot rollback. Independent rollback-resistant storage
or a trusted continuity anchor is a separate requirement. A process running
on the compromised host does not establish independent key isolation.

### 6. A-04.6: Falsifiable adversarial experiments

Layer I — signer boundary (expected results, not measurements):
E-01 forged receipt: deny; E-02 insufficient distinct quorum: deny;
E-03 transaction mutation: deny; E-04 prevout amount mutation: deny;
E-05 unauthorized change: deny; E-06 expired receipt: deny;
E-07 replay: deny; E-08 replay after restart: deny;
E-09 concurrent replay: at most one release; E-10 epoch downgrade: deny;
E-11 containment: deny; E-12 fully authorized request: release.
Also test descriptor/leaf/network/challenge substitution, alternative sighash,
duplicate keys, state loss, crash boundaries, and rollback with/without anchor.

Layer II — actual Bitcoin Core:
C-01 operator alone: reject; C-02 C alone: reject; C-03 both signatures: accept;
C-04 invalid control block: reject; C-05 unauthorized leaf: reject;
C-06 mutated transaction: reject; C-07 false prevout amount: reject;
C-08 one cold signature: reject; C-09 immature cold quorum: reject;
C-10 mature cold quorum: accept.
Use independent test UTXOs and controlled chain height. Demonstrate script
consensus invalidity using direct block validation where applicable;
testmempoolaccept alone also checks policy, so rejection alone is insufficient.
Funding, mining and block submission are harness-only capabilities; do not
expand Stage I adapter RPC permissions.

Proposed campaign: 10,000 seeded randomized cases, plus deterministic matrix.
Record counts by attack class, false authorization and consensus bypass rates,
positive controls, skips, timeouts and observed reasons; require zero observed
unauthorized releases/settlements and all deterministic positive controls.
Finite tests are not a proof of universal safety. Pin binary hashes, commit,
dependency versions, seeds, public descriptors and sanitized observations.
Do not record private keys or production artifacts.

### 7. A-04.7: Deployment verification

Initial target: isolated regtest research prototype, not production custody.
Clean wheel/sdist installation outside checkout; locked Rust build and artifact
provenance; pinned Node/OpenSSL and actual ML-DSA-65 capability; pinned
Bitcoin Core release with authenticated binary; explicit configuration,
distinct key custody, state permissions and fail-closed missing dependencies.
Required PQ/consensus integration jobs must not silently skip missing
prerequisites. Use a separately controlled host/device for any claimed
independent key isolation; same-host tests demonstrate only modeled logic.

Deployment maturity: mock -> isolated regtest -> separate administrative
hosts -> hardware-backed key custody -> independent security audit.
No production-readiness, consensus upgrade, or quantum-resistant Bitcoin
claim. Real funds are out of scope.

### 8. Implementation sequence and review gates

Preserve Stage I green baseline; add new modules incrementally on PR #121
per maintainer direction. Keep existing finalized-PSBT authorization API
separate from the new pre-signing workflow. Do not remove existing tests.
1. Descriptor construction and deterministic fixtures, no signing authority.
2. Exact receipt schema and interoperable golden vectors, no signing authority.
3. Independent PQ verification and governance evidence trust contract.
4. Persistent state and crash/concurrency tests.
5. Restricted signer integration only after prior gates are demonstrated.
6. Real regtest consensus and randomized adversarial validation.
7. Installation, provenance and independent review.

Open blockers: authenticated evidence for all E_BTC predicates; trusted chain
view and containment synchronization; exact receipt encoding; actual PQ
backend; descriptor compilation; rollback-resistant state and independent
key custody. This document does not resolve A-04 or assert any test passed.

Design Top-Down. Verify Bottom-Up. Iterate Across.
