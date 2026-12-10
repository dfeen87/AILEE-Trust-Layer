# Domain C research qualification checkpoint

**Research-only. Do not use to protect real funds. No production wallet,
mainnet signing, production security guarantee or claim of Bitcoin Layer-1
post-quantum resistance.** The MIT license and its notices remain unchanged.

## Verified evidence

The following evidence was inspected from the GitHub Actions artifacts,
whose downloaded ZIP SHA-256 digests matched the workflow metadata.
These are earlier qualified workflow snapshots, not results for subsequent
changes.

- Native qualification PR run 48467342246, source PR head
  6a36182ba5919d0bd799c0212174df25840bd7ab. Artifact 16364726890,
  ZIP SHA-256 7dbe3807c5ebbe83e540619e193025288988357e49c91c05697c062ba7677eba.
  The build record identifies CI merge checkout
  936cbc8503a89c041c2100ba0a1016821c542c37.
- Integrated synthetic falsification: 67/67 JSONL entries passed in the
  source-tree harness; 67/67 passed in the installed release harness.
  These are separate runs of the same experimental suite, not 134 distinct
  attacks. Clean installation report: six of six checks passed.
  Two same-runner clean release builds matched on all three executables.
  Mandatory RustSec audit passed in the qualification job.
- Bitcoin Core PR run 48468380555, PR head
  aa8d388a7cbd268bad46c051b513f58b83414a1e. Artifact 16364142335,
  ZIP SHA-256 c531eab5bb2f5819f34cc5b34bdbe4491c3d3e5ba7719dbb7c746bf7d63ef2e5.
  Report SHA-256 3876abc35772269f90ecc453506ada9d6805f40b3d0eb3f06de335917a5b93fc.
  Core 28.1, ten of ten recorded checks passed. Five prohibited spending
  scenarios denied by mempool and direct block validation; operational
  two-key and mature two-key recovery spends mined successfully.
  Descriptor agreement, funded UTXO observation and final chain checks
  also passed. Final local height 114. No external peers or real funds.

## Persistent dependency pin

The eleven-wheel candidate lock from artifact 16364726890 is committed
byte-for-byte as rust/domain-c-pq-preview/qualification-wheels.lock.
SHA-256 884e39c16547c062661e85ec56baa097397b5c43a5a1c147c1194d027d9098e9;
Git blob db4b89241758ef3499a98cb3f8cede252521d351.
Both native and consensus workflows now enforce these hashes on download
or installation; the inventory check rejects missing or changed committed
lock. The sdist carries the lock. Requalification of this new pin is
required; build-only packaging tools remain version-pinned but not
hash-pinned. Same-host build comparison is not independent reproduction.

## Interpretation and unresolved work

The integrated synthetic execution path and the separately funded
descriptor consensus experiment are complementary, not an end-to-end
governed live-signing experiment. The latter uses disposable test keys
in its harness; the native signer remains restricted to synthetic
outpoints. Bitcoin consensus enforces classical Schnorr/Tapscript and
CSV rather than ML-DSA approvals, policy, IPC, time or containment.
The conditional operational spending claim assumes key isolation and
classical signature security, and does not revoke already released
signatures. Recovery is an explicitly distinct spending path.

End-to-end governed live UTXOs, independently authenticated live chain
observations, independent upstream source verification inside Domain C,
separate administrative domains, hardware custody, external continuity
anchors, cross-host reproducibility and signed provenance remain research
objectives. Coordinated rollback or compromise of the common trusted
host is outside the local guarantee. No production release or assurance
is implied by this checkpoint.
