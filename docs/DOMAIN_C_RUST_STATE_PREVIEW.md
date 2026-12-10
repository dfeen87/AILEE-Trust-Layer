# Domain C native Rust persistent state preview

Linux-only public authorization research boundary. No private Bitcoin key,
signing operation, or transferable signing permit. The earlier stateless PQ
test operation remains available for cryptographic interoperability only;
it cannot consume state or authorize signing.

The trusted local harness selects enrollment path, private state directory
and administrative operation on the command line. Exact enrollment file
bytes are SHA-256 pinned. An explicit provision operation creates a permanent
private lock inode and initial state; absent, corrupt, or ambiguous enrolled
state is never automatically recreated. State directories and ancestors must
remain under trusted administrative control. File checks reject symlinks,
group/other permissions, hard-linked files and ownership inconsistent with
the directory. They do not protect against a malicious same-user process.

Linux file locking serializes state reads, challenge creation, native
ML-DSA quorum/evidence checks, nonce and challenge consumption, and
containment. Busy requests fail rather than retry. Challenge randomness is
from the kernel CSPRNG; 60-second challenge lifetime. State pins and exact
policy epoch are immutable in this prototype. The local clock high-water mark
persists across successful mutations, and freshness is rechecked immediately
before consumption. Containment does not require a working clock. There is
no operational clear or policy transition.

The entire state is written to a new private pending file, synced, atomically
renamed under the lock, and the directory synced before returning an audit
result. A leftover pending file fails closed, requiring offline review; an
ambiguous commit is never refunded or automatically retried. State includes
a canonical SHA-256 checksum, sequence, challenge records and consumed nonce
records. Maximum 4096 challenges and 2 MiB serialized state; exhaustion
fails closed, with no pruning. These are deliberate research limits.

The checksum is not an authentication mechanism against malicious writes or
snapshot restoration. Trusted filesystem and clock assumptions still apply.
An external rollback-resistant anchor, independent administrative isolation,
trusted transaction reconstruction and actual signature-release linearization
are required before introducing a signing key. The process-death experiment
tests advisory lock release; the pending-file case simulates an interrupted
write, not a physical power-loss guarantee. The successful consume response
is only an audit result, with signing_enabled and authorization_granted false.

Dedicated CI runs real cross-process experiments with ephemeral Python
ML-DSA-65 keys and the Rust verifier; no test funds or broadcast.
