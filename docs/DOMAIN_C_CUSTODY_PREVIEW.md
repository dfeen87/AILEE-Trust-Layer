# Regtest signer enrollment and local custody qualification

A-04.8 candidate, Linux only. The separate executable
ailee-domain-c-custody-preview accepts exactly three trusted local CLI
arguments: absolute private configuration path, absolute pre-existing private
custody directory and provision or status. It does not read operator requests
or implement sign, export, import, rotation or reset. It never touches a
network. Do not fund these descriptors or use for mainnet.

Provision validates the regtest profile, wallet identifier, immutable epoch,
policy hash, four distinct valid x-only operator/recovery points, NUMS
exclusion and distinct ML-DSA-65 quorum/role pins. It generates the enforcer
secret internally from Linux kernel randomness, derives the fixed two-leaf
Taproot descriptor with rust-bitcoin and emits only its public manifest.
The manifest pins exact configuration bytes, public key fingerprint,
descriptor hash, operational leaf, output script and control block.
No caller-supplied enforcer secret or digest is accepted.

A permanent exclusively created lock/marker prevents repeated provisioning
even after loss of a key or manifest. Files are created with mode 0600,
exclusive creation and no-follow flags; private regular file metadata,
effective UID and single hardlink are checked on opened file descriptors.
Each key and manifest file and the containing directory are synchronized
before returning the public report. An interrupted provisioning fails
closed; no online repair. Status recomputes the public descriptor from
the stored secret and local config and rejects any mismatch or malformed
manifest. Separate processes serialize custody operations using the
permanent lock.

This is plaintext local custody, not encrypted storage, hardware-backed
custody or protection from the same UID/root. The directory and ancestors,
kernel, process invocation, file system and machine are trusted. Memory
zeroization is not guaranteed; ordinary Rust copies and compiler behavior
may retain key material. No automatic backup, recovery, external rollback
anchor, separate UID daemon, secure IPC, key transfer or production signing
integration exists. The custody binary cannot generate a Bitcoin signature;
the fixed synthetic signing binary remains separate. The generated public
manifest is not permission to sign and is not a deployed wallet enrollment
until combined with independently verified evidence, persistent state,
authenticated IPC and an isolated signing boundary.

Dedicated CI uses ephemeral secrets and independently compares the resulting
descriptor to Python, exercises concurrent one-time provision, key and
manifest substitution, permissions, symlinks, hardlinks, configuration
changes and interrupted/missing state. The controlled harness reads the
ephemeral key only to independently verify the public binding; the native
binary has no export operation. No actual funds or live consensus tests.

## Enrolled synthetic signer integration

The integrated signer now uses the same native custody implementation as
the provisioning executable. The trusted enrollment pins the absolute
config and custody paths and the SHA-256 of the exact canonical manifest.
The custody loader holds its exclusive lock, checks private file properties,
reconstructs the manifest from the secret and validated regtest config,
and compares wallet, policy, quorum, authorities, descriptor, leaf and key
identity against Domain C enrollment. The custody lock remains held through
response flush. Missing, changed or insecure custody fails closed. The old
public scalar is not accepted by the integrated release path. Public golden
vectors remain in the verifier-only tests.

The integrated qualification generates a fresh enforcer key via native
custody, and ephemeral operator and recovery keys independently. Both
synthetic input transaction identifiers are derived from a domain-separated
hash of the enrolled enforcer public key and input index. The signer and
Python evidence producer independently enforce those identifiers, vouts
3 and 7 and fixed fixture amounts. These are synthetic outpoints, not
observed UTXOs. The transaction and descriptor differ across enrollments.
The evidence configuration binds the role keys and both IPC public keys.
Existing signature, continuity and adversarial checks remain in force.
Additional tests deny insecure secret permissions and modified manifest
without changing durable authorization state.

This is a restricted regtest-profile synthetic experiment, NOT a live
regtest spend or a network-enforced restriction on Schnorr signatures.
Actual Bitcoin Core funding and independently observed UTXOs remain
separate prerequisites. Plaintext software custody, trusted local UID,
filesystem and supervisor remain assumptions. No mainnet integration,
general signing API, automatic migration or real-funds authorization.
