# Domain C dependency locking and provenance

The candidate lockfile is the exact Cargo-generated lock from successful
IPC qualification push run 48457919993, commit
4bc1c6a8dbd9e4009d97340343e006e035767441, artifact 16360635157.
Archive SHA-256 verified against GitHub:
64e065ce8cf2a39ac0f304444e11881397bb84e32b44111ea4d13741b633793f.
Cargo.lock SHA-256:
18047c186f30a78af4bc59794fb04c28675e66221d3bd14bac18c7f56dc5ecea.
Git blob ID d94fcc03ae9cdc1ee8cb48c78c960afaa2c4cf59.
54 packages, 53 registry dependencies; all metadata identities match
the lock. Direct pins: bitcoin 0.32.7, ml-dsa 0.1.2, serde 1.0.228,
serde_json 1.0.145, sha2 0.10.9. The root Cargo lock is unchanged.

CI now requires this committed lock, verifies its digest, fetches with
--locked, and compiles/lints with --frozen (locked and offline Cargo
resolution, not an OS-level network sandbox). No automatic lock generation.
The successful prior runner used rustc 1.100.1; the new workflow pins this
toolchain and exact action commit SHAs. The runner image, system compiler
and Python test dependencies are not fully pinned.

The dependency inventory records package/version/source/checksum,
dependency edges, licenses, repositories and build script indicators,
checking Cargo metadata against the locked set. It is an inventory, not
a certified SPDX/CycloneDX SBOM. The unsigned build record binds the
checkout commit, toolchain, lock, manifest, inventory and three executable
hashes. The artifact is not a cryptographically signed attestation or
proof of byte-reproducible binaries.

A separately installed pinned cargo-audit 0.23.0 checks the committed
lock against RustSec with warnings denied and publishes its JSON report.
A failing advisory check must be reviewed and remediated, not suppressed
or silently upgraded. This is a current database check, not independent
source review, cryptographic validation or assurance of absence of
vulnerabilities. The first locked qualification run remains pending.
No production signing enabled. Future work: independent source review,
auditor/toolchain and Python dependency provenance, full signed build
attestations, reproducible clean builds and installation qualification.
