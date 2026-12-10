# Domain C clean installation qualification (A-04.7 / A-04.8)

Research profile only: Linux x86_64, CPython 3.11.18, Rust 1.100.1,
enrolled synthetic outpoints. No actual funded UTXOs or live chain.

The source distribution explicitly includes the isolated Rust manifest,
lockfile, lock digest, Rust source and shared root Rust source. Both
Node .mjs resources are included. CI builds a wheel and sdist using
version-pinned setuptools and wheel in a new build venv, checks contents,
extracts the sdist into a temporary directory, verifies its exact Cargo
lock and performs frozen cargo check. It builds a second wheel from the
extracted sdist. Neither test uses an editable install. Two fresh venvs
install their respective wheels and the hash-checked qualification
dependencies offline; pip check and isolated imports must succeed.

The three release executables are copied from the successful clean-build
comparison and matched against its recorded SHA-256 hashes. The installed
Python preflight validates a separately provided exact manifest digest,
the synthetic profile, complete executable set, owner, file type, link
count, write permissions, executable bit and file hashes. It verifies
required crypto imports and returns only an installation status, never
an authorization. Wrong manifest, missing/modified/symlink binary and
missing crypto dependencies must fail. Missing native enrollment must
deny and never initialize state. The preflight is an explicit supervisor
step, not an automatic OS launch guard; trusted parent directories and
protection from changes after verification are required.

The full 67-record integrated falsification suite is repeated with
installed wheel imports and release binaries, in a separate temporary
directory containing only qualification harnesses, not package source.
The source-rebuilt wheel also receives the offline install and startup
checks. Reports and installed falsification JSONL are retained in CI.
No secret custody files are uploaded; the installation test directory
is temporary. No changes to root version or published release.

Limitations: current Python wheel hash lock is generated in CI and not
yet permanently committed; packaging tool versions are pinned but hashes
are not externally pinned. The runner and C toolchain are not fully
hermetic; release comparison is same-host and provenance unsigned.
The manifest digest must come from a trusted independent channel, not
from the untrusted installation itself. This qualification does not
provide a signed installer, automatic service startup, separate UIDs,
hardware custody, external continuity anchoring, live Core integration
or mainnet support. Tests are pending CI; deployability remains unproven
until the installed-artifact checks pass.
