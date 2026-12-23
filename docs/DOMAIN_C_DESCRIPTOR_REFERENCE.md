# Domain C fixed Taproot public reference (A-04.2)

This step adds a Python public-only reference constructor using the existing
optional wallet ecdsa dependency. It is deliberately not the future Rust
signer, a generic Miniscript compiler, or a wallet funding tool.

The exact fixed two-leaf descriptor from the Domain C specification is
compiled into its expected Tapscript byte sequences, BIP-341 tagged leaf
hashes, sorted branch root, output key and both control blocks. The
descriptor commitment is SHA-256 of the exact lowercase ASCII descriptor
without whitespace or Bitcoin Core descriptor checksum; that checksum is
not this cryptographic commitment. Fixed ordered x-only keys only;
all five roles must be distinct and not equal to the NUMS internal key.
The API only supports the regtest research profile. Bitcoin scripts and
Taproot output keys themselves are network-independent; a regtest API
label cannot prevent someone from using the same script on another chain.

The golden vector uses publicly known test points G through 5G, calculated
with a separate SHA-256 / OpenSSL-backed public point calculation. These
keys are NOT suitable for real funds. Tests check canonical output, role
substitution, invalid keys, and profile restrictions. The dedicated wallet
CI suite requires the ecdsa dependency and executes the tests.

Remaining gates: independent Bitcoin Core descriptor compilation and
scriptPubKey comparison, Rust reference agreement, actual consensus
spend/recovery testing, trusted policy evidence, PQ receipt protocol and
isolated signing. Passing deterministic reference vectors is not
consensus validation or proof of non-bypassable key custody.

References: BIP-340, BIP-341, BIP-342, BIP-379, BIP-387, BIP-68, BIP-112.
