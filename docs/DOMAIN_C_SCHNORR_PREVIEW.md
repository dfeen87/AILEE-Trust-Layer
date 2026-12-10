# Domain C operator Schnorr verification qualification

Public-only isolated candidate executable: ailee-domain-c-schnorr-preview.
Uses rust-bitcoin 0.32.7 and its secp256k1 backend; no custom curve arithmetic
or signing code in the executable. The existing root structural boundary
is extracted into a shared module without changing its public-only behavior.

First, strict PSBT v0 inspection verifies the fixed script tree and six
transaction commitments. The candidate then parses the same PSBT with
rust-bitcoin, validates all five x-only role points, reconstructs the fixed
two-leaf Taproot output key and operational control block, and requires
every supplied witness UTXO script to match that descriptor. Exact control
block equality includes parity. Every input must contain a valid operator
Schnorr signature over its independently computed BIP341/342 script-path
SIGHASH_DEFAULT message using all ordered prevouts. No annex, alternative
leaf, alternative sighash, or code separator is supported.

A positive result is operator_signatures_verified_only; authorization_granted
and signing_enabled remain false. Role keys and UTXOs are supplied by the
caller, not yet independently enrolled or authenticated chain facts. No
change policy, PQ state integration, custody, signing, or broadcasting is
implemented in this executable. It is not a consensus validation result.

The native candidate workflow qualifies the additional dependency in the
isolated crate and tests real independent Python-generated Schnorr signatures
for synthetic two-input fixtures. Tests include signature forgery, input
index substitution, parity, amount and output mutation with recomputed
receipt commitments, and wrong descriptor output script. The root Cargo
manifest and lock remain unchanged. The candidate lockfile still needs
review and commitment before integration into any signing TCB.
