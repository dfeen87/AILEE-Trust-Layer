# Integrated Domain C synthetic co-signature release

Research-only Linux fixture; not an operational signer. The only new release
operation is fixture_cosign, explicitly enabled by fixture_cosign=true in
local enrollment. It uses exactly the publicly known scalar 1, five fixed
public test role keys, the hard-coded synthetic two-input transaction ID,
fixed prevout amounts and the matching fixed descriptor. No real secret
can be loaded or supplied; no arbitrary transaction or digest can be signed.
Never fund the fixture keys. There is no network or broadcast capability.

Under the same permanent state lock, the operation verifies the pinned
ML-DSA quorum and three evidence signatures, receipt freshness and
challenge/nonce/epoch/containment, strictly parses the PSBT, reconstructs
all transaction commitments, derives the Taproot output and control block
and verifies operator Schnorr signatures for both inputs. Only after these
checks does it create two test signatures, self-verify them and add BIP371
Taproot script signature fields. No signature bytes leave the process until
durable nonce/challenge consumption and final freshness recheck; the lock
is held through stdout flush. Failed/ambiguous postcommit delivery is not
refunded. Existing stateless verification cannot emit a signature, and
ordinary consume is rejected in fixture enrollment. No release through
the existing structural or operator inspection interfaces.

The fixture request and approvals are synthetic. The independent Python
test verifies both returned Schnorr signatures and equality of all other
PSBT fields, rejects invalid quorum/evidence/operator signatures, replay,
concurrent duplicate release and containment. This demonstrates a
candidate integration sequence only; it does not establish actual UTXO
existence, true independent policy/chain/runtime evidence, real private key
isolation, rollback-resistant custody, Bitcoin consensus or mainnet safety.
Production/general key loading remains deliberately absent. The native
candidate lockfile still requires review and commitment; live regtest
consensus experiments and real evidence producers are separate gates.
