# PSBT transaction binding (A-01)

For this regtest-only, non-broadcasting adapter, derive the request ID from the
unsigned BIP-174 v0 PSBT **before** collecting independent intent approvals or
hybrid governance signatures:

```python
from ailee.domains.wallet_governance import psbt_request_id

request_id = psbt_request_id(unsigned_psbt)
# Set this exact request_id on both WalletCandidateTx and IntentRecord.
# Collect quorum intent approvals, then classical and PQ governance signatures.
```

The versioned format is `ailee-psbt/v1:<Bitcoin txid>`, using the double-SHA256
hash of the global unsigned transaction in Bitcoin display byte order. Both
existing signed commitment formats already include request_id. Legacy unbound
request IDs are rejected by this adapter; other wallet governance APIs and
historical commitment formats are unchanged.

The adapter independently hashes the global unsigned transaction in both PSBTs
and compares them with the authenticated request ID. Bitcoin Core's decoded
unsigned and finalized txids must agree. This binds version, input sequences,
outpoints, output scripts/values and locktime. It does not bind witness bytes,
authenticate the RPC node independently, provide full PSBT parsing, or enforce
a non-bypassable signing or broadcast boundary. These are separate audit gates.

The tests in `tests/test_wallet_psbt_transaction_binding.py` exercise the
binding gate; they are not live Bitcoin Core integration tests.
