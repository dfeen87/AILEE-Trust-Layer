# Phase 6: isolated regtest PSBT functional conformance

The earlier [metadata smoke](./PHASE6_REGTEST_METADATA_SMOKE.md) now has an
explicit opt-in follow-up in the same isolated runner. It still creates a
fresh disposable Bitcoin Core v30.2.0 regtest node with network disabled,
loopback-only RPC, a separate cookie and temporary state. Input coins and
recipient/change addresses are created by this fresh fixture wallet only.
The runner does not accept external PSBT, wallet, address or node inputs.

In PSBT mode, it constructs a nominal unsigned fixture, verifies decoded input,
outputs, exact amount and fee against its isolated UTXO, and binds the unsigned
transaction ID into the simulator request identifier. An ordinary missing-intent
decision remains non-authorizing and leaves the offline spend ledger unchanged.
The valid independent intent quorum then produces the governed simulation
decision and a successful witness commit. Only after that check does the
disposable Bitcoin Core wallet sign/finalize its own fixture. The final decoded
input, outputs, amount, fee, transaction ID and fee-rate limit are checked;
the local node's non-submitting `testmempoolaccept` check confirms normal native
transaction admissibility. The actual node mempool and source UTXO remain
unchanged and the node is stopped and removed.

**Result:** all asserted checks passed. The report in
[`benchmarks/phase6_regtest_psbt_conformance.json`](../benchmarks/phase6_regtest_psbt_conformance.json)
does not store raw transactions, PSBTs, addresses, keys or cookies. There was
no submitted or broadcast transaction. The HMAC signature used in Phase 5C's
candidate is still a synthetic model signature; the Bitcoin Core signature is
independently produced afterwards by its test wallet. Thus the experiment is
native signing and dry-run conformance of a narrow fixture, **not** evidence
of an enforced production signing boundary or complete Bitcoin integration.

Reproduce only with a local Bitcoin Core installation:

```sh
python -m scripts.phase6_isolated_regtest_smoke --psbt-check --output benchmarks/phase6_regtest_psbt_conformance.json
```

The production adapter contract, real cryptographic commitment mapping, full
custody boundary, hardware-backed protocol signer, and independent assessment
remain separate prerequisites for deployment claims.
