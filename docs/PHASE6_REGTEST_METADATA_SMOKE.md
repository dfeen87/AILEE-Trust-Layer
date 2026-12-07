# Phase 6: isolated regtest functional smoke (local validation)

## Fixture boundary

The [smoke runner](../scripts/phase6_isolated_regtest_smoke.py) used the installed
Bitcoin Core v30.2.0 executable to start a **new child node** with a disposable
data directory, a separate RPC cookie, explicit regtest mode, no user config,
network disabled, discovery/listening disabled and RPC bound to loopback only.
Before creating a fixture wallet, it required chain `regtest` at height zero,
zero peer connections and the reported network-inactive state. No existing
Bitcoin data directory, wallet, key or real funds were used.

The child created one disposable regtest wallet and mined 101 local fixture
blocks. One mature UTXO was available. The script mapped only its public
metadata (amount, txid, output index and regtest addresses) to the AILEE
offline candidate format. A synthetic HMAC fixture signature and independent
test Ed25519 approvers—not the Bitcoin wallet's credentials—authorized that
candidate through `create_phase5c_governor()` and `evaluate()`.

After the simulator's witness-backed commit, the runner used the same isolated
node's RPC to check that its original UTXO was unchanged, its mempool empty, its
height still 101, its peer count zero and its network inactive. The child node
was then stopped; the disposable state directory was removed. No actual
Bitcoin transaction was constructed, signed or broadcast by the runner.

## Evidence

The [machine-readable result](../benchmarks/phase6_isolated_regtest_smoke.json)
records all successful checks, node version and cleanup status, without storing
the RPC cookie, wallet keys, wallet addresses or UTXO identifiers.

Reproduce only in a local environment with Bitcoin Core and Python dependencies
installed:

```sh
python -m scripts.phase6_isolated_regtest_smoke --output benchmarks/phase6_isolated_regtest_smoke.json
```

This establishes an isolated node/wallet functional smoke plus metadata-only
mapping into an offline simulator. It does **not** establish a Bitcoin PSBT or
transaction-signing integration, consensus policy enforcement, custody security,
hardware-backed authorization, or end-to-end payment execution. A later
regtest integration gate needs a separately reviewed adapter contract, validated
transaction serialization and an explicit test-only custody boundary. The
independent security review and dedicated hardware validation gates are pending.

Follow-up: the separate [PSBT native signing and dry-run conformance](./PHASE6_REGTEST_PSBT_CONFORMANCE.md)
adds evidence without changing this metadata-only experiment.
