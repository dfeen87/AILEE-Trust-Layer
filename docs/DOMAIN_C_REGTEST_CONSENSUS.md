# Domain C isolated Bitcoin Core consensus experiment

Descriptor-level live regtest experiment for the Domain C two-leaf Taproot
design. Fresh Bitcoin Core 28.1 process, disposable datadir, loopback
cookie RPC, disabled peer network, no external wallet or input transaction.
The historical binary is an experimental version pin, not a recommendation
for public network operation. Archive digest pinned from the identical
all.SHA256SUMS blob b826ef5ce20b89789be0277a92c5d04e8b1b3b71
published by 0xb10c and achow101 in bitcoin-core/guix.sigs/28.1.
Checksum signatures were not independently verified. Python test versions
are pinned; permanent wheel hashes remain outstanding.

Five ephemeral test keys; Python independently constructs the operational
and CSV recovery tree, Core derives the descriptor address. Two actual
locally mined regtest funding outputs are observed via gettxout.
Seven spend scenarios test operator-only, enforcer-only, modified-output,
immature two-key recovery and mature single-key recovery rejections;
both operational keys and mature two-key recovery should mine successfully.
Each uses testmempoolaccept and generateblock with raw transaction inclusion.
Rejected blocks must leave height/tip unchanged and provide a block
validation diagnostic; accepted blocks must contain the transaction.
No mainnet, testnet, real funds or external peers.

The harness directly holds disposable test keys; it does NOT ask the
integrated Domain C signer to sign live UTXOs. The latter retains its
synthetic-outpoint restriction. Core enforces Schnorr/Tapscript and CSV,
not PQ authorization, IPC, policy, containment or temporal state.
End-to-end governed live signing, independent authenticated live chain
observations, actual custody isolation and external continuity protection
remain outstanding. No quantum resistance or retroactive revocation
claim. All results pending CI.
