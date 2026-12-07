# Phase 6: local Secure Enclave capability check

On the Mac, macOS 26.7.4 with installed Swift 6.4, CryptoKit reported
`SecureEnclave.isAvailable == true`. A fresh nonpersisted P-256 signing fixture
used the [Apple Secure Enclave signing API](https://developer.apple.com/documentation/cryptokit/secureenclave/p256/signing/privatekey)
to sign a constant test message, and the corresponding public key verified
the signature. Authentication interaction was disabled. The runner did not
query or access existing key material, persist the new key representation, or
export a public key/signature. The [summary result](../benchmarks/phase6_secure_enclave_capability.json)
records only capability and scope flags.

```sh
swift scripts/phase6_secure_enclave_capability.swift --output benchmarks/phase6_secure_enclave_capability.json
```

**This is a hardware API capability smoke, not Phase 5C hardware validation.**
The installed SDK's Secure Enclave signing interface supports NIST P-256, while
the existing Phase 5C registries support Ed25519 and secp256k1. No silent
algorithm changes, protocol verification changes, key migration or attestation
claims were made. To validate actual protocol hardware custody, select a
compatible dedicated test signing device or review an explicit P-256 protocol
extension, then verify independent key custody, integration and evidence with
the qualified reviewer. The independent review and compatible signer gates
remain pending.
