// Fresh, nonpersisted capability fixture only. No existing keys, keychain
// queries, wallet credentials, public key/signature export, or user prompts.
import CryptoKit
import Foundation
import LocalAuthentication

var report: [String: Any] = [
    "protocol": "phase6-secure-enclave-capability/v1",
    "secure_enclave_api_available": SecureEnclave.isAvailable,
    "algorithm": "NIST P-256 ECDSA",
    "matches_current_phase5c_intent_algorithms": false,
    "existing_keys_accessed": false,
    "key_representation_persisted_by_runner": false,
    "signature_or_public_key_exported_by_runner": false,
    "independent_hardware_attestation_performed": false,
    "scope": "Platform capability only; not Phase 5C hardware-backed authorization validation"
]

if SecureEnclave.isAvailable {
    let context = LAContext()
    context.interactionNotAllowed = true
    defer { context.invalidate() }
    do {
        let key = try SecureEnclave.P256.Signing.PrivateKey(authenticationContext: context)
        report["fresh_hardware_api_key_generated"] = true
        let fixture = Data("AILEE Phase 6 disposable signing capability fixture".utf8)
        let signature = try key.signature(for: fixture)
        report["fixture_signature_verified"] = key.publicKey.isValidSignature(signature, for: fixture)
    } catch {
        let typed = error as NSError
        if report["fresh_hardware_api_key_generated"] == nil {
            report["fresh_hardware_api_key_generated"] = false
        }
        report["fixture_signature_verified"] = false
        report["error_domain"] = typed.domain
        report["error_code"] = typed.code
    }
} else {
    report["fresh_hardware_api_key_generated"] = false
    report["fixture_signature_verified"] = false
}

let bytes = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
let text = String(decoding: bytes, as: UTF8.self) + "\n"
let args = CommandLine.arguments
if args.count == 3 && args[1] == "--output" {
    try text.write(toFile: args[2], atomically: true, encoding: .utf8)
} else if args.count != 1 {
    fatalError("Usage: swift phase6_secure_enclave_capability.swift [--output path]")
}
print(text, terminator: "")
