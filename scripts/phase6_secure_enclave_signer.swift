// Device-local Apple Silicon Secure Enclave P-256 SignerAdapter helper.
// Uses an ephemeral non-exportable SecureEnclave.P256.Signing.PrivateKey
// (keys never touch disk or host memory). Reports honest capability metadata:
// P-256 does not match Bitcoin L1 secp256k1 or Phase 5C PQ intent algorithms,
// and unsigned CLI binaries lack a remote manufacturer attestation chain.
import CryptoKit
import Foundation
import LocalAuthentication

func dataFromHex(_ hex: String) -> Data? {
    let clean = hex.trimmingCharacters(in: .whitespacesAndNewlines)
    guard clean.count % 2 == 0 else { return nil }
    var data = Data(capacity: clean.count / 2)
    var idx = clean.startIndex
    while idx < clean.endIndex {
        let next = clean.index(idx, offsetBy: 2)
        guard let byte = UInt8(clean[idx..<next], radix: 16) else { return nil }
        data.append(byte)
        idx = next
    }
    return data
}

func emitJson(_ obj: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
          let text = String(data: data, encoding: .utf8) else {
        return
    }
    print(text)
    fflush(stdout)
}

var keyId = "apple-secure-enclave-p256"
let args = CommandLine.arguments
var i = 1
while i < args.count {
    if args[i] == "--key-id", i + 1 < args.count {
        keyId = args[i + 1]
        i += 2
    } else {
        i += 1
    }
}

guard SecureEnclave.isAvailable else {
    emitJson([
        "ready": false,
        "error": "SECURE_ENCLAVE_UNAVAILABLE",
        "secure_enclave_api_available": false,
    ])
    exit(2)
}

let context = LAContext()
context.interactionNotAllowed = true
defer { context.invalidate() }

let enclaveKey: SecureEnclave.P256.Signing.PrivateKey
do {
    enclaveKey = try SecureEnclave.P256.Signing.PrivateKey(authenticationContext: context)
} catch {
    emitJson([
        "ready": false,
        "error": "SECURE_ENCLAVE_KEYGEN_FAILED:\(error)",
    ])
    exit(3)
}

let pubSpkiDer = enclaveKey.publicKey.derRepresentation
let pubSpkiHex = pubSpkiDer.map { String(format: "%02x", $0) }.joined()
let pubRawHex = enclaveKey.publicKey.x963Representation.map { String(format: "%02x", $0) }.joined()

emitJson([
    "ready": true,
    "key_id": keyId,
    "algorithm": "NIST-P256-ECDSA-SHA256",
    "hardware_rooted": true,
    "device_local_only": true,
    "pubkey_hex": pubRawHex,
    "pubkey_spki_der_hex": pubSpkiHex,
])

while let line = readLine() {
    let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty { continue }
    guard let rawData = trimmed.data(using: .utf8),
          let req = (try? JSONSerialization.jsonObject(with: rawData)) as? [String: Any],
          let op = req["op"] as? String else {
        emitJson(["ok": false, "error": "INVALID_JSON_REQUEST"])
        continue
    }
    if op == "shutdown" {
        emitJson(["ok": true])
        break
    } else if op == "attestation" {
        emitJson([
            "ok": true,
            "key_id": keyId,
            "algorithm": "NIST-P256-ECDSA-SHA256",
            "hardware_rooted": true,
            "device_local_only": true,
            "attestation_type": "apple_secure_enclave_p256_local_only",
            "remote_hardware_attestation_verified": false,
            "matches_bitcoin_l1_secp256k1": false,
            "matches_phase5c_pq_intent_algorithms": false,
            "pubkey_spki_der_hex": pubSpkiHex,
        ])
    } else if op == "sign" {
        guard let msgHex = req["message_hex"] as? String,
              let msgData = dataFromHex(msgHex) else {
            emitJson(["ok": false, "error": "INVALID_MESSAGE_HEX"])
            continue
        }
        do {
            let sig = try enclaveKey.signature(for: msgData)
            let sigHex = sig.derRepresentation.map { String(format: "%02x", $0) }.joined()
            emitJson(["ok": true, "signature_hex": sigHex])
        } catch {
            emitJson(["ok": false, "error": "SIGN_FAILED:\(error)"])
        }
    } else {
        emitJson(["ok": false, "error": "UNKNOWN_OP:\(op)"])
    }
}
