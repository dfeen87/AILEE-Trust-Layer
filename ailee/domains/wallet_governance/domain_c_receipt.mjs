// Public-data reference encoder. No signing or authorization interface.
import { pathToFileURL } from "node:url";
const DOMAIN = Buffer.from("ailee-btc-presign-reservation/v1\0", "ascii");
const GENESIS = "0f9188f13cb7b2c71f2a335e3a4fc328bf5beb436012afca590b1a11466e2206";
const HASHES = ["descriptor_sha256","operational_tapleaf_hash","domain_c_key_id","unsigned_txid","sha_prevouts","sha_amounts","sha_scriptpubkeys","sha_sequences","sha_outputs","intent_commitment_sha256","policy_commitment_sha256"];
const INTEGERS = ["policy_epoch","reservation_nonce","issued_at_ms","expires_at_ms"];
const FIELDS = ["schema_version", "network_genesis_hash", "wallet_id", ...HASHES,
  ...INTEGERS, "domain_c_challenge", "sighash_type"];
function hex32(value) {
  if (typeof value !== "string" || value.length !== 64 || !/^[0-9a-f]{64}$/.test(value)) {
    throw new Error("invalid hex field");
  }
  return Buffer.from(value, "hex");
}
function u64(value) {
  if (typeof value !== "string" || value.length > 20 || !/^[1-9][0-9]*$/.test(value)
      || /[^0-9]/.test(value)) throw new Error("invalid u64");
  const n = BigInt(value);
  if (n > 18446744073709551615n) throw new Error("u64 overflow");
  const result = Buffer.alloc(8);
  result.writeBigUInt64BE(n);
  return result;
}
export function encodePresignReceipt(payload) {
  if (!payload || Object.getPrototypeOf(payload) !== Object.prototype ||
      Reflect.ownKeys(payload).length !== FIELDS.length ||
      !FIELDS.every(k => Object.hasOwn(payload, k))) throw new Error("invalid receipt fields");
  if (payload.schema_version !== 1 || payload.sighash_type !== 0 ||
      payload.network_genesis_hash !== GENESIS) throw new Error("unsupported receipt profile");
  const wallet = payload.wallet_id;
  if (typeof wallet !== "string" || wallet.length < 1 || wallet.length > 64 ||
      /[^A-Za-z0-9._-]/.test(wallet)) throw new Error("invalid wallet identifier");
  const integers = INTEGERS.map(k => u64(payload[k]));
  if (BigInt(payload.expires_at_ms) <= BigInt(payload.issued_at_ms)) throw new Error("invalid receipt interval");
  const len = Buffer.alloc(2);
  len.writeUInt16BE(wallet.length);
  return Buffer.concat([DOMAIN, Buffer.from([1]), hex32(GENESIS), len, Buffer.from(wallet, "ascii"),
    ...HASHES.map(k => hex32(payload[k])), ...integers, hex32(payload.domain_c_challenge), Buffer.from([0])]);
}
// Strict one-shot test transport: compact JSON in schema field order.
// Round-trip equality rejects duplicate keys, escaped aliases and trailing data.
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    const chunks = [];
    let size = 0;
    for await (const chunk of process.stdin) {
      size += chunk.length;
      if (size > 4096) throw new Error("input too large");
      chunks.push(chunk);
    }
    const raw = Buffer.concat(chunks).toString("utf8");
    const payload = JSON.parse(raw);
    const encoded = encodePresignReceipt(payload);
    const ordered = Object.fromEntries(FIELDS.map(k => [k, payload[k]]));
    if (JSON.stringify(ordered) !== raw) throw new Error("noncanonical transport");
    process.stdout.write(encoded.toString("hex") + "\n");
  } catch {
    process.stderr.write("invalid pre-signing receipt\n");
    process.exitCode = 1;
  }
}
