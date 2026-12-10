#!/usr/bin/env node
// Copyright (c) Don Michael Feeney Jr.
// Licensed under the MIT License.
/**
 * Independent Domain B Approval & Raw-Tx/PSBT Verification Daemon (Node.js).
 *
 * Runs as an OS-isolated process (Unix domain socket IPC) using native node:crypto
 * and OpenSSL >= 3.5 CLI with an independent persisted ledger & policy state file.
 * Never imports Python code or accesses Domain A's primary state store.
 */

import crypto from "node:crypto";
import net from "node:net";
import tls from "node:tls";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";
import { execFileSync } from "node:child_process";

const ED25519_SPKI_PREFIX = Buffer.from("302a300506032b6570032100", "hex");
const SECP256K1_SPKI_PREFIX = Buffer.from(
  "3056301006072a8648ce3d020106052b8104000a034200",
  "hex"
);
const MLDSA_SPECS = {
  "ML-DSA-44": {
    rawLen: 1312,
    prefix: Buffer.from("30820532300b06096086480165030403110382052100", "hex"),
  },
  "ML-DSA-65": {
    rawLen: 1952,
    prefix: Buffer.from("308207b2300b0609608648016503040312038207a100", "hex"),
  },
  "ML-DSA-87": {
    rawLen: 2592,
    prefix: Buffer.from("30820a32300b060960864801650304031303820a2100", "hex"),
  },
};
const PQ_ALGS = new Set([
  "ML-DSA-44",
  "ML-DSA-65",
  "ML-DSA-87",
  "SLH-DSA-SHA2-128s",
  "SLH-DSA-SHA2-128f",
]);

function findPqcOpenssl() {
  const candidates = [
    process.env.OPENSSL_BIN && path.isAbsolute(process.env.OPENSSL_BIN)
      ? process.env.OPENSSL_BIN
      : null,
    "/usr/local/openssl-3.5/bin/openssl",
    "/usr/local/bin/openssl",
    "/opt/homebrew/opt/openssl@3/bin/openssl",
    "/usr/local/opt/openssl@3/bin/openssl",
    "/Users/donfeeney/miniforge3/bin/openssl",
    "/usr/bin/openssl",
  ].filter(Boolean);
  for (const p of candidates) {
    try {
      if (fs.existsSync(p) && fs.statSync(p).isFile()) {
        const out = execFileSync(p, ["list", "-signature-algorithms"], {
          encoding: "utf8",
          stdio: ["ignore", "pipe", "ignore"],
          timeout: 3000,
        });
        if (out.includes("SLH-DSA-SHA2-128s")) {
          return p;
        }
      }
    } catch {
      // try next candidate
    }
  }
  return null;
}

const OPENSSL_BIN = findPqcOpenssl();

// --- Canonical JSON matching Python json.dumps(..., sort_keys=True, separators=(",", ":"), ensure_ascii=True) ---

function escapePythonAsciiStr(s) {
  let out = '"';
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    const code = s.charCodeAt(i);
    if (ch === '"') out += '\\"';
    else if (ch === "\\") out += "\\\\";
    else if (code === 0x08) out += "\\b";
    else if (code === 0x0c) out += "\\f";
    else if (ch === "\n") out += "\\n";
    else if (ch === "\r") out += "\\r";
    else if (ch === "\t") out += "\\t";
    else if (code < 0x20 || code > 0x7f) {
      out += "\\u" + code.toString(16).padStart(4, "0");
    } else {
      out += ch;
    }
  }
  out += '"';
  return out;
}

function canonicalJsonBytes(val) {
  function ser(v) {
    if (v === null) return "null";
    if (typeof v === "boolean") return v ? "true" : "false";
    if (typeof v === "number") {
      if (!Number.isFinite(v)) {
        throw new Error("NaN/Infinity forbidden in canonical JSON");
      }
      return String(v);
    }
    if (typeof v === "string") return escapePythonAsciiStr(v);
    if (Array.isArray(v)) return "[" + v.map(ser).join(",") + "]";
    if (typeof v === "object") {
      const keys = Object.keys(v).sort();
      return (
        "{" +
        keys.map((k) => escapePythonAsciiStr(k) + ":" + ser(v[k])).join(",") +
        "}"
      );
    }
    throw new Error(`Unsupported canonical JSON type: ${typeof v}`);
  }
  return Buffer.from(ser(val), "ascii");
}

function sha256(buf) {
  return crypto.createHash("sha256").update(buf).digest();
}

function doubleSha256(buf) {
  return sha256(sha256(buf));
}

function lengthPrefixed(chunks) {
  const parts = [];
  for (const c of chunks) {
    const lenBuf = Buffer.allocUnsafe(4);
    lenBuf.writeUInt32BE(c.length, 0);
    parts.push(lenBuf, c);
  }
  return Buffer.concat(parts);
}

// --- Bech32 / Bech32m witness program encoder for raw-tx output scriptPubKey verification ---

const BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";
const BECH32_GEN = [0x3b6a57b2, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3];

function bech32Polymod(values) {
  let chk = 1;
  for (const v of values) {
    const top = chk >> 25;
    chk = ((chk & 0x1ffffff) << 5) ^ v;
    for (let i = 0; i < 5; i++) {
      if ((top >> i) & 1) chk ^= BECH32_GEN[i];
    }
  }
  return chk;
}

function bech32HrpExpand(hrp) {
  const ret = [];
  for (let i = 0; i < hrp.length; i++) ret.push(hrp.charCodeAt(i) >> 5);
  ret.push(0);
  for (let i = 0; i < hrp.length; i++) ret.push(hrp.charCodeAt(i) & 31);
  return ret;
}

function convertBits(data, fromBits, toBits, pad = true) {
  let acc = 0;
  let bits = 0;
  const ret = [];
  const maxv = (1 << toBits) - 1;
  for (const value of data) {
    acc = (acc << fromBits) | value;
    bits += fromBits;
    while (bits >= toBits) {
      bits -= toBits;
      ret.push((acc >> bits) & maxv);
    }
  }
  if (pad && bits > 0) ret.push((acc << (toBits - bits)) & maxv);
  else if (!pad && (bits >= fromBits || (acc << (toBits - bits)) & maxv)) {
    return null;
  }
  return ret;
}

function encodeSegwitAddress(hrp, version, program) {
  const words = [version, ...convertBits(program, 8, 5, true)];
  const specConst = version === 0 ? 1 : 0x2bc830a3;
  const values = [...bech32HrpExpand(hrp), ...words, 0, 0, 0, 0, 0, 0];
  const polymod = bech32Polymod(values) ^ specConst;
  const checksum = [];
  for (let i = 0; i < 6; i++) checksum.push((polymod >> (5 * (5 - i))) & 31);
  return hrp + "1" + [...words, ...checksum].map((d) => BECH32_CHARSET[d]).join("");
}

function scriptPubKeyToAddress(spkBuf, network) {
  const normNet = typeof network === "string" ? network.toUpperCase() : "";
  const hrp = normNet === "REGTEST" ? "bcrt" : normNet === "TESTNET" ? "tb" : null;
  if (!hrp || spkBuf.length < 4 || spkBuf.length > 42) return null;
  const op = spkBuf[0];
  let version = null;
  if (op === 0x00) version = 0;
  else if (op >= 0x51 && op <= 0x60) version = op - 0x50;
  else return null;
  const progLen = spkBuf[1];
  if (2 + progLen !== spkBuf.length || progLen < 2 || progLen > 40) return null;
  if (version === 0 && progLen !== 20 && progLen !== 32) return null;
  return encodeSegwitAddress(hrp, version, spkBuf.subarray(2));
}

// --- Pure JS Bitcoin Raw Transaction & BIP-174 PSBT Parser ---

class BufReader {
  constructor(buf) {
    this.buf = buf;
    this.pos = 0;
  }
  readBytes(n) {
    if (!Number.isSafeInteger(n) || n < 0 || n > this.buf.length - this.pos) {
      throw new Error("Unexpected EOF or invalid length");
    }
    const s = this.buf.subarray(this.pos, this.pos + n);
    this.pos += n;
    return s;
  }
  readU8() {
    return this.readBytes(1)[0];
  }
  readU32LE() {
    const v = this.buf.readUInt32LE(this.pos);
    this.pos += 4;
    return v;
  }
  readI32LE() {
    const v = this.buf.readInt32LE(this.pos);
    this.pos += 4;
    return v;
  }
  readU64LE() {
    const v = this.buf.readBigUInt64LE(this.pos);
    this.pos += 8;
    const n = Number(v);
    if (!Number.isSafeInteger(n)) throw new Error("Satoshi overflow");
    return n;
  }
  readVarInt() {
    const prefix = this.readU8();
    if (prefix < 0xfd) return prefix;
    let value;
    if (prefix === 0xfd) value = this.readBytes(2).readUInt16LE(0);
    else if (prefix === 0xfe) value = this.readU32LE();
    else value = this.readU64LE();
    const minimum = prefix === 0xfd ? 253 : prefix === 0xfe ? 65536 : 4294967296;
    if (value < minimum) throw new Error("Noncanonical CompactSize");
    return value;
  }
}

function parseRawBitcoinTx(hexStr, network) {
  if (typeof hexStr !== "string") {
    throw new Error("Raw transaction hex must be a string");
  }
  const cleanHex = hexStr;
  if (!cleanHex || cleanHex.length > 2000000 || cleanHex.length % 2 !== 0 || !/^[0-9a-fA-F]+$/.test(cleanHex)) {
    throw new Error("Invalid hex encoding in raw transaction");
  }
  const buf = Buffer.from(cleanHex, "hex");
  const r = new BufReader(buf);
  const version = r.readI32LE();
  let bodyStart = r.pos;
  let segwit = false;
  let vinCount = r.readVarInt();
  if (vinCount === 0 && r.pos < buf.length && buf[r.pos] === 0x01) {
    r.readU8(); // flag 0x01
    segwit = true;
    bodyStart = r.pos;
    vinCount = r.readVarInt();
  }
  if (vinCount <= 0 || vinCount > Math.floor(buf.length / 41)) {
    throw new Error("Raw transaction must have >= 1 input");
  }
  const inputs = [];
  for (let i = 0; i < vinCount; i++) {
    const txidLE = r.readBytes(32);
    const txid = Buffer.from(txidLE).reverse().toString("hex");
    const vout = r.readU32LE();
    const scriptLen = r.readVarInt();
    const scriptSig = r.readBytes(scriptLen);
    const sequence = r.readU32LE();
    inputs.push({ txid, vout, scriptSigHex: scriptSig.toString("hex"), sequence });
  }
  const voutCount = r.readVarInt();
  if (voutCount <= 0 || voutCount > Math.floor(buf.length / 9)) {
    throw new Error("Raw transaction must have >= 1 output");
  }
  const outputs = [];
  for (let i = 0; i < voutCount; i++) {
    const amount_sats = r.readU64LE();
    const spkLen = r.readVarInt();
    const spk = r.readBytes(spkLen);
    outputs.push({
      amount_sats,
      scriptPubKeyHex: spk.toString("hex"),
      address: scriptPubKeyToAddress(spk, network),
    });
  }
  const bodyEnd = r.pos;
  if (segwit) {
    let anyWitness = false;
    for (let i = 0; i < vinCount; i++) {
      const nItems = r.readVarInt();
      if (nItems > buf.length - r.pos) throw new Error("Invalid witness count");
      anyWitness ||= nItems > 0;
      for (let j = 0; j < nItems; j++) {
        r.readBytes(r.readVarInt());
      }
    }
    if (!anyWitness) throw new Error("Superfluous witness marker");
  }
  const locktime = r.readU32LE();
  if (r.pos !== buf.length) {
    throw new Error(`Trailing bytes in raw tx: ${buf.length - r.pos}`);
  }
  const stripped = Buffer.concat([
    buf.subarray(0, 4), buf.subarray(bodyStart, bodyEnd), buf.subarray(buf.length - 4)
  ]);
  return { version, segwit, inputs, outputs, locktime,
    bitcoinTxid: Buffer.from(doubleSha256(stripped)).reverse().toString("hex"),
    finalizedSha256: sha256(buf).toString("hex") };

}

function parsePsbtBase64(b64Str, network) {
  if (typeof b64Str !== "string" || !b64Str || b64Str.length > 100000 ||
      b64Str.length % 4 !== 0 || !/^[A-Za-z0-9+/=]+$/.test(b64Str)) {
    throw new Error("Invalid PSBT base64");
  }
  const buf = Buffer.from(b64Str, "base64");
  if (buf.toString("base64") !== b64Str) throw new Error("Noncanonical PSBT base64");
  const r = new BufReader(buf);
  if (!r.readBytes(5).equals(Buffer.from([0x70, 0x73, 0x62, 0x74, 0xff]))) {
    throw new Error("Invalid PSBT magic header");
  }
  function readMap(kind) {
    const entries = new Map();
    const prohibited = {global: [2,3,4,5,6], input: [14,15,16,17,18], output: [3,4]}[kind];
    const singletons = {global: [0,251], input: [0,1,3,4,5,7,8,9,19,23,24], output: [0,1,5,6]}[kind];
    while (true) {
      const size = r.readVarInt();
      if (size === 0) return entries;
      const key = r.readBytes(size);
      const keyHex = key.toString("hex");
      if (entries.has(keyHex)) throw new Error("Duplicate PSBT map key");
      const kr = new BufReader(key);
      const typ = kr.readVarInt();
      if (prohibited.includes(typ)) throw new Error("PSBT v2 field forbidden");
      if (singletons.includes(typ) && kr.pos !== key.length) throw new Error("Invalid singleton key");
      const val = r.readBytes(r.readVarInt());
      entries.set(keyHex, val);
      if (kind === "input" && typ === 1) {
        const ur = new BufReader(val);
        if (ur.readU64LE() > 2100000000000000) throw new Error("Invalid witness UTXO amount");
        ur.readBytes(ur.readVarInt());
        if (ur.pos !== val.length) throw new Error("Trailing witness UTXO bytes");
      }
      if (kind === "input" && typ === 3 && val.length !== 4) {
        throw new Error("Invalid sighash length");
      }
      if (kind === "input" && typ === 8) {
        const wr = new BufReader(val);
        const count = wr.readVarInt();
        if (count > val.length) throw new Error("Invalid final witness count");
        for (let i = 0; i < count; i++) wr.readBytes(wr.readVarInt());
        if (wr.pos !== val.length) throw new Error("Trailing final witness bytes");
      }
    }
  }
  const globals = readMap("global");
  const unsigned = globals.get("00");
  if (!unsigned) throw new Error("PSBT missing global unsigned tx");
  if (globals.has("fb") && !globals.get("fb").equals(Buffer.alloc(4))) {
    throw new Error("Unsupported PSBT version");
  }
  const parsedTx = parseRawBitcoinTx(unsigned.toString("hex"), network);
  if (parsedTx.segwit || parsedTx.inputs.some(i => i.scriptSigHex !== "")) {
    throw new Error("Invalid PSBT unsigned serialization");
  }
  const inputUtxoAmounts = parsedTx.inputs.map(() => {
    const val = readMap("input").get("01");
    return val ? Number(val.readBigUInt64LE(0)) : null;
  });
  for (const _ of parsedTx.outputs) readMap("output");
  if (r.pos !== buf.length) throw new Error("Trailing PSBT bytes");
  return { ...parsedTx, inputUtxoAmounts };
}

// --- Cryptographic signing & cross-runtime signature verification ---

function verifySignature({ algorithm, pubkeyHex, message, signatureHex }) {
  try {
    const pubBytes = Buffer.from(pubkeyHex.trim(), "hex");
    const sigBytes = Buffer.from(signatureHex.trim(), "hex");
    if (algorithm === "Ed25519") {
      if (pubBytes.length !== 32) return false;
      const key = crypto.createPublicKey({
        key: Buffer.concat([ED25519_SPKI_PREFIX, pubBytes]),
        format: "der",
        type: "spki",
      });
      return crypto.verify(null, message, key, sigBytes);
    }
    if (algorithm === "secp256k1-ECDSA-SHA256") {
      if (pubBytes.length !== 33 || (pubBytes[0] !== 0x02 && pubBytes[0] !== 0x03)) {
        return false;
      }
      const uncomp = crypto.ECDH.convertKey(
        pubBytes,
        "secp256k1",
        undefined,
        undefined,
        "uncompressed"
      );
      const key = crypto.createPublicKey({
        key: Buffer.concat([SECP256K1_SPKI_PREFIX, uncomp]),
        format: "der",
        type: "spki",
      });
      return crypto.verify("sha256", message, key, sigBytes);
    }
    if (PQ_ALGS.has(algorithm)) {
      if (!OPENSSL_BIN) return false;
      const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "ailee-node-pq-"));
      try {
        const msgP = path.join(tmp, "msg.bin");
        const sigP = path.join(tmp, "sig.bin");
        fs.writeFileSync(msgP, message);
        fs.writeFileSync(sigP, sigBytes);
        if (MLDSA_SPECS[algorithm]) {
          const spec = MLDSA_SPECS[algorithm];
          if (pubBytes.length !== spec.rawLen) return false;
          const pubP = path.join(tmp, "pub.der");
          fs.writeFileSync(pubP, Buffer.concat([spec.prefix, pubBytes]));
          execFileSync(
            OPENSSL_BIN,
            [
              "pkeyutl",
              "-verify",
              "-pubin",
              "-keyform",
              "DER",
              "-inkey",
              pubP,
              "-in",
              msgP,
              "-sigfile",
              sigP,
            ],
            { stdio: "ignore", timeout: 5000 }
          );
          return true;
        } else {
          const pubP = path.join(tmp, "pub.pem");
          fs.writeFileSync(pubP, pubBytes);
          execFileSync(
            OPENSSL_BIN,
            ["pkeyutl", "-verify", "-pubin", "-inkey", pubP, "-in", msgP, "-sigfile", sigP],
            { stdio: "ignore", timeout: 5000 }
          );
          return true;
        }
      } catch {
        return false;
      } finally {
        fs.rmSync(tmp, { recursive: true, force: true });
      }
    }
    return false;
  } catch {
    return false;
  }
}

function generateApproverKeypair(keyDir, approverId, algorithm) {
  fs.mkdirSync(keyDir, { recursive: true });
  const keyFile = path.join(keyDir, `${approverId}.key`);
  if (algorithm === "Ed25519") {
    const { privateKey, publicKey } = crypto.generateKeyPairSync("ed25519");
    const privPem = privateKey.export({ format: "pem", type: "pkcs8" });
    const spki = publicKey.export({ format: "der", type: "spki" });
    const rawPubHex = spki.subarray(ED25519_SPKI_PREFIX.length).toString("hex");
    fs.writeFileSync(keyFile, privPem, { mode: 0o600 });
    return { approver_id: approverId, algorithm, pubkey_hex: rawPubHex, key_file: keyFile };
  }
  if (algorithm === "secp256k1-ECDSA-SHA256") {
    const { privateKey, publicKey } = crypto.generateKeyPairSync("ec", {
      namedCurve: "secp256k1",
    });
    const privPem = privateKey.export({ format: "pem", type: "pkcs8" });
    const spki = publicKey.export({ format: "der", type: "spki" });
    const uncomp = spki.subarray(SECP256K1_SPKI_PREFIX.length);
    const compHex = crypto.ECDH.convertKey(
      uncomp,
      "secp256k1",
      undefined,
      undefined,
      "compressed"
    ).toString("hex");
    fs.writeFileSync(keyFile, privPem, { mode: 0o600 });
    return { approver_id: approverId, algorithm, pubkey_hex: compHex, key_file: keyFile };
  }
  if (PQ_ALGS.has(algorithm)) {
    if (!OPENSSL_BIN) {
      throw new Error(`OpenSSL >= 3.5 required for ${algorithm}`);
    }
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "ailee-node-gen-"));
    try {
      const privP = path.join(tmp, "priv.pem");
      execFileSync(OPENSSL_BIN, ["genpkey", "-algorithm", algorithm, "-out", privP], {
        stdio: "ignore",
      });
      const privPem = fs.readFileSync(privP);
      fs.writeFileSync(keyFile, privPem, { mode: 0o600 });
      if (MLDSA_SPECS[algorithm]) {
        const pubDerP = path.join(tmp, "pub.der");
        execFileSync(
          OPENSSL_BIN,
          ["pkey", "-in", privP, "-pubout", "-outform", "DER", "-out", pubDerP],
          { stdio: "ignore" }
        );
        const der = fs.readFileSync(pubDerP);
        const spec = MLDSA_SPECS[algorithm];
        if (!der.subarray(0, spec.prefix.length).equals(spec.prefix)) {
          throw new Error(`Unexpected DER prefix for ${algorithm}`);
        }
        return {
          approver_id: approverId,
          algorithm,
          pubkey_hex: der.subarray(spec.prefix.length).toString("hex"),
          key_file: keyFile,
        };
      }
      const pubPemP = path.join(tmp, "pub.pem");
      execFileSync(OPENSSL_BIN, ["pkey", "-in", privP, "-pubout", "-out", pubPemP], {
        stdio: "ignore",
      });
      return {
        approver_id: approverId,
        algorithm,
        pubkey_hex: fs.readFileSync(pubPemP).toString("hex"),
        key_file: keyFile,
      };
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  }
  throw new Error(`Unsupported Domain B algorithm: ${algorithm}`);
}

function signWithApprover(approver, commitmentBuf) {
  const privData = fs.readFileSync(approver.key_file);
  let sigBuf;
  if (approver.algorithm === "Ed25519") {
    sigBuf = crypto.sign(null, commitmentBuf, privData);
  } else if (approver.algorithm === "secp256k1-ECDSA-SHA256") {
    sigBuf = crypto.sign("sha256", commitmentBuf, privData);
  } else if (PQ_ALGS.has(approver.algorithm)) {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "ailee-node-sign-"));
    try {
      const msgP = path.join(tmp, "msg.bin");
      const sigP = path.join(tmp, "sig.bin");
      fs.writeFileSync(msgP, commitmentBuf);
      execFileSync(
        OPENSSL_BIN,
        ["pkeyutl", "-sign", "-inkey", approver.key_file, "-in", msgP, "-out", sigP],
        { stdio: "ignore", timeout: 5000 }
      );
      sigBuf = fs.readFileSync(sigP);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  } else {
    throw new Error(`Unsupported signing alg: ${approver.algorithm}`);
  }
  return {
    approver_id: approver.approver_id,
    algorithm: approver.algorithm,
    pubkey_hex: approver.pubkey_hex,
    signature_hex: sigBuf.toString("hex"),
  };
}

// --- Commitment helpers matching AILEE Python definitions byte-for-byte ---

function computeTxCommitmentHex(tx) {
  const payload = {
    network: tx.network,
    action_kind: tx.action_kind,
    request_id: tx.request_id,
    nonce: tx.nonce,
    created_at_ms: tx.created_at_ms,
    policy_version_claimed: tx.policy_version_claimed,
    fee_sats: tx.fee_sats,
    tx_vbytes: tx.tx_vbytes,
    inputs: tx.inputs.map((i) => ({
      txid: i.txid,
      vout: i.vout,
      amount_sats: i.amount_sats,
      script_type: i.script_type,
      address: i.address,
    })),
    outputs: tx.outputs.map((o) => ({
      address: o.address,
      amount_sats: o.amount_sats,
      is_change: o.is_change,
      script_type: o.script_type,
    })),
  };
  return doubleSha256(
    canonicalJsonBytes(["ailee-btc-tx-commitment/v1", payload])
  ).toString("hex");
}

function computeInputsDigestHex(inputs) {
  const payload = inputs.map((i) => ({
    txid: i.txid.trim().toLowerCase(),
    vout: i.vout,
    amount_sats: i.amount_sats,
    script_type: i.script_type,
    pubkey_hex: (i.pubkey_hex || "").trim().toLowerCase(),
    address: i.address,
    already_exposed_on_chain: Boolean(i.already_exposed_on_chain),
  }));
  return sha256(canonicalJsonBytes(["ailee-btc-tx-inputs/v1", payload])).toString("hex");
}

function computeOutputsDigestHex(outputs) {
  const payload = outputs.map((o) => ({
    address: o.address,
    amount_sats: o.amount_sats,
    is_change: o.is_change,
    script_type: o.script_type,
  }));
  return sha256(canonicalJsonBytes(["ailee-btc-tx-outputs/v1", payload])).toString("hex");
}

function computeQuorumIntentCommitment({
  intent_id,
  wallet_id,
  network,
  action_kind,
  issued_at_ms,
  expires_at_ms,
  intent,
  policy_epoch,
}) {
  const payload = {
    intent_id,
    wallet_id,
    network,
    action_kind,
    issued_at_ms,
    expires_at_ms,
    request_id: intent.request_id,
    expected_recipient_address: intent.expected_recipient_address,
    expected_spend_sats: intent.expected_spend_sats,
    max_fee_sats: intent.max_fee_sats,
    owned_change_addresses: [...intent.owned_change_addresses],
    required_quorum_approvals: intent.required_quorum_approvals,
    environment_attested_clean: intent.environment_attested_clean,
    current_time_ms: intent.current_time_ms,
  };
  if (intent.expected_inputs_digest != null) {
    payload.expected_inputs_digest = intent.expected_inputs_digest.trim().toLowerCase();
  }
  if (intent.expected_outputs_digest != null) {
    payload.expected_outputs_digest = intent.expected_outputs_digest.trim().toLowerCase();
  }
  if (policy_epoch != null) {
    payload.policy_epoch = policy_epoch;
  }
  return canonicalJsonBytes(["ailee-phase5b-quorum-intent/v1", payload]);
}

function computePolicyCoauthCommitment(req) {
  const payload = {
    transition_id: req.transition_id,
    wallet_id: req.wallet_id,
    expected_state_seq: req.expected_state_seq,
    expected_policy_epoch: req.expected_policy_epoch,
    target_policy_epoch: req.target_policy_epoch,
    new_policy: req.new_policy ?? null,
    add_intent_approvers: req.add_intent_approvers ?? [],
    revoke_intent_approver_ids: req.revoke_intent_approver_ids ?? [],
    add_recovery_approvers: req.add_recovery_approvers ?? [],
    revoke_recovery_approver_ids: req.revoke_recovery_approver_ids ?? [],
    revoke_pubkeys_hex: (req.revoke_pubkeys_hex ?? []).map((k) => k.trim().toLowerCase()),
    new_intent_min_quorum: req.new_intent_min_quorum ?? null,
    new_recovery_min_quorum: req.new_recovery_min_quorum ?? null,
    allow_threshold_reduction: Boolean(req.allow_threshold_reduction),
    reason: req.reason ?? "governed_policy_transition",
    issued_at_ms: req.issued_at_ms ?? 0,
    expires_at_ms: req.expires_at_ms ?? 0,
  };
  return canonicalJsonBytes(["ailee-phase6-policy-coauth/v1", payload]);
}

function computeRemediationCoauthCommitment(req) {
  const payload = {
    recovery_id: req.recovery_id,
    wallet_id: req.wallet_id,
    recovery_nonce: req.recovery_nonce,
    containment_reason: req.containment_reason,
    expected_state_seq: req.expected_state_seq,
    expected_containment_epoch: req.expected_containment_epoch,
    expected_policy_epoch: req.expected_policy_epoch,
    acknowledge_integrity_fault: Boolean(req.acknowledge_integrity_fault),
    explicit_authorization: Boolean(req.explicit_authorization),
    environment_attested_clean: Boolean(req.environment_attested_clean),
    issued_at_ms: req.issued_at_ms,
    expires_at_ms: req.expires_at_ms,
    min_last_tx_nonce_floor: req.min_last_tx_nonce_floor ?? 0,
    min_rolling_spent_sats_floor: req.min_rolling_spent_sats_floor ?? 0,
  };
  return canonicalJsonBytes(["ailee-phase6-remediation-coauth/v1", payload]);
}

// --- Verify-only CLI mode ---

function evaluateVerifyOnlyRequest(req) {
  const violations = [];
  if (!req || !req.tx || !Array.isArray(req.tx.inputs) || !Array.isArray(req.tx.outputs)) {
    return {
      ok: false,
      runtime: `node-${process.version}`,
      violations: ["invalid_tx_structure"],
    };
  }
  const safeSats = (v) => typeof v === "number" && Number.isSafeInteger(v) && v >= 0;
  let totalIn = 0;
  for (const inp of req.tx.inputs) {
    if (!safeSats(inp?.amount_sats)) {
      violations.push("invalid_input_amount_sats");
    } else {
      totalIn += inp.amount_sats;
      if (!safeSats(totalIn)) violations.push("input_sum_overflow");
    }
  }
  let totalOut = 0;
  for (const outp of req.tx.outputs) {
    if (!safeSats(outp?.amount_sats)) {
      violations.push("invalid_output_amount_sats");
    } else {
      totalOut += outp.amount_sats;
      if (!safeSats(totalOut)) violations.push("output_sum_overflow");
    }
  }
  if (!safeSats(req.tx.fee_sats) || totalIn - totalOut !== req.tx.fee_sats) {
    violations.push("satoshi_conservation_mismatch");
  }
  let txCommitHex = null;
  let inDigestHex = null;
  let outDigestHex = null;
  try {
    txCommitHex = computeTxCommitmentHex(req.tx);
    inDigestHex = computeInputsDigestHex(req.tx.inputs);
    outDigestHex = computeOutputsDigestHex(req.tx.outputs);
  } catch (e) {
    violations.push(`commitment_compute_error:${e.message}`);
  }

  if (
    req.expected?.tx_commitment_hex &&
    req.expected.tx_commitment_hex.trim().toLowerCase() !== txCommitHex
  ) {
    violations.push("tx_commitment_mismatch");
  }
  if (
    req.expected?.inputs_digest_hex &&
    req.expected.inputs_digest_hex.trim().toLowerCase() !== inDigestHex
  ) {
    violations.push("inputs_digest_mismatch");
  }
  if (
    req.expected?.outputs_digest_hex &&
    req.expected.outputs_digest_hex.trim().toLowerCase() !== outDigestHex
  ) {
    violations.push("outputs_digest_mismatch");
  }

  let intentCommitHex = null;
  if (req.intent_envelope) {
    try {
      if (
        !safeSats(req.intent_envelope.intent?.expected_spend_sats) ||
        !safeSats(req.intent_envelope.intent?.max_fee_sats)
      ) {
        violations.push("invalid_intent_satoshi_field");
      }
      if (req.tx.fee_sats > req.intent_envelope.intent.max_fee_sats) {
        violations.push("intent_max_fee_exceeded");
      }
      const commitBuf = computeQuorumIntentCommitment({
        ...req.intent_envelope,
        network: req.tx.network,
        action_kind: req.tx.action_kind,
      });
      const intentDigHex = sha256(commitBuf).toString("hex");
      intentCommitHex = commitBuf.toString("hex");
      if (
        req.expected?.intent_digest_hex &&
        req.expected.intent_digest_hex.trim().toLowerCase() !== intentDigHex
      ) {
        violations.push("intent_digest_mismatch");
      }
      if (req.require_hybrid_binding) {
        if (req.tx.classical_pubkey_hex && req.tx.pq_algorithm && req.tx.pq_pubkey_hex) {
          const epochBuf = Buffer.allocUnsafe(8);
          epochBuf.writeBigUInt64BE(BigInt(req.intent_envelope.policy_epoch ?? 1), 0);
          const framed = lengthPrefixed([
            Buffer.from("ailee-btc-hybrid-auth/v1", "ascii"),
            Buffer.from(req.tx.network, "ascii"),
            Buffer.from(txCommitHex, "hex"),
            Buffer.from("secp256k1-ECDSA-SHA256", "ascii"),
            Buffer.from(req.tx.pq_algorithm, "ascii"),
            sha256(Buffer.from(req.tx.classical_pubkey_hex, "hex")),
            sha256(Buffer.from(req.tx.pq_pubkey_hex, "hex")),
            epochBuf,
            Buffer.from(intentDigHex, "ascii"),
          ]);
          const expectedHybridHex = sha256(framed).toString("hex");
          if (
            req.signing_message_hex &&
            req.signing_message_hex.trim().toLowerCase() !== expectedHybridHex
          ) {
            violations.push("hybrid_signing_message_mismatch");
          }
          if (
            req.expected?.hybrid_signing_message_hex &&
            req.expected.hybrid_signing_message_hex.trim().toLowerCase() !== expectedHybridHex
          ) {
            violations.push("expected_hybrid_signing_message_mismatch");
          }
        } else {
          violations.push("missing_hybrid_binding_fields");
        }
      }
      if (Array.isArray(req.intent_signatures)) {
        for (const s of req.intent_signatures) {
          if (
            !verifySignature({
              algorithm: s.algorithm,
              pubkeyHex: s.pubkey_hex,
              message: commitBuf,
              signatureHex: s.signature_hex,
            })
          ) {
            violations.push(`invalid_intent_sig:${s.approver_id}`);
          }
        }
      }
    } catch (e) {
      violations.push(`intent_verify_error:${e.message}`);
    }
  }

  if (Array.isArray(req.tx_signatures) && req.signing_message_hex) {
    const msgBuf = Buffer.from(req.signing_message_hex, "hex");
    for (const s of req.tx_signatures) {
      if (
        !verifySignature({
          algorithm: s.algorithm,
          pubkeyHex: s.pubkey_hex,
          message: msgBuf,
          signatureHex: s.signature_hex,
        })
      ) {
        violations.push(`invalid_tx_sig:${s.label || s.algorithm}`);
      }
    }
  }

  if (req.raw_tx_hex || req.psbt_base64) {
    try {
      const parsed = req.psbt_base64
        ? parsePsbtBase64(req.psbt_base64, req.tx.network)
        : parseRawBitcoinTx(req.raw_tx_hex, req.tx.network);
      if (parsed.inputs.length !== req.tx.inputs.length) {
        violations.push("raw_tx_input_count_mismatch");
      } else {
        for (let i = 0; i < parsed.inputs.length; i++) {
          if (
            parsed.inputs[i].txid !== req.tx.inputs[i].txid.toLowerCase() ||
            parsed.inputs[i].vout !== req.tx.inputs[i].vout
          ) {
            violations.push(`raw_tx_input_${i}_mismatch`);
          }
          if (
            parsed.inputUtxoAmounts &&
            parsed.inputUtxoAmounts[i] != null &&
            parsed.inputUtxoAmounts[i] !== req.tx.inputs[i].amount_sats
          ) {
            violations.push(`psbt_input_${i}_amount_mismatch`);
          }
        }
      }
      if (parsed.outputs.length !== req.tx.outputs.length) {
        violations.push("raw_tx_output_count_mismatch");
      } else {
        for (let i = 0; i < parsed.outputs.length; i++) {
          if (
            parsed.outputs[i].amount_sats !== req.tx.outputs[i].amount_sats ||
            parsed.outputs[i].address !== req.tx.outputs[i].address
          ) {
            violations.push(`raw_tx_output_${i}_mismatch`);
          }
        }
      }
    } catch (e) {
      violations.push(`raw_tx_parse_error:${e.message}`);
    }
  }

  let bitcoinTxid = null;
  let finalizedSha256 = null;
  if (req.require_psbt_evidence === true) {
    try {
      const unsigned = parsePsbtBase64(req.psbt_base64, req.tx.network);
      const signed = parsePsbtBase64(req.signed_psbt_base64, req.tx.network);
      const final = parseRawBitcoinTx(req.raw_tx_hex, req.tx.network);
      const bound = "ailee-psbt/v1:" + final.bitcoinTxid;
      if (unsigned.bitcoinTxid !== final.bitcoinTxid ||
          signed.bitcoinTxid !== final.bitcoinTxid ||
          req.tx.request_id !== bound || req.intent_envelope?.intent?.request_id !== bound ||
          final.inputs.some(i => i.scriptSigHex !== "")) {
        throw new Error("PSBT artifact binding mismatch");
      }
      bitcoinTxid = final.bitcoinTxid;
      finalizedSha256 = final.finalizedSha256;
    } catch (e) {
      violations.push("psbt_artifact_binding_failed:" + e.message);
    }
  }

  return {
    ok: violations.length === 0,
    runtime: `node-${process.version}`,
    bitcoin_txid: bitcoinTxid,
    finalized_sha256: finalizedSha256,
    tx_commitment_hex: txCommitHex,
    inputs_digest_hex: inDigestHex,
    outputs_digest_hex: outDigestHex,
    intent_commitment_hex: intentCommitHex,
    violations,
  };
}

function runVerifyOnly() {
  const raw = fs.readFileSync(0, "utf8");
  const req = JSON.parse(raw);
  const out = evaluateVerifyOnlyRequest(req);
  process.stdout.write(JSON.stringify(out) + "\n");
  process.exit(out.ok ? 0 : 2);
}

async function runVerifyBatch() {
  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line.trim()) continue;
    let out;
    try {
      const req = JSON.parse(line);
      out = evaluateVerifyOnlyRequest(req);
    } catch (e) {
      out = {
        ok: false,
        runtime: `node-${process.version}`,
        violations: [`json_parse_error:${e.message}`],
      };
    }
    process.stdout.write(JSON.stringify(out) + "\n");
  }
  process.exit(0);
}

// --- Persistent isolated Domain B daemon mode ---

function parseArgs(argv) {
  const args = {};
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === "--verify-only") args.verifyOnly = true;
    else if (argv[i] === "--batch") args.batch = true;
    else if (argv[i] === "--daemon") args.daemon = true;
    else if (argv[i] === "--socket") args.socket = argv[++i];
    else if (argv[i] === "--tcp-host") args.tcpHost = argv[++i];
    else if (argv[i] === "--tcp-port") args.tcpPort = Number(argv[++i]);
    else if (argv[i] === "--tls-cert") args.tlsCert = argv[++i];
    else if (argv[i] === "--tls-key") args.tlsKey = argv[++i];
    else if (argv[i] === "--tls-ca") args.tlsCa = argv[++i];
    else if (argv[i] === "--state-dir") args.stateDir = argv[++i];
    else if (argv[i] === "--config") args.configPath = argv[++i];
  }
  return args;
}

function saveStateAtomic(stateFile, stateObj) {
  const dir = path.dirname(stateFile);
  fs.mkdirSync(dir, { recursive: true });
  const tmp = path.join(dir, `.state.tmp.${process.pid}.${Date.now()}`);
  const fd = fs.openSync(tmp, "wx", 0o600);
  try {
    fs.writeFileSync(fd, JSON.stringify(stateObj, null, 2) + "\n");
    fs.fsyncSync(fd);
  } finally {
    fs.closeSync(fd);
  }
  fs.renameSync(tmp, stateFile);
  const dirFd = fs.openSync(dir, "r");
  try {
    fs.fsyncSync(dirFd);
  } finally {
    fs.closeSync(dirFd);
  }
}

function runDaemon(args) {
  const stateDir = path.resolve(args.stateDir);
  const stateFile = path.join(stateDir, "domain_b_state.json");
  const keyDir = path.join(stateDir, "keys");
  fs.mkdirSync(stateDir, { recursive: true });

  let state;
  if (fs.existsSync(stateFile)) {
    state = JSON.parse(fs.readFileSync(stateFile, "utf8"));
  } else {
    const cfg = args.configPath ? JSON.parse(fs.readFileSync(args.configPath, "utf8")) : {};
    const specs = cfg.approvers || [
      { approver_id: "node-b-1", algorithm: "ML-DSA-65" },
      { approver_id: "node-b-2", algorithm: "ML-DSA-65" },
    ];
    const approvers = specs.map((s) =>
      generateApproverKeypair(keyDir, s.approver_id, s.algorithm)
    );
    state = {
      wallet_id: cfg.wallet_id || "kappa2-wallet",
      allowed_networks: (cfg.allowed_networks || ["REGTEST"]).filter(
        (n) => n === "REGTEST" || n === "TESTNET"
      ),
      policy_epoch: cfg.policy_epoch ?? 1,
      psbt_execution_only: cfg.psbt_execution_only === true,
      max_age_ms: cfg.max_age_ms ?? 60000,
      psbt_last_eval_ms: 0,
      min_quorum: cfg.min_quorum ?? approvers.length,
      max_spend_sats: cfg.max_spend_sats ?? 50_000_000,
      daily_velocity_limit_sats: cfg.daily_velocity_limit_sats ?? 100_000_000,
      max_fee_sats: cfg.max_fee_sats ?? 200_000,
      max_fee_rate_sat_vb: cfg.max_fee_rate_sat_vb ?? 150.0,
      forbid_address_reuse: cfg.forbid_address_reuse ?? true,
      last_nonce: 0,
      rolling_spent_sats: 0,
      used_addresses: [],
      seen_request_ids: [],
      consumed_intent_ids: [],
      consumed_transition_ids: [],
      signed_policy_epochs: [],
      consumed_recovery_ids: [],
      containment_active: false,
      approvers,
    };
    saveStateAtomic(stateFile, state);
  }

  function publicStatus() {
    return {
      ok: true,
      runtime: `node-${process.version}`,
      pid: process.pid,
      wallet_id: state.wallet_id,
      policy_epoch: state.policy_epoch,
      psbt_execution_only: state.psbt_execution_only === true,
      min_quorum: state.min_quorum,
      last_nonce: state.last_nonce,
      rolling_spent_sats: state.rolling_spent_sats,
      daily_velocity_limit_sats: state.daily_velocity_limit_sats,
      containment_active: state.containment_active,
      approvers: state.approvers.map((a) => ({
        approver_id: a.approver_id,
        algorithm: a.algorithm,
        pubkey_hex: a.pubkey_hex,
      })),
    };
  }

  function handleRpc(msg, psbtEvalTime = null) {
    // A dedicated reservation daemon cannot be used as a legacy signing oracle
    // or remotely cleared by its transaction submission client.
    if (state.psbt_execution_only === true && psbtEvalTime === null &&
        !["ping", "status", "reserve_psbt_execution", "set_containment", "shutdown"].includes(msg.op)) {
      return { ok: false, reason: "PSBT_EXECUTION_ONLY" };
    }
    if (msg.op === "ping") {
      return { ok: true, runtime: `node-${process.version}`, pid: process.pid };
    }
    if (msg.op === "status") {
      return publicStatus();
    }
    if (msg.op === "set_containment") {
      if (state.psbt_execution_only === true && msg.active !== true) {
        return { ok: false, reason: "PSBT_CONTAINMENT_CLEAR_FORBIDDEN" };
      }
      state.containment_active = Boolean(msg.active);
      saveStateAtomic(stateFile, state);
      return { ok: true, containment_active: state.containment_active };
    }
    if (msg.op === "reserve_psbt_execution") {
      if (state.psbt_execution_only !== true) {
        return { ok: false, reason: "PSBT_EXECUTION_MODE_REQUIRED" };
      }
      if (state.containment_active) return { ok: false, reason: "DOMAIN_B_CONTAINED" };
      const tx = msg.tx;
      const intent = msg.intent;
      const approvers = state.approvers.slice(0, state.min_quorum);
      if (!Number.isSafeInteger(state.min_quorum) || state.min_quorum < 2 ||
          approvers.length !== state.min_quorum ||
          new Set(approvers.map(a => a.approver_id)).size !== approvers.length ||
          new Set(approvers.map(a => a.pubkey_hex)).size !== approvers.length ||
          approvers.some(a => !PQ_ALGS.has(a.algorithm))) {
        return { ok: false, reason: "DOMAIN_B_PQ_QUORUM_REQUIRED" };
      }
      if (!tx || !intent || tx.network !== "REGTEST" ||
          !Number.isSafeInteger(tx.nonce) || tx.nonce < 1 ||
          !Number.isSafeInteger(tx.policy_version_claimed) ||
          tx.policy_version_claimed !== state.policy_epoch ||
          !Number.isSafeInteger(msg.policy_epoch) || msg.policy_epoch !== state.policy_epoch ||
          typeof msg.intent_id !== "string" || !msg.intent_id ||
          typeof msg.challenge !== "string" || !/^[0-9a-f]{64}$/.test(msg.challenge) ||
          !Array.isArray(tx.inputs) || !Array.isArray(tx.outputs) ||
          tx.outputs.filter(o => !o.is_change).length !== 1 ||
          typeof intent.expected_inputs_digest !== "string" ||
          typeof intent.expected_outputs_digest !== "string") {
        return { ok: false, reason: "INVALID_PSBT_RESERVATION_CONTEXT" };
      }
      const evidence = evaluateVerifyOnlyRequest({
        tx, intent_envelope: {
          intent_id: msg.intent_id, wallet_id: msg.wallet_id,
          issued_at_ms: msg.issued_at_ms, expires_at_ms: msg.expires_at_ms,
          policy_epoch: msg.policy_epoch, intent,
        },
        require_psbt_evidence: true,
        psbt_base64: msg.psbt_base64,
        signed_psbt_base64: msg.signed_psbt_base64,
        raw_tx_hex: msg.raw_tx_hex,
      });
      if (evidence.ok !== true) return { ok: false, reason: "PSBT_ARTIFACT_REJECTED" };
      const now = Date.now();
      if (![now, msg.issued_at_ms, msg.expires_at_ms, tx.created_at_ms,
            state.max_age_ms, state.psbt_last_eval_ms].every(Number.isSafeInteger) ||
          now < state.psbt_last_eval_ms || now < msg.issued_at_ms ||
          now > msg.expires_at_ms || now < tx.created_at_ms ||
          state.max_age_ms <= 0 || now - tx.created_at_ms > state.max_age_ms) {
        return { ok: false, reason: "DOMAIN_B_FRESHNESS_REJECTED" };
      }
      // Consume the independent reservation before issuing a receipt. A lost
      // response or subsequent Domain A failure must not permit blind retry.
      const reserved = handleRpc({ ...msg, op: "authorize_intent", dry_run: false }, now);
      if (reserved.ok !== true) return reserved;
      const receipt = {
        wallet_id: msg.wallet_id,
        intent_id: msg.intent_id,
        request_id: tx.request_id,
        policy_epoch: msg.policy_epoch,
        nonce: tx.nonce,
        challenge: msg.challenge,
        expires_at_ms: msg.expires_at_ms,
        bitcoin_txid: evidence.bitcoin_txid,
        finalized_sha256: evidence.finalized_sha256,
        tx_commitment_hex: evidence.tx_commitment_hex,
        intent_commitment_sha256: sha256(Buffer.from(evidence.intent_commitment_hex, "hex")).toString("hex"),
      };
      const receiptBytes = canonicalJsonBytes(["ailee-psbt-domain-b-reservation/v1", receipt]);
      return { ok: true, receipt, signatures: approvers.map(a => signWithApprover(a, receiptBytes)) };
    }
    if (msg.op === "authorize_intent") {
      const tx = msg.tx;
      const intent = msg.intent;
      if (state.containment_active) return { ok: false, reason: "DOMAIN_B_CONTAINED" };
      if (msg.wallet_id !== state.wallet_id) return { ok: false, reason: "WALLET_ID_MISMATCH" };
      if (!state.allowed_networks.includes(tx.network)) {
        return { ok: false, reason: "NETWORK_FORBIDDEN" };
      }
      if ((msg.policy_epoch ?? state.policy_epoch) !== state.policy_epoch) {
        return { ok: false, reason: "POLICY_EPOCH_MISMATCH" };
      }
      if (!intent.environment_attested_clean) {
        return { ok: false, reason: "ENV_NOT_CLEAN" };
      }
      if (tx.nonce <= state.last_nonce) {
        return { ok: false, reason: "NON_MONOTONIC_NONCE" };
      }
      if (
        state.seen_request_ids.includes(tx.request_id) ||
        state.consumed_intent_ids.includes(msg.intent_id)
      ) {
        return { ok: false, reason: "REPLAYED_INTENT_OR_REQUEST" };
      }
      const totalIn = tx.inputs.reduce((a, b) => a + b.amount_sats, 0);
      const totalOut = tx.outputs.reduce((a, b) => a + b.amount_sats, 0);
      const spendSats = tx.outputs
        .filter((o) => !o.is_change)
        .reduce((a, b) => a + b.amount_sats, 0);
      if (totalIn - totalOut !== tx.fee_sats) {
        return { ok: false, reason: "SATOSHI_CONSERVATION_MISMATCH" };
      }
      if (spendSats !== intent.expected_spend_sats) {
        return { ok: false, reason: "SPEND_AMOUNT_MISMATCH" };
      }
      if (spendSats > state.max_spend_sats) {
        return { ok: false, reason: "MAX_SPEND_EXCEEDED" };
      }
      if (state.rolling_spent_sats + spendSats > state.daily_velocity_limit_sats) {
        return { ok: false, reason: "DAILY_VELOCITY_LIMIT_EXCEEDED" };
      }
      if (tx.fee_sats > state.max_fee_sats || tx.fee_sats > intent.max_fee_sats) {
        return { ok: false, reason: "FEE_EXCEEDED" };
      }
      if (tx.tx_vbytes <= 0 || tx.fee_sats / tx.tx_vbytes > state.max_fee_rate_sat_vb) {
        return { ok: false, reason: "FEE_RATE_EXCEEDED" };
      }
      if (state.forbid_address_reuse) {
        const used = new Set(state.used_addresses);
        for (const o of tx.outputs) {
          if (used.has(o.address)) return { ok: false, reason: "ADDRESS_REUSE_DETECTED" };
        }
      }
      for (const o of tx.outputs) {
        if (o.is_change) {
          if (!intent.owned_change_addresses.includes(o.address)) {
            return { ok: false, reason: "UNOWNED_CHANGE_ADDRESS" };
          }
        } else if (o.address !== intent.expected_recipient_address) {
          return { ok: false, reason: "RECIPIENT_MISMATCH" };
        }
      }
      const inDig = computeInputsDigestHex(tx.inputs);
      const outDig = computeOutputsDigestHex(tx.outputs);
      if (
        intent.expected_inputs_digest &&
        intent.expected_inputs_digest.toLowerCase() !== inDig
      ) {
        return { ok: false, reason: "INPUTS_DIGEST_MISMATCH" };
      }
      if (
        intent.expected_outputs_digest &&
        intent.expected_outputs_digest.toLowerCase() !== outDig
      ) {
        return { ok: false, reason: "OUTPUTS_DIGEST_MISMATCH" };
      }
      if (msg.raw_tx_hex || msg.psbt_base64) {
        const parsed = msg.psbt_base64
          ? parsePsbtBase64(msg.psbt_base64, tx.network)
          : parseRawBitcoinTx(msg.raw_tx_hex, tx.network);
        if (
          parsed.inputs.length !== tx.inputs.length ||
          parsed.outputs.length !== tx.outputs.length
        ) {
          return { ok: false, reason: "RAW_TX_IO_COUNT_MISMATCH" };
        }
        for (let i = 0; i < parsed.inputs.length; i++) {
          if (
            parsed.inputs[i].txid !== tx.inputs[i].txid.toLowerCase() ||
            parsed.inputs[i].vout !== tx.inputs[i].vout
          ) {
            return { ok: false, reason: "RAW_TX_INPUT_MISMATCH" };
          }
        }
        for (let i = 0; i < parsed.outputs.length; i++) {
          if (
            parsed.outputs[i].amount_sats !== tx.outputs[i].amount_sats ||
            parsed.outputs[i].address !== tx.outputs[i].address
          ) {
            return { ok: false, reason: "RAW_TX_OUTPUT_MISMATCH" };
          }
        }
      }

      const commitment = computeQuorumIntentCommitment({
        intent_id: msg.intent_id,
        wallet_id: msg.wallet_id,
        network: tx.network,
        action_kind: tx.action_kind,
        issued_at_ms: msg.issued_at_ms,
        expires_at_ms: msg.expires_at_ms,
        intent,
        policy_epoch: msg.policy_epoch ?? state.policy_epoch,
      });
      const sigs = state.approvers
        .slice(0, state.min_quorum)
        .map((app) => signWithApprover(app, commitment));

      if (!msg.dry_run) {
        state.last_nonce = tx.nonce;
        state.rolling_spent_sats += spendSats;
        state.seen_request_ids.push(tx.request_id);
        state.consumed_intent_ids.push(msg.intent_id);
        for (const i of tx.inputs) state.used_addresses.push(i.address);
        for (const o of tx.outputs) state.used_addresses.push(o.address);
        if (psbtEvalTime !== null) state.psbt_last_eval_ms = psbtEvalTime;
        saveStateAtomic(stateFile, state);
      }

      return {
        ok: true,
        tx_commitment_hex: computeTxCommitmentHex(tx),
        intent_commitment_hex: commitment.toString("hex"),
        signatures: sigs,
      };
    }

    if (msg.op === "coauth_policy_transition") {
      const req = msg.request;
      if (req.wallet_id !== state.wallet_id) return { ok: false, reason: "WALLET_ID_MISMATCH" };
      if (
        req.expected_policy_epoch !== state.policy_epoch ||
        req.target_policy_epoch !== state.policy_epoch + 1
      ) {
        return { ok: false, reason: "POLICY_EPOCH_NOT_NEXT" };
      }
      if (state.consumed_transition_ids.includes(req.transition_id)) {
        return { ok: false, reason: "TRANSITION_ID_REPLAYED" };
      }
      if (state.signed_policy_epochs.includes(req.expected_policy_epoch)) {
        return { ok: false, reason: "POLICY_EPOCH_ALREADY_COAUTHORIZED" };
      }
      const nextPol = req.new_policy;
      if (nextPol) {
        if (nextPol.allow_geometric_veto !== false) {
          return { ok: false, reason: "TELEMETRY_VETO_FORBIDDEN" };
        }
        if (
          nextPol.require_cross_domain_policy_transition === false ||
          nextPol.require_cross_domain_remediation === false ||
          nextPol.require_pq_hybrid === false ||
          nextPol.require_pq_approvers === false ||
          nextPol.enforce_enrolled_pubkeys === false ||
          nextPol.require_hybrid_binding === false ||
          nextPol.require_bound_inputs === false ||
          nextPol.require_explicit_eval_time === false
        ) {
          return { ok: false, reason: "DOMAIN_B_REFUSES_POLICY_DOWNGRADE" };
        }
      }
      const revokedSet = new Set(req.revoke_intent_approver_ids || []);
      const remaining = state.approvers.filter((a) => !revokedSet.has(a.approver_id));
      const nextQuorum = req.new_intent_min_quorum ?? state.min_quorum;
      if (nextQuorum < state.min_quorum && !req.allow_threshold_reduction) {
        return { ok: false, reason: "DOMAIN_B_REFUSES_THRESHOLD_REDUCTION" };
      }
      if (remaining.length < nextQuorum || nextQuorum < 1) {
        return { ok: false, reason: "DOMAIN_B_INSUFFICIENT_REMAINING_QUORUM" };
      }
      const commitment = computePolicyCoauthCommitment(req);
      const coSigs = state.approvers
        .slice(0, state.min_quorum)
        .map((app) => signWithApprover(app, commitment));
      state.consumed_transition_ids.push(req.transition_id);
      state.signed_policy_epochs.push(req.expected_policy_epoch);
      if (msg.commit_epoch !== false) {
        state.policy_epoch = req.target_policy_epoch;
        if (nextPol) {
          state.max_spend_sats = nextPol.max_spend_sats;
          state.daily_velocity_limit_sats = nextPol.daily_velocity_limit_sats;
          state.max_fee_sats = nextPol.max_fee_sats;
          state.max_fee_rate_sat_vb = nextPol.max_fee_rate_sat_vb;
        }
      }
      saveStateAtomic(stateFile, state);
      return { ok: true, intent_co_signatures: coSigs };
    }

    if (msg.op === "coauth_remediation") {
      if (msg.wallet_id !== state.wallet_id) return { ok: false, reason: "WALLET_ID_MISMATCH" };
      if (state.consumed_recovery_ids.includes(msg.recovery_id)) {
        return { ok: false, reason: "RECOVERY_ID_REPLAYED" };
      }
      if ((msg.expected_policy_epoch ?? 0) < state.policy_epoch) {
        return { ok: false, reason: "POLICY_EPOCH_BELOW_DOMAIN_B" };
      }
      const txNonceFloor = msg.min_last_tx_nonce_floor ?? state.last_nonce;
      const spentFloor = msg.min_rolling_spent_sats_floor ?? state.rolling_spent_sats;
      if (txNonceFloor < state.last_nonce || spentFloor < state.rolling_spent_sats) {
        return {
          ok: false,
          reason: "DOMAIN_B_REFUSES_WATERMARK_REGRESSION",
          domain_b_last_nonce: state.last_nonce,
          domain_b_rolling_spent_sats: state.rolling_spent_sats,
        };
      }
      const commitment = computeRemediationCoauthCommitment({
        ...msg,
        min_last_tx_nonce_floor: txNonceFloor,
        min_rolling_spent_sats_floor: spentFloor,
      });
      const coSigs = state.approvers
        .slice(0, state.min_quorum)
        .map((app) => signWithApprover(app, commitment));
      state.consumed_recovery_ids.push(msg.recovery_id);
      state.policy_epoch = Math.max(state.policy_epoch, msg.expected_policy_epoch) + 1;
      saveStateAtomic(stateFile, state);
      return {
        ok: true,
        co_auth_signatures: coSigs,
        min_last_tx_nonce_floor: txNonceFloor,
        min_rolling_spent_sats_floor: spentFloor,
      };
    }

    if (msg.op === "shutdown") {
      return { ok: true, shutting_down: true };
    }
    return { ok: false, reason: `UNKNOWN_OP:${msg.op}` };
  }

  const isTcp = Boolean(args.tcpHost || args.tcpPort !== undefined);
  let authTokenBuf = null;
  let lastAuthSeq = 0;

  if (isTcp) {
    const tokenHex = String(process.env.AILEE_IPC_AUTH_TOKEN_HEX || "").trim();
    if (!/^[0-9a-fA-F]{64}$/.test(tokenHex)) {
      throw new Error("AILEE_IPC_AUTH_TOKEN_HEX (32-byte hex) is required for TCP/TLS daemon mode");
    }
    if (!args.tlsCert || !args.tlsKey || !args.tlsCa) {
      throw new Error("--tls-cert, --tls-key, and --tls-ca are required for TCP/TLS daemon mode");
    }
    authTokenBuf = Buffer.from(tokenHex, "hex");
  } else if (args.socket && fs.existsSync(args.socket)) {
    fs.unlinkSync(args.socket);
  }

  function decodeRpcLine(line) {
    if (!isTcp) {
      return JSON.parse(line);
    }
    const env = JSON.parse(line);
    if (
      !env ||
      typeof env.payload_json !== "string" ||
      !Number.isSafeInteger(env.auth_seq) ||
      env.auth_seq <= lastAuthSeq ||
      typeof env.auth_mac !== "string" ||
      !/^[0-9a-fA-F]{64}$/.test(env.auth_mac)
    ) {
      throw new Error("IPC_AUTH_FAILED");
    }
    const expected = crypto
      .createHmac("sha256", authTokenBuf)
      .update(`${env.auth_seq}:${env.payload_json}`, "utf8")
      .digest();
    const provided = Buffer.from(env.auth_mac, "hex");
    if (provided.length !== expected.length || !crypto.timingSafeEqual(provided, expected)) {
      throw new Error("IPC_AUTH_FAILED");
    }
    lastAuthSeq = env.auth_seq;
    return JSON.parse(env.payload_json);
  }

  let server;
  function onConnection(conn) {
    let buf = "";
    conn.on("data", (chunk) => {
      buf += chunk.toString("utf8");
      while (true) {
        const nl = buf.indexOf("\n");
        if (nl < 0) break;
        const line = buf.slice(0, nl);
        buf = buf.slice(nl + 1);
        if (!line.trim()) continue;
        let resp;
        let shouldShutdown = false;
        try {
          const req = decodeRpcLine(line);
          resp = handleRpc(req);
          shouldShutdown = req.op === "shutdown";
        } catch (err) {
          resp = { ok: false, reason: `RPC_ERROR:${err.message}` };
        }
        conn.write(JSON.stringify(resp) + "\n");
        if (shouldShutdown) {
          conn.end();
          server.close(() => {
            if (!isTcp && args.socket && fs.existsSync(args.socket)) fs.unlinkSync(args.socket);
            process.exit(0);
          });
        }
      }
    });
  }

  if (isTcp) {
    const listenHost = args.tcpHost || "127.0.0.1";
    const listenPort = Number.isSafeInteger(args.tcpPort) ? args.tcpPort : 0;
    server = tls.createServer(
      {
        cert: fs.readFileSync(args.tlsCert),
        key: fs.readFileSync(args.tlsKey),
        ca: fs.readFileSync(args.tlsCa),
        requestCert: true,
        rejectUnauthorized: true,
        minVersion: "TLSv1.2",
      },
      onConnection
    );
    server.listen(listenPort, listenHost, () => {
      const addr = server.address();
      process.stdout.write(
        JSON.stringify({
          ready: true,
          transport: "tls+hmac",
          host: addr.address,
          port: addr.port,
          pid: process.pid,
        }) + "\n"
      );
    });
  } else {
    server = net.createServer(onConnection);
    server.listen(args.socket, () => {
      fs.chmodSync(args.socket, 0o600);
      process.stdout.write(JSON.stringify({ ready: true, transport: "af_unix", socket: args.socket, pid: process.pid }) + "\n");
    });
  }
}

const args = parseArgs(process.argv);
if (args.verifyOnly && args.batch) {
  await runVerifyBatch();
} else if (args.verifyOnly) {
  runVerifyOnly();
} else if (args.daemon) {
  runDaemon(args);
} else {
  process.stderr.write("Usage: domain_b_approver_daemon.mjs --verify-only | --daemon ...\n");
  process.exit(1);
}
