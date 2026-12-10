//! Public-only pre-signing receipt interoperability verifier.
use serde::{Deserialize, Serialize};
use std::io::{self, Read};

const DOMAIN: &[u8] = b"ailee-btc-presign-reservation/v1\0";
const GENESIS: &str = "0f9188f13cb7b2c71f2a335e3a4fc328bf5beb436012afca590b1a11466e2206";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema_version: u8,
    network_genesis_hash: String,
    wallet_id: String,
    descriptor_sha256: String,
    operational_tapleaf_hash: String,
    domain_c_key_id: String,
    unsigned_txid: String,
    sha_prevouts: String,
    sha_amounts: String,
    sha_scriptpubkeys: String,
    sha_sequences: String,
    sha_outputs: String,
    intent_commitment_sha256: String,
    policy_commitment_sha256: String,
    policy_epoch: String,
    reservation_nonce: String,
    issued_at_ms: String,
    expires_at_ms: String,
    domain_c_challenge: String,
    sighash_type: u8,
}

fn hex32(value: &str) -> Result<[u8; 32], &'static str> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err("invalid hex field");
    }
    let mut result = [0; 32];
    for (i, byte) in result.iter_mut().enumerate() {
        *byte =
            u8::from_str_radix(&value[i * 2..i * 2 + 2], 16).map_err(|_| "invalid hex field")?;
    }
    Ok(result)
}

fn u64_field(value: &str) -> Result<u64, &'static str> {
    if value.is_empty()
        || value.len() > 20
        || value.starts_with('0')
        || !value.bytes().all(|b| b.is_ascii_digit())
    {
        return Err("invalid u64");
    }
    value.parse().map_err(|_| "u64 overflow")
}

fn encode(r: &Receipt) -> Result<Vec<u8>, &'static str> {
    if r.schema_version != 1 || r.network_genesis_hash != GENESIS || r.sighash_type != 0 {
        return Err("unsupported receipt profile");
    }
    let wallet = r.wallet_id.as_bytes();
    if wallet.is_empty()
        || wallet.len() > 64
        || !wallet
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(b))
    {
        return Err("invalid wallet identifier");
    }
    let issued = u64_field(&r.issued_at_ms)?;
    let expires = u64_field(&r.expires_at_ms)?;
    if expires <= issued {
        return Err("invalid receipt interval");
    }
    let mut result = DOMAIN.to_vec();
    result.push(1);
    result.extend(hex32(GENESIS)?);
    result.extend((wallet.len() as u16).to_be_bytes());
    result.extend(wallet);
    for value in [
        &r.descriptor_sha256,
        &r.operational_tapleaf_hash,
        &r.domain_c_key_id,
        &r.unsigned_txid,
        &r.sha_prevouts,
        &r.sha_amounts,
        &r.sha_scriptpubkeys,
        &r.sha_sequences,
        &r.sha_outputs,
        &r.intent_commitment_sha256,
        &r.policy_commitment_sha256,
    ] {
        result.extend(hex32(value)?);
    }
    for n in [
        u64_field(&r.policy_epoch)?,
        u64_field(&r.reservation_nonce)?,
        issued,
        expires,
    ] {
        result.extend(n.to_be_bytes());
    }
    result.extend(hex32(&r.domain_c_challenge)?);
    result.push(0);
    Ok(result)
}

fn run() -> Result<(), &'static str> {
    let mut raw = Vec::new();
    io::stdin()
        .take(4097)
        .read_to_end(&mut raw)
        .map_err(|_| "input read failure")?;
    if raw.len() > 4096 {
        return Err("input too large");
    }
    let receipt: Receipt = serde_json::from_slice(&raw).map_err(|_| "invalid JSON")?;
    let canonical = serde_json::to_vec(&receipt).map_err(|_| "invalid JSON")?;
    if raw != canonical {
        return Err("noncanonical transport");
    }
    let encoded = encode(&receipt)?;
    let hex: String = encoded.iter().map(|byte| format!("{byte:02x}")).collect();
    println!("{hex}");
    Ok(())
}

fn main() {
    if run().is_err() {
        eprintln!("invalid pre-signing receipt");
        std::process::exit(1);
    }
}
