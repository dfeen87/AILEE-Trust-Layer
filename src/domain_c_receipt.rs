//! Shared canonical pre-signing receipt encoder for public Rust verifiers.
use serde::{Deserialize, Serialize};

const DOMAIN: &[u8] = b"ailee-btc-presign-reservation/v1\0";
const GENESIS: &str = "0f9188f13cb7b2c71f2a335e3a4fc328bf5beb436012afca590b1a11466e2206";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Receipt {
    pub(crate) schema_version: u8,
    pub(crate) network_genesis_hash: String,
    pub(crate) wallet_id: String,
    pub(crate) descriptor_sha256: String,
    pub(crate) operational_tapleaf_hash: String,
    pub(crate) domain_c_key_id: String,
    pub(crate) unsigned_txid: String,
    pub(crate) sha_prevouts: String,
    pub(crate) sha_amounts: String,
    pub(crate) sha_scriptpubkeys: String,
    pub(crate) sha_sequences: String,
    pub(crate) sha_outputs: String,
    pub(crate) intent_commitment_sha256: String,
    pub(crate) policy_commitment_sha256: String,
    pub(crate) policy_epoch: String,
    pub(crate) reservation_nonce: String,
    pub(crate) issued_at_ms: String,
    pub(crate) expires_at_ms: String,
    pub(crate) domain_c_challenge: String,
    pub(crate) sighash_type: u8,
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

pub(crate) fn encode(r: &Receipt) -> Result<Vec<u8>, &'static str> {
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
