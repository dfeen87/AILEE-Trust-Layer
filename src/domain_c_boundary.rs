//! Restricted Domain C prototype: public transaction binding, no signing.
//! No key loading, IPC listener, arbitrary digest signing or signing permit.
#[path = "domain_c_receipt.rs"]
pub(crate) mod receipt;

#[path = "domain_c_psbt.rs"]
mod psbt;

use receipt::{encode, Receipt};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::io::{self, Read};

const MAX_REQUEST: usize = 262_144;
const MAX_TX_BYTES: usize = 65_536;
const MAX_ITEMS: usize = 128;
const MAX_MONEY: u64 = 2_100_000_000_000_000;

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Status {},
    InspectPsbt {
        psbt_hex: String,
        role_keys: [String; 5],
        receipt: Box<Receipt>,
    },
    InspectBinding {
        unsigned_tx_hex: String,
        prevouts: Vec<Prevout>,
        receipt: Box<Receipt>,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prevout {
    txid: String,
    vout: u32,
    amount_sats: u64,
    script_pubkey_hex: String,
}

#[derive(Serialize)]
pub(crate) struct Commitments {
    unsigned_txid: String,
    sha_prevouts: String,
    sha_amounts: String,
    sha_scriptpubkeys: String,
    sha_sequences: String,
    sha_outputs: String,
}

#[derive(Serialize)]
struct Response {
    signing_enabled: bool,
    authorization_granted: bool,
    status: &'static str,
    commitments: Option<Commitments>,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn decode_hex(value: &str, max: usize) -> Result<Vec<u8>, &'static str> {
    if value.len() > max * 2
        || value.len() & 1 != 0
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err("invalid_hex");
    }
    (0..value.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&value[i..i + 2], 16).map_err(|_| "invalid_hex"))
        .collect()
}

fn sha(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(n).ok_or("length_overflow")?;
        let value = self
            .bytes
            .get(self.pos..end)
            .ok_or("truncated_transaction")?;
        self.pos = end;
        Ok(value)
    }

    fn u32(&mut self) -> Result<u32, &'static str> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().map_err(|_| "invalid_u32")?,
        ))
    }

    fn u64(&mut self) -> Result<u64, &'static str> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().map_err(|_| "invalid_u64")?,
        ))
    }

    fn compact(&mut self, max: usize) -> Result<usize, &'static str> {
        let n = match self.take(1)?[0] {
            b @ 0..=252 => u64::from(b),
            253 => {
                let n = u16::from_le_bytes(
                    self.take(2)?
                        .try_into()
                        .map_err(|_| "invalid_compactsize")?,
                );
                if n < 253 {
                    return Err("noncanonical_compactsize");
                }
                u64::from(n)
            }
            254 => {
                let n = self.u32()?;
                if n <= u32::from(u16::MAX) {
                    return Err("noncanonical_compactsize");
                }
                u64::from(n)
            }
            _ => {
                let n = self.u64()?;
                if n <= u64::from(u32::MAX) {
                    return Err("noncanonical_compactsize");
                }
                n
            }
        };
        if n > max as u64 {
            return Err("profile_limit");
        }
        Ok(n as usize)
    }
}

fn money_add(total: u64, value: u64) -> Result<u64, &'static str> {
    if value > MAX_MONEY {
        return Err("amount_range");
    }
    total
        .checked_add(value)
        .filter(|n| *n <= MAX_MONEY)
        .ok_or("amount_range")
}

fn reconstruct(raw: &[u8], prevouts: &[Prevout]) -> Result<Commitments, &'static str> {
    let mut reader = Reader { bytes: raw, pos: 0 };
    if reader.u32()? != 2 {
        return Err("unsupported_transaction_version");
    }
    let count = reader.compact(MAX_ITEMS)?;
    if count == 0 || count != prevouts.len() {
        return Err("input_count_mismatch");
    }
    let mut seen = HashSet::new();
    let mut outpoints = Vec::new();
    let mut amounts = Vec::new();
    let mut scripts = Vec::new();
    let mut sequences = Vec::new();
    let mut total_in = 0;
    for prevout in prevouts {
        let outpoint = reader.take(36)?;
        if !seen.insert(outpoint) || outpoint[..32] == [0; 32] {
            return Err("duplicate_or_null_outpoint");
        }
        let mut claimed_txid = decode_hex(&prevout.txid, 32)?;
        if claimed_txid.len() != 32 {
            return Err("invalid_prevout_txid");
        }
        claimed_txid.reverse();
        if outpoint[..32] != claimed_txid || outpoint[32..] != prevout.vout.to_le_bytes() {
            return Err("prevout_order_or_identity_mismatch");
        }
        reader.compact(0)?; // unsigned PSBT transaction scriptSig must be empty
        let sequence = reader.take(4)?;
        let script = decode_hex(&prevout.script_pubkey_hex, 34)?;
        if script.len() != 34 || script[..2] != [0x51, 0x20] {
            return Err("unsupported_prevout_script");
        }
        if prevout.amount_sats == 0 {
            return Err("zero_prevout_amount");
        }
        total_in = money_add(total_in, prevout.amount_sats)?;
        outpoints.extend_from_slice(outpoint);
        amounts.extend_from_slice(&prevout.amount_sats.to_le_bytes());
        scripts.push(34);
        scripts.extend_from_slice(&script);
        sequences.extend_from_slice(sequence);
    }

    let output_count = reader.compact(MAX_ITEMS)?;
    if output_count == 0 {
        return Err("empty_outputs");
    }
    let output_start = reader.pos;
    let mut total_out = 0;
    for _ in 0..output_count {
        total_out = money_add(total_out, reader.u64()?)?;
        let len = reader.compact(10_000)?;
        if len == 0 {
            return Err("empty_output_script");
        }
        reader.take(len)?;
    }
    let output_end = reader.pos;
    reader.take(4)?; // locktime, committed by the unsigned transaction ID
    if reader.pos != raw.len() || total_out > total_in {
        return Err("transaction_trailing_data_or_overspend");
    }
    let mut txid = Sha256::digest(Sha256::digest(raw)).to_vec();
    txid.reverse();
    Ok(Commitments {
        unsigned_txid: hex(&txid),
        sha_prevouts: sha(&outpoints),
        sha_amounts: sha(&amounts),
        sha_scriptpubkeys: sha(&scripts),
        sha_sequences: sha(&sequences),
        sha_outputs: sha(&raw[output_start..output_end]),
    })
}

fn inspect(tx: &str, prevouts: &[Prevout], claim: &Receipt) -> Result<Commitments, &'static str> {
    // Validate all receipt fields; this does NOT authenticate the receipt.
    encode(claim)?;
    let raw = decode_hex(tx, MAX_TX_BYTES)?;
    let c = reconstruct(&raw, prevouts)?;
    if c.unsigned_txid != claim.unsigned_txid
        || c.sha_prevouts != claim.sha_prevouts
        || c.sha_amounts != claim.sha_amounts
        || c.sha_scriptpubkeys != claim.sha_scriptpubkeys
        || c.sha_sequences != claim.sha_sequences
        || c.sha_outputs != claim.sha_outputs
    {
        return Err("receipt_transaction_binding_mismatch");
    }
    Ok(c)
}

pub(crate) fn inspect_psbt(
    psbt_hex: &str,
    role_keys: &[String; 5],
    receipt: &Receipt,
) -> Result<Commitments, &'static str> {
    psbt::inspect_psbt(psbt_hex, role_keys, receipt)
}

pub(crate) type PsbtCryptoCheck = fn(&str, &[String; 5]) -> Result<(), &'static str>;

pub(crate) fn run(crypto_check: Option<PsbtCryptoCheck>) -> Result<(), &'static str> {
    let mut raw = Vec::new();
    io::stdin()
        .take((MAX_REQUEST + 1) as u64)
        .read_to_end(&mut raw)
        .map_err(|_| "input_read_failure")?;
    if raw.len() > MAX_REQUEST {
        return Err("request_too_large");
    }
    let request: Request = serde_json::from_slice(&raw).map_err(|_| "invalid_request")?;
    let (status, commitments) = match request {
        Request::Status {} => ("disabled", None),
        Request::InspectPsbt {
            psbt_hex,
            role_keys,
            receipt,
        } => {
            let commitments = inspect_psbt(&psbt_hex, &role_keys, &receipt)?;
            let status = if let Some(check) = crypto_check {
                check(&psbt_hex, &role_keys)?;
                "operator_signatures_verified_only"
            } else {
                "psbt_structure_matches_only"
            };
            (status, Some(commitments))
        }
        Request::InspectBinding {
            unsigned_tx_hex,
            prevouts,
            receipt,
        } => (
            "binding_matches_only",
            Some(inspect(&unsigned_tx_hex, &prevouts, &receipt)?),
        ),
    };
    let response = Response {
        signing_enabled: false,
        authorization_granted: false,
        status,
        commitments,
    };
    println!(
        "{}",
        serde_json::to_string(&response).map_err(|_| "response_encoding_failure")?
    );
    Ok(())
}
