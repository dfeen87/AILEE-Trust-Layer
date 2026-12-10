//! Strict public-only fixed-profile PSBT v0 inspector.
//! Does not verify elliptic curve points, output tweaks, or Schnorr signatures.
use super::{decode_hex, hex, reconstruct, Commitments, Prevout, Reader, Receipt, MAX_ITEMS};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

const NUMS: &str = "50929b74c1a04954b78b4b6035e97a5e078a5a0f28ec96d547bfee9ace803ac0";
const MAX_PSBT_BYTES: usize = 100_000;
const FIELD_PRIME: &str = "fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f";

fn tagged(tag: &[u8], payload: &[u8]) -> [u8; 32] {
    let tag_hash = Sha256::digest(tag);
    let mut h = Sha256::new();
    h.update(tag_hash);
    h.update(tag_hash);
    h.update(payload);
    h.finalize().into()
}

fn leaf(script: &[u8]) -> [u8; 32] {
    let mut bytes = vec![0xc0, script.len() as u8];
    bytes.extend_from_slice(script);
    tagged(b"TapLeaf", &bytes)
}

struct Tree {
    operator: Vec<u8>,
    operational: Vec<u8>,
    operational_hash: [u8; 32],
    recovery_hash: [u8; 32],
    root: [u8; 32],
    nums: Vec<u8>,
}

fn tree(keys: &[String; 5], receipt: &Receipt) -> Result<Tree, &'static str> {
    let nums = decode_hex(NUMS, 32)?;
    let mut points = Vec::new();
    let mut seen = HashSet::new();
    for key in keys {
        let bytes = decode_hex(key, 32)?;
        if bytes.len() != 32
            || key.as_str() >= FIELD_PRIME
            || bytes.iter().all(|b| *b == 0)
            || bytes == nums
            || !seen.insert(key)
        {
            return Err("invalid_role_key_encoding");
        }
        points.push(bytes);
    }
    let descriptor = format!(
        "tr({NUMS},{{and_v(v:pk({}),pk({})),and_v(v:multi_a(2,{},{},{}),older(10))}})",
        keys[0], keys[1], keys[2], keys[3], keys[4]
    );
    let mut operational = vec![0x20];
    operational.extend_from_slice(&points[0]);
    operational.extend([0xad, 0x20]);
    operational.extend_from_slice(&points[1]);
    operational.push(0xac);
    let mut recovery = vec![0x20];
    recovery.extend_from_slice(&points[2]);
    recovery.extend([0xac, 0x20]);
    recovery.extend_from_slice(&points[3]);
    recovery.extend([0xba, 0x20]);
    recovery.extend_from_slice(&points[4]);
    recovery.extend([0xba, 0x52, 0x9d, 0x5a, 0xb2]);
    let operational_hash = leaf(&operational);
    let recovery_hash = leaf(&recovery);
    let mut children = [operational_hash, recovery_hash];
    children.sort_unstable();
    let root = tagged(b"TapBranch", &children.concat());
    if receipt.descriptor_sha256 != hex(&Sha256::digest(descriptor.as_bytes()))
        || receipt.operational_tapleaf_hash != hex(&operational_hash)
    {
        return Err("descriptor_commitment_mismatch");
    }
    Ok(Tree {
        operator: points[1].clone(),
        operational,
        operational_hash,
        recovery_hash,
        root,
        nums,
    })
}

// Canonical CompactSize for both key and value lengths. This profile allows
// only single-byte known key types; every unknown or duplicate field fails.
type PsbtEntry<'a> = (&'a [u8], &'a [u8]);

fn entry<'a>(r: &mut Reader<'a>) -> Result<Option<PsbtEntry<'a>>, &'static str> {
    let n = r.compact(66)?;
    if n == 0 {
        return Ok(None);
    }
    let key = r.take(n)?;
    let size = r.compact(MAX_PSBT_BYTES)?;
    let value = r.take(size)?;
    Ok(Some((key, value)))
}

type TransactionCounts = (Vec<(String, u32)>, usize);

fn transaction_counts(raw: &[u8]) -> Result<TransactionCounts, &'static str> {
    let mut r = Reader { bytes: raw, pos: 0 };
    if r.u32()? != 2 {
        return Err("unsupported_transaction_version");
    }
    let inputs = r.compact(MAX_ITEMS)?;
    if inputs == 0 {
        return Err("empty_inputs");
    }
    let mut outpoints = Vec::new();
    for _ in 0..inputs {
        let mut txid = r.take(32)?.to_vec();
        txid.reverse();
        let vout = r.u32()?;
        r.compact(0)?;
        r.take(4)?;
        outpoints.push((hex(&txid), vout));
    }
    let outputs = r.compact(MAX_ITEMS)?;
    if outputs == 0 {
        return Err("empty_outputs");
    }
    for _ in 0..outputs {
        r.take(8)?;
        let n = r.compact(10_000)?;
        r.take(n)?;
    }
    r.take(4)?;
    if r.pos != raw.len() {
        return Err("trailing_transaction_bytes");
    }
    Ok((outpoints, outputs))
}

fn input(
    r: &mut Reader<'_>,
    tree: &Tree,
    txid: String,
    vout: u32,
) -> Result<Prevout, &'static str> {
    let mut seen = HashSet::new();
    let mut witness = None;
    let mut operator_signature = false;
    let mut operational_leaf = false;
    while let Some((key, value)) = entry(r)? {
        if !seen.insert(key) {
            return Err("duplicate_psbt_key");
        }
        match key[0] {
            // witness UTXO: exactly an amount and a canonical P2TR script.
            0x01 if key.len() == 1 && value.len() == 43 => {
                let mut v = Reader {
                    bytes: value,
                    pos: 0,
                };
                let amount = v.u64()?;
                if v.compact(34)? != 34 {
                    return Err("invalid_witness_utxo");
                }
                let script = v.take(34)?;
                if script[..2] != [0x51, 0x20] {
                    return Err("invalid_witness_utxo");
                }
                witness = Some((amount, hex(script)));
            }
            // Only explicit SIGHASH_DEFAULT or omission is supported.
            0x03 if key.len() == 1 && value == [0; 4] => {}
            // Operator's signature only, exact role and leaf; no cryptographic
            // validity claim. 65-byte signatures are not accepted here.
            0x14 if key.len() == 65
                && key[1..33] == tree.operator
                && key[33..] == tree.operational_hash
                && value.len() == 64 =>
            {
                operator_signature = true;
            }
            // Two-leaf control block: one sibling, NUMS, leaf version c0.
            // Parity is syntactic only until curve verification is added.
            0x15 if key.len() == 66
                && key[1] & 0xfe == 0xc0
                && key[2..34] == tree.nums
                && key[34..] == tree.recovery_hash
                && value.len() == tree.operational.len() + 1
                && value[..tree.operational.len()] == tree.operational
                && value[tree.operational.len()] == 0xc0 =>
            {
                if operational_leaf {
                    return Err("multiple_operational_control_blocks");
                }
                operational_leaf = true;
            }
            0x17 if key.len() == 1 && value == tree.nums => {}
            0x18 if key.len() == 1 && value == tree.root => {}
            _ => return Err("unsupported_psbt_input_field"),
        }
    }
    if !operator_signature || !operational_leaf {
        return Err("missing_operational_metadata");
    }
    let (amount_sats, script_pubkey_hex) = witness.ok_or("missing_witness_utxo")?;
    Ok(Prevout {
        txid,
        vout,
        amount_sats,
        script_pubkey_hex,
    })
}

pub(super) fn inspect_psbt(
    psbt: &str,
    keys: &[String; 5],
    receipt: &Receipt,
) -> Result<Commitments, &'static str> {
    super::encode(receipt)?;
    let tree = tree(keys, receipt)?;
    let raw = decode_hex(psbt, MAX_PSBT_BYTES)?;
    let mut r = Reader {
        bytes: &raw,
        pos: 0,
    };
    if r.take(5)? != b"psbt\xff" {
        return Err("invalid_psbt_magic");
    }
    // Exactly one global unsigned transaction, no xpub or PSBT v2 metadata.
    let (key, tx) = entry(&mut r)?.ok_or("missing_unsigned_transaction")?;
    if key != [0] || tx.len() > super::MAX_TX_BYTES || entry(&mut r)?.is_some() {
        return Err("unsupported_psbt_global_map");
    }
    let (outpoints, outputs) = transaction_counts(tx)?;
    let mut prevouts = Vec::with_capacity(outpoints.len());
    for (txid, vout) in outpoints {
        prevouts.push(input(&mut r, &tree, txid, vout)?);
    }
    // Fixed-key profile has no output derivation metadata. Output maps must
    // be present and empty; actual change ownership is not established here.
    for _ in 0..outputs {
        if entry(&mut r)?.is_some() {
            return Err("unsupported_psbt_output_field");
        }
    }
    if r.pos != raw.len() {
        return Err("trailing_psbt_bytes");
    }
    let c = reconstruct(tx, &prevouts)?;
    if c.unsigned_txid != receipt.unsigned_txid
        || c.sha_prevouts != receipt.sha_prevouts
        || c.sha_amounts != receipt.sha_amounts
        || c.sha_scriptpubkeys != receipt.sha_scriptpubkeys
        || c.sha_sequences != receipt.sha_sequences
        || c.sha_outputs != receipt.sha_outputs
    {
        return Err("receipt_transaction_binding_mismatch");
    }
    Ok(c)
}
