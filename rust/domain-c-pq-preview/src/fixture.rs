//! Test-only co-signing using a locally enrolled key and derived synthetic outpoints.
//! No live-chain or general signing API.
use super::{boundary, custody_shared, decode_hex, fingerprint, operator, receipt::Receipt, Enrollment, Request};
use bitcoin::hashes::Hash;
use bitcoin::psbt::Psbt;
use bitcoin::secp256k1::{Keypair, Message, Secp256k1};
use bitcoin::sighash::{Prevouts, SighashCache, TapSighashType};
use bitcoin::taproot::{LeafVersion, Signature, TapLeafHash};
use bitcoin::{ScriptBuf, TxOut};
use serde::Deserialize;
use std::fs::File;
use std::io::Read;
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FixtureRequest {
    pub(super) authorization: Request,
    pub(super) psbt_hex: String,
}

pub(super) fn enrolled(e: &Enrollment) -> Result<custody_shared::Session, &'static str> {
    let binding = e.custody.as_ref().ok_or("missing_custody_binding")?;
    decode_hex(&binding.manifest_sha256, 32)?;
    let session = custody_shared::open_session(Path::new(&binding.config_path), Path::new(&binding.directory))?;
    let c = &session.config;
    let m = &session.manifest;
    if session.manifest_sha256 != binding.manifest_sha256
        || c.wallet_id != e.wallet_id || c.policy_epoch != e.policy_epoch
        || c.policy_commitment_sha256 != e.policy_commitment_sha256
        || c.reservation_keys != e.reservation_keys || c.quorum != e.quorum
        || c.policy_key != e.policy_key || c.chain_key != e.chain_key || c.runtime_key != e.runtime_key
        || m.descriptor_sha256 != e.descriptor_sha256
        || m.operational_tapleaf_hash != e.operational_tapleaf_hash
        || m.domain_c_key_id != e.domain_c_key_id
    {
        return Err("custody_enrollment_mismatch");
    }
    Ok(session)
}

// These derived identifiers are synthetic, not chain observations.
fn synthetic_txid(key: &str, index: u8) -> Result<String, &'static str> {
    let mut bytes = b"ailee-domain-c-synthetic-outpoint/v1\0".to_vec();
    bytes.extend(decode_hex(key, 32)?);
    bytes.push(index);
    Ok(fingerprint(&bytes))
}

pub(super) fn cosign(psbt_hex: &str, receipt: &Receipt, custody: &custody_shared::Session) -> Result<String, &'static str> {
    let roles = custody.manifest.role_keys.clone();
    if receipt.domain_c_key_id != custody.manifest.domain_c_key_id {
        return Err("custody_receipt_mismatch");
    }
    boundary::inspect_psbt(psbt_hex, &roles, receipt)?;
    operator::verify_operator(psbt_hex, &roles)?;
    let raw = decode_hex(psbt_hex, psbt_hex.len() / 2)?;
    let mut psbt = Psbt::deserialize(&raw).map_err(|_| "fixture_psbt_decode_failure")?;
    let prevouts: Vec<TxOut> = psbt
        .inputs
        .iter()
        .map(|input| input.witness_utxo.clone().ok_or("missing_witness_utxo"))
        .collect::<Result<_, _>>()?;
    if psbt.unsigned_tx.input.len() != 2 {
        return Err("synthetic_input_count");
    }
    for (i, input) in psbt.unsigned_tx.input.iter().enumerate() {
        if input.previous_output.txid.to_string() != synthetic_txid(&roles[0], i as u8)?
            || input.previous_output.vout != [3, 7][i]
        {
            return Err("not_enrollment_synthetic_outpoint");
        }
    }
    if prevouts.len() != 2
        || prevouts[0].value.to_sat() != 120_000
        || prevouts[1].value.to_sat() != 90_000
    {
        return Err("not_fixed_fixture_prevout_amounts");
    }
    let secp = Secp256k1::new();
    let keypair = Keypair::from_secret_key(&secp, &custody.secret);
    let (key, _) = keypair.x_only_public_key();
    if key.to_string() != roles[0] {
        return Err("custody_key_mismatch");
    }
    let mut operational = vec![0x20];
    operational.extend(key.serialize());
    operational.extend([0xad, 0x20]);
    operational.extend(decode_hex(&roles[1], 32)?);
    operational.push(0xac);
    let leaf = TapLeafHash::from_script(
        &ScriptBuf::from_bytes(operational),
        LeafVersion::TapScript,
    );
    let mut cache = SighashCache::new(&psbt.unsigned_tx);
    for (index, input) in psbt.inputs.iter_mut().enumerate() {
        let hash = cache
            .taproot_script_spend_signature_hash(
                index,
                &Prevouts::All(&prevouts),
                leaf,
                TapSighashType::Default,
            )
            .map_err(|_| "fixture_sighash_failure")?;
        let message = Message::from_digest(hash.to_byte_array());
        let mut aux = [0u8; 32];
        File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut aux))
            .map_err(|_| "fixture_randomness_unavailable")?;
        let signature = secp.sign_schnorr_with_aux_rand(&message, &keypair, &aux);
        secp.verify_schnorr(&signature, &message, &key)
            .map_err(|_| "fixture_self_verification_failure")?;
        if input
            .tap_script_sigs
            .insert(
                (key, leaf),
                Signature {
                    signature,
                    sighash_type: TapSighashType::Default,
                },
            )
            .is_some()
        {
            return Err("fixture_signature_already_present");
        }
    }
    Ok(psbt.serialize().iter().map(|b| format!("{b:02x}")).collect())
}
