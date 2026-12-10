//! Public-only operator authentication qualification. No Bitcoin signing.
#![forbid(unsafe_code)]
#[path = "../../../../src/domain_c_boundary.rs"]
mod boundary;

use bitcoin::hashes::Hash;
use bitcoin::psbt::Psbt;
use bitcoin::secp256k1::{Message, Secp256k1, XOnlyPublicKey};
use bitcoin::sighash::{Prevouts, SighashCache, TapSighashType};
use bitcoin::taproot::{LeafVersion, TapLeafHash, TaprootBuilder};
use bitcoin::{ScriptBuf, TxOut};

const NUMS: &str = "50929b74c1a04954b78b4b6035e97a5e078a5a0f28ec96d547bfee9ace803ac0";

fn verify_operator(psbt_hex: &str, roles: &[String; 5]) -> Result<(), &'static str> {
    // The shared structural boundary has already checked canonical hex,
    // strict PSBT maps, transaction commitments and the exact two-leaf profile.
    let raw: Vec<u8> = (0..psbt_hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&psbt_hex[i..i + 2], 16).map_err(|_| "invalid_hex"))
        .collect::<Result<_, _>>()?;
    let psbt = Psbt::deserialize(&raw).map_err(|_| "bitcoin_psbt_decode_failure")?;
    let keys: Vec<XOnlyPublicKey> = roles
        .iter()
        .map(|s| s.parse().map_err(|_| "invalid_curve_point"))
        .collect::<Result<_, _>>()?;
    let nums: XOnlyPublicKey = NUMS.parse().map_err(|_| "invalid_nums_point")?;
    let mut operational = vec![0x20];
    operational.extend(keys[0].serialize());
    operational.extend([0xad, 0x20]);
    operational.extend(keys[1].serialize());
    operational.push(0xac);
    let operational = ScriptBuf::from_bytes(operational);
    let mut recovery = vec![0x20];
    recovery.extend(keys[2].serialize());
    recovery.extend([0xac, 0x20]);
    recovery.extend(keys[3].serialize());
    recovery.extend([0xba, 0x20]);
    recovery.extend(keys[4].serialize());
    recovery.extend([0xba, 0x52, 0x9d, 0x5a, 0xb2]);
    let secp = Secp256k1::verification_only();
    let info = TaprootBuilder::new()
        .add_leaf(1, operational.clone())
        .map_err(|_| "invalid_operational_leaf")?
        .add_leaf(1, ScriptBuf::from_bytes(recovery))
        .map_err(|_| "invalid_recovery_leaf")?
        .finalize(&secp, nums)
        .map_err(|_| "taproot_derivation_failure")?;
    let expected_script = ScriptBuf::new_p2tr_tweaked(info.output_key());
    let expected_control = info
        .control_block(&(operational.clone(), LeafVersion::TapScript))
        .ok_or("missing_operational_control")?;
    let leaf = TapLeafHash::from_script(&operational, LeafVersion::TapScript);
    let prevouts: Vec<TxOut> = psbt
        .inputs
        .iter()
        .map(|input| input.witness_utxo.clone().ok_or("missing_witness_utxo"))
        .collect::<Result<_, _>>()?;
    let mut cache = SighashCache::new(&psbt.unsigned_tx);
    for (index, (input, prevout)) in psbt.inputs.iter().zip(&prevouts).enumerate() {
        if prevout.script_pubkey != expected_script {
            return Err("prevout_not_fixed_descriptor");
        }
        if input.tap_scripts.len() != 1
            || input.tap_scripts.get(&expected_control)
                != Some(&(operational.clone(), LeafVersion::TapScript))
        {
            return Err("invalid_control_block_or_parity");
        }
        if input.tap_script_sigs.len() != 1 {
            return Err("invalid_operator_signature_set");
        }
        let signature = input
            .tap_script_sigs
            .get(&(keys[1], leaf))
            .ok_or("missing_operator_signature")?;
        if signature.sighash_type != TapSighashType::Default {
            return Err("unsupported_sighash");
        }
        let hash = cache
            .taproot_script_spend_signature_hash(
                index,
                &Prevouts::All(&prevouts),
                leaf,
                TapSighashType::Default,
            )
            .map_err(|_| "sighash_reconstruction_failure")?;
        secp.verify_schnorr(
            &signature.signature,
            &Message::from_digest(hash.to_byte_array()),
            &keys[1],
        )
        .map_err(|_| "invalid_operator_schnorr_signature")?;
    }
    Ok(())
}

fn main() {
    if let Err(reason) = boundary::run(Some(verify_operator)) {
        eprintln!("{reason}");
        std::process::exit(1);
    }
}
