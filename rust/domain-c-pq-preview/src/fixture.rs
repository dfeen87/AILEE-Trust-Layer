//! Test-only co-signing of one fixed, never-funded synthetic transaction.
//! The scalar is public. No key loading, real custody or general signing API.
use super::{boundary, decode_hex, fingerprint, operator, receipt::Receipt, Request};
use bitcoin::hashes::Hash;
use bitcoin::psbt::Psbt;
use bitcoin::secp256k1::{Keypair, Message, Secp256k1, SecretKey};
use bitcoin::sighash::{Prevouts, SighashCache, TapSighashType};
use bitcoin::taproot::{LeafVersion, Signature, TapLeafHash};
use bitcoin::{ScriptBuf, TxOut};
use serde::Deserialize;
use std::fs::File;
use std::io::Read;

const TXID: &str = "391a0e156d2f4f47c5790ecd6af74d97729f9824a7675a7114a7ed9fd37c7684";
const KEYS: [&str; 5] = [
    "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798",
    "c6047f9441ed7d6d3045406e95c07cd85c778e4b8cef3ca7abac09b95c709ee5",
    "f9308a019258c31049344f85f89d5229b531c845836f99b08601f113bce036f9",
    "e493dbf1c10d80f3581e4904930b1404cc6c13900ee0758474fa94abe8c4cd13",
    "2f8bde4d1a07209355b4a7250a5c5128e88b84bddc619ab7cba8d569b240efe4",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FixtureRequest {
    pub(super) authorization: Request,
    pub(super) psbt_hex: String,
}

pub(super) fn cosign(psbt_hex: &str, receipt: &Receipt) -> Result<String, &'static str> {
    let roles = KEYS.map(str::to_owned);
    if receipt.unsigned_txid != TXID
        || receipt.domain_c_key_id != fingerprint(&decode_hex(KEYS[0], 32)?)
    {
        return Err("not_fixed_synthetic_fixture");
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
    if prevouts.len() != 2
        || prevouts[0].value.to_sat() != 120_000
        || prevouts[1].value.to_sat() != 90_000
    {
        return Err("not_fixed_fixture_prevout_amounts");
    }
    // Public scalar 1, corresponding to the known fixture key G.
    let mut scalar = [0u8; 32];
    scalar[31] = 1;
    let secp = Secp256k1::new();
    let secret = SecretKey::from_slice(&scalar).map_err(|_| "fixture_key_failure")?;
    let keypair = Keypair::from_secret_key(&secp, &secret);
    let (key, _) = keypair.x_only_public_key();
    if key.to_string() != KEYS[0] {
        return Err("fixture_key_mismatch");
    }
    let mut operational = vec![0x20];
    operational.extend(key.serialize());
    operational.extend([0xad, 0x20]);
    operational.extend(decode_hex(KEYS[1], 32)?);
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
