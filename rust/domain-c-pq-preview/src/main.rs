//! Experimental public-data verifier. No signing key or signing permit.
#![forbid(unsafe_code)]
#[path = "../../../src/domain_c_receipt.rs"]
mod receipt;

use ml_dsa::{EncodedVerifyingKey, MlDsa65, Signature, VerifyingKey};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Read};

const MAX_ENROLLMENT: usize = 80_000;
const MAX_REQUEST: usize = 120_000;
const PK_BYTES: usize = 1952;
const SIG_BYTES: usize = 3309;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Enrollment {
    wallet_id: String,
    descriptor_sha256: String,
    operational_tapleaf_hash: String,
    domain_c_key_id: String,
    policy_commitment_sha256: String,
    policy_epoch: String,
    quorum: usize,
    reservation_keys: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Approval {
    key_id: String,
    signature_hex: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    receipt: receipt::Receipt,
    approvals: Vec<Approval>,
}

fn decode_hex(value: &str, len: usize) -> Result<Vec<u8>, &'static str> {
    if value.len() != len * 2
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

fn fingerprint(key: &[u8]) -> String {
    Sha256::digest(key)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn bounded_read(reader: impl Read, limit: usize) -> Result<Vec<u8>, &'static str> {
    let mut bytes = Vec::new();
    reader
        .take((limit + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|_| "read_error")?;
    if bytes.len() > limit {
        return Err("size_limit");
    }
    Ok(bytes)
}

fn verify(enrollment: &Enrollment, request: &Request) -> Result<(), &'static str> {
    let r = &request.receipt;
    let message = receipt::encode(r)?;
    if r.wallet_id != enrollment.wallet_id
        || r.descriptor_sha256 != enrollment.descriptor_sha256
        || r.operational_tapleaf_hash != enrollment.operational_tapleaf_hash
        || r.domain_c_key_id != enrollment.domain_c_key_id
        || r.policy_commitment_sha256 != enrollment.policy_commitment_sha256
        || r.policy_epoch != enrollment.policy_epoch
    {
        return Err("enrollment_context_mismatch");
    }
    let key_count = enrollment.reservation_keys.len();
    if !(2..=16).contains(&key_count)
        || !(2..=key_count).contains(&enrollment.quorum)
        || !(enrollment.quorum..=key_count).contains(&request.approvals.len())
    {
        return Err("invalid_quorum");
    }
    let mut keys = HashMap::new();
    for key in &enrollment.reservation_keys {
        let raw = decode_hex(key, PK_BYTES)?;
        let id = fingerprint(&raw);
        let encoded = EncodedVerifyingKey::<MlDsa65>::try_from(raw.as_slice())
            .map_err(|_| "invalid_public_key")?;
        let public = VerifyingKey::<MlDsa65>::decode(&encoded);
        if keys.insert(id, public).is_some() {
            return Err("duplicate_enrollment_key");
        }
    }
    let mut seen = HashSet::new();
    for approval in &request.approvals {
        decode_hex(&approval.key_id, 32)?;
        if !seen.insert(&approval.key_id) {
            return Err("duplicate_approval");
        }
        let key = keys.get(&approval.key_id).ok_or("unknown_approver")?;
        let raw = decode_hex(&approval.signature_hex, SIG_BYTES)?;
        let signature =
            Signature::<MlDsa65>::try_from(raw.as_slice()).map_err(|_| "invalid_signature")?;
        // FIPS 204 pure ML-DSA with empty context, not Verify_internal.
        if !key.verify_with_context(&message, &[], &signature) {
            return Err("invalid_signature");
        }
    }
    Ok(())
}

fn run() -> Result<(), &'static str> {
    // Path selected by trusted test harness; never an operator IPC field.
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("missing_enrollment_path")?;
    if args.next().is_some() {
        return Err("unexpected_arguments");
    }
    let file = File::open(path).map_err(|_| "enrollment_unavailable")?;
    let enrollment: Enrollment =
        serde_json::from_slice(&bounded_read(file, MAX_ENROLLMENT)?)
            .map_err(|_| "invalid_enrollment")?;
    let request: Request = serde_json::from_slice(&bounded_read(io::stdin(), MAX_REQUEST)?)
        .map_err(|_| "invalid_request")?;
    verify(&enrollment, &request)?;
    println!(
        "{{\"pq_quorum_verified\":true,\"authorization_granted\":false,\"signing_enabled\":false}}"
    );
    Ok(())
}

fn main() {
    if let Err(reason) = run() {
        eprintln!("{reason}");
        std::process::exit(1);
    }
}
