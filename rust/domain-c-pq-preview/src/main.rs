//! Experimental public-data verifier. No signing key or signing permit.
#![forbid(unsafe_code)]
#[path = "../../../src/domain_c_boundary.rs"]
mod boundary;
use boundary::receipt;
mod operator;

#[cfg(target_os = "linux")]
mod fixture;

#[cfg(target_os = "linux")]
#[allow(dead_code)] // Shared with the separate provisioning executable.
mod custody_shared;

#[cfg(target_os = "linux")]
mod state;

#[cfg(target_os = "linux")]
mod ipc;

#[cfg(target_os = "linux")]
mod clock;

use ml_dsa::{EncodedVerifyingKey, MlDsa65, Signature, VerifyingKey};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Read};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MAX_ENROLLMENT: usize = 80_000;
const MAX_REQUEST: usize = 160_000;
const MAX_RECEIPT_TTL: u64 = 60_000;
const MAX_EVIDENCE_AGE: u64 = 30_000;
const EVIDENCE_DOMAIN: &[u8] = b"ailee-btc-presign-evidence/v1\0";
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
    policy_key: String,
    chain_key: String,
    runtime_key: String,
    #[serde(default)]
    fixture_cosign: bool,
    #[serde(default)]
    continuity_anchor_id: Option<String>,
    #[serde(default)]
    ipc_client_key: Option<String>,
    #[serde(default)]
    ipc_server_key: Option<String>,
    #[serde(default)]
    custody: Option<CustodyBinding>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CustodyBinding {
    config_path: String,
    directory: String,
    manifest_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Approval {
    key_id: String,
    signature_hex: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Evidence {
    role: String,
    observed_at_ms: u64,
    approval: Approval,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    receipt: receipt::Receipt,
    approvals: Vec<Approval>,
    evidence: Vec<Evidence>,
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

fn clock_ms() -> Result<u64, &'static str> {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| "clock_unavailable")?;
    u64::try_from(elapsed.as_millis()).map_err(|_| "clock_overflow")
}

fn freshness(r: &receipt::Receipt, evidence: &[Evidence], now: u64) -> Result<(), &'static str> {
    let issued: u64 = r.issued_at_ms.parse().map_err(|_| "invalid_time")?;
    let expires: u64 = r.expires_at_ms.parse().map_err(|_| "invalid_time")?;
    if issued > now || now >= expires || expires - issued > MAX_RECEIPT_TTL {
        return Err("receipt_not_current");
    }
    for claim in evidence {
        if claim.observed_at_ms < issued
            || claim.observed_at_ms > now
            || now - claim.observed_at_ms > MAX_EVIDENCE_AGE
        {
            return Err("evidence_not_current");
        }
    }
    Ok(())
}

fn load_key(raw: &[u8]) -> Result<VerifyingKey<MlDsa65>, &'static str> {
    let encoded = EncodedVerifyingKey::<MlDsa65>::try_from(raw)
        .map_err(|_| "invalid_public_key")?;
    Ok(VerifyingKey::<MlDsa65>::decode(&encoded))
}

fn verify_approval(
    key: &VerifyingKey<MlDsa65>,
    approval: &Approval,
    message: &[u8],
) -> Result<(), &'static str> {
    let raw = decode_hex(&approval.signature_hex, SIG_BYTES)?;
    let signature =
        Signature::<MlDsa65>::try_from(raw.as_slice()).map_err(|_| "invalid_signature")?;
    if !key.verify_with_context(message, &[], &signature) {
        return Err("invalid_signature");
    }
    Ok(())
}

fn verify(enrollment: &Enrollment, request: &Request) -> Result<(), &'static str> {
    let r = &request.receipt;
    let message = receipt::encode(r)?;
    let monotonic_start = Instant::now();
    let start = clock_ms()?;
    freshness(r, &request.evidence, start)?;
    if request.evidence.len() != 3 {
        return Err("invalid_evidence_set");
    }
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
        let public = load_key(&raw)?;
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
        verify_approval(key, approval, &message)?;
    }

    let mut role_keys = HashMap::new();
    let mut ids: HashSet<String> = keys.keys().cloned().collect();
    for (role, code, encoded) in [
        ("policy", 1u8, &enrollment.policy_key),
        ("chain", 2u8, &enrollment.chain_key),
        ("runtime", 3u8, &enrollment.runtime_key),
    ] {
        let raw = decode_hex(encoded, PK_BYTES)?;
        let id = fingerprint(&raw);
        if !ids.insert(id.clone()) {
            return Err("overlapping_evidence_key");
        }
        role_keys.insert(role, (code, id, load_key(&raw)?));
    }
    let receipt_hash = Sha256::digest(&message);
    let mut roles = HashSet::new();
    for claim in &request.evidence {
        if !roles.insert(claim.role.as_str()) {
            return Err("duplicate_evidence_role");
        }
        let (code, id, key) = role_keys
            .get(claim.role.as_str())
            .ok_or("unknown_evidence_role")?;
        if claim.approval.key_id != *id {
            return Err("wrong_evidence_key");
        }
        let mut evidence_message = EVIDENCE_DOMAIN.to_vec();
        evidence_message.push(*code);
        evidence_message.extend_from_slice(&receipt_hash);
        evidence_message.extend_from_slice(&claim.observed_at_ms.to_be_bytes());
        verify_approval(key, &claim.approval, &evidence_message)?;
    }
    let end = clock_ms()?;
    let elapsed = u64::try_from(monotonic_start.elapsed().as_millis()).map_err(|_| "clock_overflow")?;
    let wall = end.checked_sub(start).ok_or("clock_rollback")?;
    if wall.abs_diff(elapsed) > 2_000 { return Err("verification_clock_divergence"); }
    freshness(r, &request.evidence, end)?;
    freshness(r, &request.evidence, end.max(start.checked_add(elapsed).ok_or("clock_overflow")?))
}

fn run() -> Result<(), &'static str> {
    // Path selected by trusted test harness; never an operator IPC field.
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("missing_enrollment_path")?;
    if path == "--ipc-key-init" {
        let key_path = args.next().ok_or("missing_ipc_key_path")?;
        if args.next().is_some() { return Err("unexpected_arguments"); }
        #[cfg(target_os = "linux")]
        return ipc::init_key(std::path::Path::new(&key_path));
        #[cfg(not(target_os = "linux"))]
        {
            let _ = key_path;
            return Err("unsupported_ipc_platform");
        }
    }
    if path == "--anchor-init" {
        let directory = args.next().ok_or("missing_anchor_directory")?;
        if args.next().is_some() {
            return Err("unexpected_arguments");
        }
        #[cfg(target_os = "linux")]
        return state::init_anchor(std::path::Path::new(&directory));
        #[cfg(not(target_os = "linux"))]
        {
            let _ = directory;
            return Err("unsupported_state_platform");
        }
    }
    if path == "--inspect" {
        if args.next().is_some() {
            return Err("unexpected_arguments");
        }
        return boundary::run(Some(operator::verify_operator));
    }
    let file = File::open(path).map_err(|_| "enrollment_unavailable")?;
    let enrollment_bytes = bounded_read(file, MAX_ENROLLMENT)?;
    let enrollment: Enrollment =
        serde_json::from_slice(&enrollment_bytes).map_err(|_| "invalid_enrollment")?;
    if let Some(directory) = args.next() {
        let operation = args.next().ok_or("missing_state_operation")?;
        let anchor = args.next();
        let socket = args.next();
        let server_key = args.next();
        if args.next().is_some() {
            return Err("unexpected_arguments");
        }
        #[cfg(target_os = "linux")]
        {
            let op = operation.to_str().ok_or("invalid_operation")?;
            let dir = std::path::Path::new(&directory);
            let anchor_dir = anchor.as_deref().map(std::path::Path::new);
            if op == "ipc-once" {
                return ipc::serve_once(
                    dir,
                    anchor_dir.ok_or("ipc_requires_anchor")?,
                    std::path::Path::new(socket.as_deref().ok_or("missing_socket_path")?),
                    std::path::Path::new(server_key.as_deref().ok_or("missing_ipc_server_key")?),
                    &enrollment,
                    &enrollment_bytes,
                );
            }
            if socket.is_some() || server_key.is_some() {
                return Err("unexpected_socket_argument");
            }
            if enrollment.ipc_client_key.is_some() && !matches!(op, "provision" | "contain") {
                return Err("ipc_enrollment_requires_authenticated_transport");
            }
            let input = if matches!(op, "consume" | "fixture_cosign") {
                bounded_read(io::stdin(), 400_000)?
            } else {
                Vec::new()
            };
            return state::run(
                dir, op, &enrollment, &enrollment_bytes, anchor_dir, &input,
                &mut io::stdout().lock(),
            );
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (directory, operation, anchor, socket, server_key);
            return Err("unsupported_state_platform");
        }
    }
    if enrollment.continuity_anchor_id.is_some() || enrollment.fixture_cosign || enrollment.ipc_client_key.is_some() || enrollment.ipc_server_key.is_some() || enrollment.custody.is_some() {
        return Err("stateful_enrollment_requires_state");
    }
    let request: Request = serde_json::from_slice(&bounded_read(io::stdin(), MAX_REQUEST)?)
        .map_err(|_| "invalid_request")?;
    verify(&enrollment, &request)?;
    println!(
        "{{\"pq_quorum_verified\":true,\"evidence_verified\":true,\"authorization_granted\":false,\"signing_enabled\":false}}"
    );
    Ok(())
}

fn main() {
    if let Err(reason) = run() {
        eprintln!("{reason}");
        std::process::exit(1);
    }
}
