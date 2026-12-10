//! Linux-only durable authorization research state. No Bitcoin signing.
use super::{bounded_read, clock, fingerprint, freshness, verify, Enrollment, Request};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;

#[path = "continuity.rs"]
mod continuity;
pub(super) use continuity::init_anchor;

const MAX_STATE_BYTES: usize = 2_097_152;
const MAX_CHALLENGES: usize = 4096;
const CHALLENGE_TTL_MS: u64 = 60_000;
const LOCK: &str = "boundary.lock";
const STATE: &str = "state.json";
const PENDING: &str = "state.pending";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Challenge {
    issued: u64,
    expires: u64,
    issued_boot_ms: u64,
    expires_boot_ms: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Consumption {
    challenge: String,
    receipt_digest: String,
    evaluated: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    version: u8,
    enrollment_digest: String,
    sequence: u64,
    high_water: u64,
    clock_origin: clock::Sample,
    clock_latest: clock::Sample,
    contained: bool,
    challenges: BTreeMap<String, Challenge>,
    consumed: BTreeMap<String, Consumption>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    state: State,
    checksum: String,
}

fn digest(state: &State) -> Result<String, &'static str> {
    let bytes = serde_json::to_vec(state).map_err(|_| "state_encoding_failure")?;
    let mut domain = b"ailee-domain-c-local-state/v1\0".to_vec();
    domain.extend(bytes);
    Ok(fingerprint(&domain))
}

fn private_directory(path: &Path) -> Result<u32, &'static str> {
    let m = fs::symlink_metadata(path).map_err(|_| "state_directory_unavailable")?;
    if !m.is_dir() || m.mode() & 0o077 != 0 {
        return Err("insecure_state_directory");
    }
    Ok(m.uid())
}

fn private_file(path: &Path, uid: u32) -> Result<(), &'static str> {
    let m = fs::symlink_metadata(path).map_err(|_| "state_file_unavailable")?;
    if !m.is_file() || m.mode() & 0o077 != 0 || m.uid() != uid || m.nlink() != 1 {
        return Err("insecure_state_file");
    }
    Ok(())
}

fn absent(path: &Path) -> Result<bool, &'static str> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(false),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(true),
        Err(_) => Err("state_path_unavailable"),
    }
}

fn sync_directory(dir: &Path) -> Result<(), &'static str> {
    File::open(dir)
        .and_then(|f| f.sync_all())
        .map_err(|_| "directory_sync_failure")
}

fn create_private(path: &Path) -> Result<File, &'static str> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .map_err(|_| "state_create_failure")
}

fn write_state(
    dir: &Path,
    state: State,
    anchor: &mut Option<continuity::Session>,
) -> Result<(), &'static str> {
    let next = anchor.as_ref().map(|a| a.next(&state)).transpose()?;
    let checksum = digest(&state)?;
    let bytes = serde_json::to_vec(&Envelope { state, checksum })
        .map_err(|_| "state_encoding_failure")?;
    if bytes.len() > MAX_STATE_BYTES {
        return Err("state_capacity_exceeded");
    }
    let pending = dir.join(PENDING);
    let mut file = create_private(&pending)?;
    file.write_all(&bytes)
        .and_then(|_| file.sync_all())
        .map_err(|_| "state_write_failure")?;
    drop(file);
    fs::rename(&pending, dir.join(STATE)).map_err(|_| "state_rename_failure")?;
    sync_directory(dir)?;
    if let (Some(anchor), Some(next)) = (anchor, next) {
        anchor.commit(next)?;
    }
    Ok(())
}

fn validate(state: &State, pins: &str) -> Result<(), &'static str> {
    if state.version != 2
        || state.enrollment_digest != pins
        || state.high_water == 0
        || state.challenges.len() > MAX_CHALLENGES
        || state.consumed.len() > state.challenges.len()
    {
        return Err("invalid_state_or_pins");
    }
    clock::progress(&state.clock_origin, &state.clock_latest)?;
    if state.high_water != state.clock_latest.wall_ms { return Err("clock_watermark_mismatch"); }
    let mut used = HashSet::new();
    for (challenge, record) in &state.challenges {
        super::decode_hex(challenge, 32)?;
        if record.issued == 0
            || record.issued > state.high_water
            || record.issued.checked_add(CHALLENGE_TTL_MS) != Some(record.expires)
            || record.issued_boot_ms < state.clock_origin.boot_ms
            || record.issued_boot_ms > state.clock_latest.boot_ms
            || record.issued_boot_ms.checked_add(CHALLENGE_TTL_MS) != Some(record.expires_boot_ms)
        {
            return Err("invalid_challenge_state");
        }
    }
    for (nonce, record) in &state.consumed {
        let parsed: u64 = nonce.parse().map_err(|_| "invalid_nonce_state")?;
        let challenge = state
            .challenges
            .get(&record.challenge)
            .ok_or("missing_consumed_challenge")?;
        super::decode_hex(&record.receipt_digest, 32)?;
        if parsed == 0
            || parsed.to_string() != *nonce
            || !used.insert(&record.challenge)
            || record.evaluated < challenge.issued
            || record.evaluated >= challenge.expires
            || record.evaluated > state.high_water
        {
            return Err("invalid_consumption_state");
        }
    }
    Ok(())
}

fn read_state(dir: &Path, uid: u32, pins: &str) -> Result<State, &'static str> {
    if !absent(&dir.join(PENDING))? {
        // Ambiguous interrupted write: stop, never silently delete pending state.
        return Err("interrupted_state_write");
    }
    let path = dir.join(STATE);
    private_file(&path, uid)?;
    let file = File::open(path).map_err(|_| "state_unavailable")?;
    let bytes = bounded_read(file, MAX_STATE_BYTES)?;
    let envelope: Envelope =
        serde_json::from_slice(&bytes).map_err(|_| "invalid_state_encoding")?;
    // Exact re-encoding rejects duplicate map keys and noncanonical state bytes.
    if serde_json::to_vec(&envelope).map_err(|_| "state_encoding_failure")? != bytes
        || digest(&envelope.state)? != envelope.checksum
    {
        return Err("state_integrity_failure");
    }
    validate(&envelope.state, pins)?;
    Ok(envelope.state)
}

fn current(state: &State) -> Result<clock::Sample, &'static str> {
    if state.contained { return Err("contained"); }
    let now = clock::sample()?;
    clock::progress(&state.clock_origin, &now)?;
    clock::progress(&state.clock_latest, &now)?;
    Ok(now)
}

fn temporal_freshness(state: &State, request: &Request, now: &clock::Sample) -> Result<(), &'static str> {
    freshness(&request.receipt, &request.evidence, now.wall_ms)?;
    freshness(&request.receipt, &request.evidence, clock::effective_now(&state.clock_origin, now)?)
}

fn advance(state: &mut State) -> Result<(), &'static str> {
    state.sequence = state.sequence.checked_add(1).ok_or("sequence_exhausted")?;
    Ok(())
}

fn challenge_hex() -> Result<String, &'static str> {
    // Linux kernel CSPRNG. No deterministic fallback or caller challenge.
    let mut bytes = [0u8; 32];
    File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .map_err(|_| "challenge_randomness_unavailable")?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

pub(super) fn run(
    dir: &Path,
    operation: &str,
    enrollment: &Enrollment,
    enrollment_bytes: &[u8],
    anchor_dir: Option<&Path>,
    input: &[u8],
    output: &mut dyn Write,
) -> Result<(), &'static str> {
    let uid = private_directory(dir)?;
    let pins = fingerprint(enrollment_bytes);
    if enrollment.fixture_cosign && enrollment.ipc_client_key.is_none() {
        return Err("fixture_requires_authenticated_ipc");
    }
    if enrollment.ipc_client_key.is_some() {
        super::ipc::client_key(enrollment)?;
        if enrollment.continuity_anchor_id.is_none() {
            return Err("ipc_requires_anchor");
        }
    }
    if enrollment.fixture_cosign && enrollment.continuity_anchor_id.is_none() {
        return Err("fixture_requires_continuity_anchor");
    }
    let mut anchor = match (&enrollment.continuity_anchor_id, anchor_dir) {
        (Some(id), Some(path)) => Some(continuity::Session::open(path, dir, id)?),
        (None, None) => None,
        _ => return Err("continuity_anchor_required_or_unexpected"),
    };
    let lock_path = dir.join(LOCK);
    if operation == "provision" {
        // Administrative operation, not an operator RPC. Never auto-provision.
        if !absent(&dir.join(STATE))? || !absent(&dir.join(PENDING))? {
            return Err("state_already_exists");
        }
        if let Some(a) = &anchor {
            a.require_unbound()?;
        }
        let lock = create_private(&lock_path)?;
        lock.try_lock().map_err(|_| "state_lock_unavailable")?;
        lock.sync_all().map_err(|_| "lock_sync_failure")?;
        sync_directory(dir)?;
        let now = clock::sample()?;
        write_state(
            dir,
            State {
                version: 2,
                enrollment_digest: pins,
                sequence: 0,
                high_water: now.wall_ms,
                clock_origin: now.clone(),
                clock_latest: now,
                contained: false,
                challenges: BTreeMap::new(),
                consumed: BTreeMap::new(),
            },
            &mut anchor,
        )?;
        writeln!(output, "{{\"provisioned\":true,\"signing_enabled\":false}}").map_err(|_| "release_write_failure")?;
        output.flush().map_err(|_| "release_flush_failure")?;
        return Ok(());
    }

    private_file(&lock_path, uid)?;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|_| "state_lock_unavailable")?;
    // A permanent separate lock inode serializes all read/modify/replace work.
    // Contention returns no successful result; no automatic retry.
    lock.try_lock().map_err(|_| "state_busy")?;
    let mut state = read_state(dir, uid, &pins)?;
    if let Some(a) = &anchor {
        a.require_match(&state)?;
    }
    match operation {
        "contain" => {
            if !state.contained {
                state.contained = true;
                advance(&mut state)?;
                write_state(dir, state, &mut anchor)?;
            }
            writeln!(output, "{{\"contained\":true,\"signing_enabled\":false}}").map_err(|_| "release_write_failure")?;
        }
        "challenge" => {
            let now = current(&state)?;
            if state.challenges.len() >= MAX_CHALLENGES {
                return Err("challenge_capacity_exceeded");
            }
            let challenge = challenge_hex()?;
            let expires = now.wall_ms.checked_add(CHALLENGE_TTL_MS).ok_or("clock_overflow")?;
            let expires_boot_ms = now.boot_ms.checked_add(CHALLENGE_TTL_MS).ok_or("clock_overflow")?;
            if state.challenges.contains_key(&challenge) {
                return Err("challenge_collision");
            }
            state.challenges.insert(
                challenge.clone(),
                Challenge {
                    issued: now.wall_ms,
                    expires,
                    issued_boot_ms: now.boot_ms,
                    expires_boot_ms,
                },
            );
            state.high_water = now.wall_ms;
            state.clock_latest = now.clone();
            let origin = state.clock_origin.clone();
            advance(&mut state)?;
            write_state(dir, state, &mut anchor)?;
            let release = clock::sample()?;
            clock::progress(&now, &release)?;
            clock::progress(&origin, &release)?;
            clock::challenge_current(&release, expires, expires_boot_ms)?;
            writeln!(output, "{{\"challenge\":\"{challenge}\",\"signing_enabled\":false}}").map_err(|_| "release_write_failure")?;
        }
        "consume" | "fixture_cosign" => {
            if input.len() > if operation == "fixture_cosign" { 400_000 } else { super::MAX_REQUEST } {
                return Err("request_too_large");
            }
            let (request, psbt_hex) = if operation == "fixture_cosign" {
                if !enrollment.fixture_cosign {
                    return Err("fixture_cosign_not_enrolled");
                }
                let candidate: super::fixture::FixtureRequest =
                    serde_json::from_slice(input)
                        .map_err(|_| "invalid_fixture_request")?;
                (candidate.authorization, Some(candidate.psbt_hex))
            } else {
                if enrollment.fixture_cosign {
                    return Err("fixture_requires_integrated_path");
                }
                let request: Request =
                    serde_json::from_slice(input)
                        .map_err(|_| "invalid_request")?;
                (request, None)
            };
            let now = current(&state)?;
            let r = &request.receipt;
            let message = super::receipt::encode(r)?;
            if state.consumed.contains_key(&r.reservation_nonce) {
                return Err("nonce_consumed");
            }
            if state.consumed.values().any(|c| c.challenge == r.domain_c_challenge) {
                return Err("challenge_consumed");
            }
            let challenge = state
                .challenges
                .get(&r.domain_c_challenge)
                .ok_or("unknown_challenge")?;
            let issued: u64 = r.issued_at_ms.parse().map_err(|_| "invalid_time")?;
            if issued < challenge.issued || issued > now.wall_ms { return Err("challenge_not_current"); }
            clock::challenge_current(&now, challenge.expires, challenge.expires_boot_ms)?;
            temporal_freshness(&state, &request, &now)?;
            verify(enrollment, &request)?;
            // Only the fixed synthetic fixture can produce co-signature bytes.
            // Keep them private until durable consumption and final freshness.
            let signed_psbt = psbt_hex
                .as_deref()
                .map(|hex| super::fixture::cosign(hex, r))
                .transpose()?;
            let end = current(&state)?;
            clock::progress(&now, &end)?;
            clock::challenge_current(&end, challenge.expires, challenge.expires_boot_ms)?;
            temporal_freshness(&state, &request, &end)?;
            let challenge_expiry = challenge.expires;
            let challenge_boot_expiry = challenge.expires_boot_ms;
            let origin = state.clock_origin.clone();
            state.consumed.insert(
                r.reservation_nonce.clone(),
                Consumption {
                    challenge: r.domain_c_challenge.clone(),
                    receipt_digest: fingerprint(&message),
                    evaluated: end.wall_ms,
                },
            );
            state.high_water = end.wall_ms;
            state.clock_latest = end.clone();
            advance(&mut state)?;
            write_state(dir, state, &mut anchor)?;
            let release = clock::sample()?;
            clock::progress(&end, &release)?;
            clock::challenge_current(&release, challenge_expiry, challenge_boot_expiry)?;
            freshness(r, &request.evidence, release.wall_ms)?;
            freshness(r, &request.evidence, clock::effective_now(&origin, &release)?)?;
            if let Some(signed) = signed_psbt {
                // The lock is still held. A write failure never refunds the nonce.
                let response = serde_json::json!({
                    "fixture_only": true,
                    "consumed": true,
                    "authorization_granted": false,
                    "signing_enabled": false,
                    "fixture_signature_released": true,
                    "signed_psbt_hex": signed,
                });
                writeln!(output, "{response}").map_err(|_| "release_write_failure")?;
            } else {
                writeln!(output, "{{\"consumed\":true,\"authorization_granted\":false,\"signing_enabled\":false}}").map_err(|_| "release_write_failure")?;
            }
        }
        _ => return Err("unsupported_state_operation"),
    }
    output.flush().map_err(|_| "release_flush_failure")?;
    Ok(())
}
