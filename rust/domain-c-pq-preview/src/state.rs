//! Linux-only durable authorization research state; synthetic fixture release only.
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

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Challenge {
    issued: u64,
    expires: u64,
    issued_boot_ms: u64,
    expires_boot_ms: u64,
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Consumption {
    challenge: String,
    receipt_digest: String,
    evaluated: u64,
    evaluated_boot_ms: u64,
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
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

#[derive(Serialize, Deserialize, PartialEq, Eq)]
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
    validate(&state, &state.enrollment_digest)?;
    let uid = private_directory(dir)?;
    if state.sequence == 0 {
        if !absent(&dir.join(STATE))? || state.contained {
            return Err("invalid_initial_state");
        }
    } else {
        let previous = read_state(dir, uid, &state.enrollment_digest)?;
        if let Some(a) = anchor.as_ref() {
            a.require_match(&previous)?;
        }
        validate_transition(&previous, &state)?;
    }
    let next = anchor.as_ref().map(|a| a.next(&state)).transpose()?;
    let checksum = digest(&state)?;
    let expected_digest = checksum.clone();
    let pins = state.enrollment_digest.clone();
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
    if let (Some(anchor), Some(next)) = (anchor.as_mut(), next) {
        anchor.commit(next)?;
    }
    let durable = read_state(dir, uid, &pins)?;
    if digest(&durable)? != expected_digest {
        return Err("state_readback_mismatch");
    }
    if let Some(a) = anchor.as_ref() {
        a.verify_durable(&durable)?;
    }
    Ok(())
}

fn validate(state: &State, pins: &str) -> Result<(), &'static str> {
    if state.version != 3
        || state.enrollment_digest != pins
        || state.high_water == 0
        || state.challenges.len() > MAX_CHALLENGES
        || state.consumed.len() > state.challenges.len()
    {
        return Err("invalid_state_or_pins");
    }
    clock::progress(&state.clock_origin, &state.clock_latest)?;
    if state.high_water != state.clock_latest.wall_ms { return Err("clock_watermark_mismatch"); }
    let expected_sequence = u64::try_from(state.challenges.len() + state.consumed.len())
        .map_err(|_| "sequence_overflow")? + u64::from(state.contained);
    if state.sequence != expected_sequence {
        return Err("state_sequence_cardinality_mismatch");
    }
    let mut used = HashSet::new();
    for (challenge, record) in &state.challenges {
        super::decode_hex(challenge, 32)?;
        if record.issued < state.clock_origin.wall_ms
            || record.issued > state.high_water
            || record.issued.checked_add(CHALLENGE_TTL_MS) != Some(record.expires)
            || record.issued_boot_ms < state.clock_origin.boot_ms
            || record.issued_boot_ms > state.clock_latest.boot_ms
            || record.issued_boot_ms.checked_add(CHALLENGE_TTL_MS) != Some(record.expires_boot_ms)
        {
            return Err("invalid_challenge_state");
        }
        let issued = clock::Sample {
            boot_id: state.clock_origin.boot_id.clone(),
            boot_ms: record.issued_boot_ms,
            wall_ms: record.issued,
        };
        clock::progress(&state.clock_origin, &issued)?;
        clock::progress(&issued, &state.clock_latest)?;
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
            || record.evaluated_boot_ms < challenge.issued_boot_ms
            || record.evaluated_boot_ms >= challenge.expires_boot_ms
            || record.evaluated_boot_ms > state.clock_latest.boot_ms
        {
            return Err("invalid_consumption_state");
        }
        let evaluated = clock::Sample {
            boot_id: state.clock_origin.boot_id.clone(),
            boot_ms: record.evaluated_boot_ms,
            wall_ms: record.evaluated,
        };
        clock::progress(&state.clock_origin, &evaluated)?;
        clock::progress(&evaluated, &state.clock_latest)?;
    }
    Ok(())
}

// Exactly one new challenge, one new consumption, or one-way containment.
fn validate_transition(old: &State, new: &State) -> Result<(), &'static str> {
    if old.contained || old.version != new.version
        || old.enrollment_digest != new.enrollment_digest
        || old.clock_origin != new.clock_origin
        || old.sequence.checked_add(1) != Some(new.sequence)
        || old.challenges.iter().any(|(k, v)| new.challenges.get(k) != Some(v))
        || old.consumed.iter().any(|(k, v)| new.consumed.get(k) != Some(v))
    {
        return Err("invalid_state_transition");
    }
    clock::progress(&old.clock_latest, &new.clock_latest)?;
    let delta = (
        new.challenges.len() - old.challenges.len(),
        new.consumed.len() - old.consumed.len(),
        new.contained,
    );
    match delta {
        (1, 0, false) => {
            let added = new.challenges.iter().find(|(k, _)| !old.challenges.contains_key(*k))
                .map(|(_, v)| v).ok_or("missing_new_challenge")?;
            if added.issued != new.high_water || added.issued_boot_ms != new.clock_latest.boot_ms {
                return Err("challenge_transition_time_mismatch");
            }
        }
        (0, 1, false) => {
            let added = new.consumed.iter().find(|(k, _)| !old.consumed.contains_key(*k))
                .map(|(_, v)| v).ok_or("missing_new_consumption")?;
            if added.evaluated != new.high_water || added.evaluated_boot_ms != new.clock_latest.boot_ms
                || !old.challenges.contains_key(&added.challenge) {
                return Err("consumption_transition_time_mismatch");
            }
        }
        (0, 0, true) if old.clock_latest == new.clock_latest => {}
        _ => return Err("invalid_transition_cardinality"),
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
    if enrollment.fixture_cosign != enrollment.custody.is_some() {
        return Err("fixture_requires_custody_binding");
    }
    if enrollment.fixture_cosign && enrollment.ipc_client_key.is_none() {
        return Err("fixture_requires_authenticated_ipc");
    }
    if enrollment.ipc_client_key.is_some() || enrollment.ipc_server_key.is_some() {
        super::ipc::client_key(enrollment)?;
        super::ipc::server_pin(enrollment)?;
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
        let _custody = if enrollment.fixture_cosign { Some(super::fixture::enrolled(enrollment)?) } else { None };
        let lock = create_private(&lock_path)?;
        lock.try_lock().map_err(|_| "state_lock_unavailable")?;
        lock.sync_all().map_err(|_| "lock_sync_failure")?;
        sync_directory(dir)?;
        let now = clock::sample()?;
        write_state(
            dir,
            State {
                version: 3,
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
            let custody = if psbt_hex.is_some() { Some(super::fixture::enrolled(enrollment)?) } else { None };
            let signed_psbt = match (psbt_hex.as_deref(), custody.as_ref()) {
                (Some(hex), Some(session)) => Some(super::fixture::cosign(hex, r, session)?),
                (None, None) => None,
                _ => return Err("missing_custody_session"),
            };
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
                    evaluated_boot_ms: end.boot_ms,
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
            // Keep custody locked through authenticated response delivery.
            output.flush().map_err(|_| "release_flush_failure")?;
            drop(custody);
        }
        _ => return Err("unsupported_state_operation"),
    }
    output.flush().map_err(|_| "release_flush_failure")?;
    Ok(())
}


#[cfg(test)]
mod transition_tests {
    use super::*;

    fn base() -> State {
        let mark = clock::Sample {
            boot_id: "12345678-1234-1234-1234-123456789abc".into(),
            boot_ms: 10_000,
            wall_ms: 100_000,
        };
        State {
            version: 3, enrollment_digest: "11".repeat(32), sequence: 0,
            high_water: mark.wall_ms, clock_origin: mark.clone(), clock_latest: mark,
            contained: false, challenges: BTreeMap::new(), consumed: BTreeMap::new(),
        }
    }

    fn copy(s: &State) -> State {
        serde_json::from_slice(&serde_json::to_vec(s).unwrap()).unwrap()
    }

    #[test]
    fn append_only_transitions() {
        let a = base();
        let mut b = copy(&a);
        let id = "22".repeat(32);
        b.challenges.insert(id.clone(), Challenge {
            issued: 100_000, expires: 160_000,
            issued_boot_ms: 10_000, expires_boot_ms: 70_000,
        });
        b.sequence = 1;
        assert!(validate(&b, &b.enrollment_digest).is_ok());
        assert!(validate_transition(&a, &b).is_ok());
        let mut c = copy(&b);
        c.sequence = 2;
        c.consumed.insert("1".into(), Consumption {
            challenge: id.clone(), receipt_digest: "33".repeat(32),
            evaluated: 100_000, evaluated_boot_ms: 10_000,
        });
        assert!(validate(&c, &c.enrollment_digest).is_ok());
        assert!(validate_transition(&b, &c).is_ok());
        let mut rewritten = copy(&c);
        rewritten.sequence = 3;
        rewritten.consumed.get_mut("1").unwrap().receipt_digest = "44".repeat(32);
        assert!(validate_transition(&c, &rewritten).is_err());
        let mut deleted = copy(&c);
        deleted.sequence = 3;
        deleted.consumed.clear();
        assert!(validate_transition(&c, &deleted).is_err());
        let mut contained = copy(&c);
        contained.sequence = 3;
        contained.contained = true;
        assert!(validate_transition(&c, &contained).is_ok());
        let mut reopened = copy(&contained);
        reopened.sequence = 4;
        reopened.contained = false;
        assert!(validate_transition(&contained, &reopened).is_err());
        let mut bad_time = copy(&c);
        bad_time.consumed.get_mut("1").unwrap().evaluated_boot_ms = 70_000;
        assert!(validate(&bad_time, &bad_time.enrollment_digest).is_err());
    }
}
