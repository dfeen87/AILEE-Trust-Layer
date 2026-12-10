//! Separately stored, pinned continuity reference; not a remote trusted service.
//! Detects rollback of either store while the other remains current.
use super::{
    absent, bounded_read, challenge_hex, create_private, digest, fingerprint, private_directory,
    private_file, sync_directory, State,
};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

const LOCK: &str = "continuity.lock";
const CHECKPOINT: &str = "checkpoint.json";
const PENDING: &str = "checkpoint.pending";
const MAX_CHECKPOINT: usize = 4096;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Checkpoint {
    enrollment_digest: String,
    sequence: u64,
    state_digest: String,
    previous_state_digest: Option<String>,
    high_water: u64,
    clock_latest: super::super::clock::Sample,
    contained: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema: u8,
    anchor_id: String,
    checkpoint: Option<Checkpoint>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    record: Record,
    checksum: String,
}

fn checksum(record: &Record) -> Result<String, &'static str> {
    let mut bytes = b"ailee-domain-c-continuity/v1\0".to_vec();
    bytes.extend(serde_json::to_vec(record).map_err(|_| "anchor_encoding_failure")?);
    Ok(fingerprint(&bytes))
}

fn validate(record: &Record) -> Result<(), &'static str> {
    if record.schema != 1 {
        return Err("unsupported_anchor_schema");
    }
    super::super::decode_hex(&record.anchor_id, 32)?;
    if let Some(c) = &record.checkpoint {
        super::super::decode_hex(&c.enrollment_digest, 32)?;
        super::super::decode_hex(&c.state_digest, 32)?;
        c.clock_latest.validate()?;
        if c.high_water == 0 || c.high_water != c.clock_latest.wall_ms || (c.sequence == 0) != c.previous_state_digest.is_none() {
            return Err("invalid_checkpoint");
        }
        if let Some(previous) = &c.previous_state_digest {
            super::super::decode_hex(previous, 32)?;
        }
    }
    Ok(())
}

fn persist(dir: &Path, record: Record) -> Result<(), &'static str> {
    validate(&record)?;
    let checksum = checksum(&record)?;
    let bytes = serde_json::to_vec(&Envelope { record, checksum })
        .map_err(|_| "anchor_encoding_failure")?;
    if bytes.len() > MAX_CHECKPOINT {
        return Err("anchor_size_limit");
    }
    let pending = dir.join(PENDING);
    let mut file = create_private(&pending)?;
    file.write_all(&bytes)
        .and_then(|_| file.sync_all())
        .map_err(|_| "anchor_write_failure")?;
    drop(file);
    fs::rename(&pending, dir.join(CHECKPOINT)).map_err(|_| "anchor_rename_failure")?;
    sync_directory(dir)
}

fn read(dir: &Path, uid: u32) -> Result<Record, &'static str> {
    if !absent(&dir.join(PENDING))? {
        return Err("interrupted_anchor_update");
    }
    let path = dir.join(CHECKPOINT);
    private_file(&path, uid)?;
    let file = File::open(path).map_err(|_| "anchor_unavailable")?;
    let bytes = bounded_read(file, MAX_CHECKPOINT)?;
    let envelope: Envelope =
        serde_json::from_slice(&bytes).map_err(|_| "invalid_anchor_encoding")?;
    if serde_json::to_vec(&envelope).map_err(|_| "anchor_encoding_failure")? != bytes
        || checksum(&envelope.record)? != envelope.checksum
    {
        return Err("anchor_integrity_failure");
    }
    validate(&envelope.record)?;
    Ok(envelope.record)
}

pub(crate) fn init_anchor(dir: &Path) -> Result<(), &'static str> {
    if !dir.is_absolute() {
        return Err("absolute_anchor_path_required");
    }
    private_directory(dir)?;
    if !absent(&dir.join(CHECKPOINT))? || !absent(&dir.join(PENDING))? {
        return Err("anchor_already_exists");
    }
    let lock = create_private(&dir.join(LOCK))?;
    lock.try_lock().map_err(|_| "anchor_busy")?;
    lock.sync_all().map_err(|_| "anchor_lock_sync_failure")?;
    sync_directory(dir)?;
    let anchor_id = challenge_hex()?;
    persist(
        dir,
        Record {
            schema: 1,
            anchor_id: anchor_id.clone(),
            checkpoint: None,
        },
    )?;
    println!("{{\"anchor_id\":\"{anchor_id}\",\"signing_enabled\":false}}");
    Ok(())
}

pub(super) struct Session {
    dir: PathBuf,
    record: Record,
    // Keep the permanent independent lock through state mutation and release.
    _lock: File,
}

impl Session {
    pub(super) fn open(path: &Path, state_dir: &Path, id: &str) -> Result<Self, &'static str> {
        super::super::decode_hex(id, 32)?;
        if !path.is_absolute() || !state_dir.is_absolute() {
            return Err("absolute_continuity_paths_required");
        }
        let uid = private_directory(path)?;
        let anchor = fs::canonicalize(path).map_err(|_| "anchor_path_unavailable")?;
        let state = fs::canonicalize(state_dir).map_err(|_| "state_path_unavailable")?;
        if anchor.starts_with(&state) || state.starts_with(&anchor) {
            return Err("anchor_and_state_must_be_separate");
        }
        let lock_path = anchor.join(LOCK);
        private_file(&lock_path, uid)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .open(lock_path)
            .map_err(|_| "anchor_lock_unavailable")?;
        lock.try_lock().map_err(|_| "anchor_busy")?;
        let record = read(&anchor, uid)?;
        if record.anchor_id != id {
            return Err("anchor_identity_mismatch");
        }
        Ok(Self {
            dir: anchor,
            record,
            _lock: lock,
        })
    }

    pub(super) fn verify_durable(&self, state: &State) -> Result<(), &'static str> {
        let uid = private_directory(&self.dir)?;
        let durable = read(&self.dir, uid)?;
        if checksum(&durable)? != checksum(&self.record)? {
            return Err("anchor_readback_mismatch");
        }
        self.require_match(state)
    }

    pub(super) fn require_unbound(&self) -> Result<(), &'static str> {
        if self.record.checkpoint.is_some() {
            return Err("anchor_already_bound");
        }
        Ok(())
    }

    pub(super) fn require_match(&self, state: &State) -> Result<(), &'static str> {
        let c = self.record.checkpoint.as_ref().ok_or("anchor_unbound")?;
        if c.enrollment_digest != state.enrollment_digest
            || c.sequence != state.sequence
            || c.state_digest != digest(state)?
            || c.high_water != state.high_water
            || c.clock_latest != state.clock_latest
            || c.contained != state.contained
        {
            return Err("continuity_mismatch");
        }
        Ok(())
    }

    pub(super) fn next(&self, state: &State) -> Result<Checkpoint, &'static str> {
        let previous_state_digest = match &self.record.checkpoint {
            None => {
                if state.sequence != 0 || state.contained {
                    return Err("invalid_initial_checkpoint");
                }
                None
            }
            Some(c) => {
                if c.enrollment_digest != state.enrollment_digest
                    || c.sequence.checked_add(1) != Some(state.sequence)
                    || state.high_water < c.high_water
                    || (c.contained && !state.contained)
                {
                    return Err("nonmonotonic_checkpoint");
                }
                super::super::clock::progress(&c.clock_latest, &state.clock_latest)?;
                Some(c.state_digest.clone())
            }
        };
        Ok(Checkpoint {
            enrollment_digest: state.enrollment_digest.clone(),
            sequence: state.sequence,
            state_digest: digest(state)?,
            previous_state_digest,
            high_water: state.high_water,
            clock_latest: state.clock_latest.clone(),
            contained: state.contained,
        })
    }

    pub(super) fn commit(&mut self, checkpoint: Checkpoint) -> Result<(), &'static str> {
        persist(
            &self.dir,
            Record {
                schema: 1,
                anchor_id: self.record.anchor_id.clone(),
                checkpoint: Some(checkpoint.clone()),
            },
        )?;
        self.record.checkpoint = Some(checkpoint);
        Ok(())
    }
}
