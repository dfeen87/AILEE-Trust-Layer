//! Local Linux temporal consistency, not authenticated UTC.
use serde::{Deserialize, Serialize};
use std::fs;
use std::time::Instant;

const MAX_SKEW_MS: u64 = 2_000;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Sample {
    pub(super) boot_id: String,
    pub(super) boot_ms: u64,
    pub(super) wall_ms: u64,
}

fn uptime(text: &str) -> Result<u64, &'static str> {
    let first = text.split_whitespace().next().ok_or("invalid_uptime")?;
    let (sec, frac) = first.split_once('.').ok_or("invalid_uptime")?;
    if sec.is_empty() || !sec.bytes().all(|b| b.is_ascii_digit())
        || frac.len() != 2 || !frac.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid_uptime");
    }
    let sec: u64 = sec.parse().map_err(|_| "invalid_uptime")?;
    let frac: u64 = frac.parse().map_err(|_| "invalid_uptime")?;
    sec.checked_mul(1000).and_then(|n| n.checked_add(frac * 10))
        .ok_or("uptime_overflow")
}

impl Sample {
    pub(super) fn validate(&self) -> Result<(), &'static str> {
        let id = self.boot_id.as_bytes();
        if id.len() != 36 || !id.iter().enumerate().all(|(i,b)| {
            if matches!(i, 8 | 13 | 18 | 23) { *b == b'-' }
            else { b.is_ascii_digit() || (b'a'..=b'f').contains(b) }
        }) || self.wall_ms == 0 {
            return Err("invalid_clock_sample");
        }
        Ok(())
    }
}

pub(super) fn sample() -> Result<Sample, &'static str> {
    let start = Instant::now();
    let id = fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .map_err(|_| "boot_identity_unavailable")?;
    let up = fs::read_to_string("/proc/uptime").map_err(|_| "uptime_unavailable")?;
    let wall_ms = super::clock_ms()?;
    if start.elapsed().as_millis() > 100 { return Err("clock_sample_uncertain"); }
    let mark = Sample { boot_id: id.trim().to_owned(), boot_ms: uptime(&up)?, wall_ms };
    mark.validate()?;
    Ok(mark)
}

pub(super) fn progress(previous: &Sample, now: &Sample) -> Result<(), &'static str> {
    previous.validate()?;
    now.validate()?;
    if previous.boot_id != now.boot_id { return Err("boot_identity_changed"); }
    let wall = now.wall_ms.checked_sub(previous.wall_ms).ok_or("clock_rollback")?;
    let boot = now.boot_ms.checked_sub(previous.boot_ms).ok_or("boot_clock_rollback")?;
    if wall.abs_diff(boot) > MAX_SKEW_MS { return Err("clock_divergence"); }
    Ok(())
}

pub(super) fn effective_now(origin: &Sample, now: &Sample) -> Result<u64, &'static str> {
    progress(origin, now)?;
    let projected = origin.wall_ms.checked_add(now.boot_ms - origin.boot_ms)
        .ok_or("clock_overflow")?;
    Ok(now.wall_ms.max(projected))
}

pub(super) fn challenge_current(now: &Sample, wall: u64, boot: u64) -> Result<(), &'static str> {
    if now.wall_ms >= wall || now.boot_ms >= boot { return Err("challenge_not_current"); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn mark(wall_ms: u64, boot_ms: u64) -> Sample {
        Sample { boot_id: "12345678-1234-1234-1234-123456789abc".into(), boot_ms, wall_ms }
    }
    #[test]
    fn exact_uptime() {
        assert_eq!(uptime("123.45 0.00\n"), Ok(123_450));
        for invalid in ["", "1", "1.2", "1.234", "-1.00", "18446744073709551615.00"] {
            assert!(uptime(invalid).is_err());
        }
    }
    #[test]
    fn rollback_jump_and_frozen_wall() {
        let a = mark(100_000, 10_000);
        assert_eq!(progress(&a, &mark(101_000, 11_000)), Ok(()));
        assert_eq!(progress(&a, &mark(99_999, 10_001)), Err("clock_rollback"));
        assert_eq!(progress(&a, &mark(100_001, 9_999)), Err("boot_clock_rollback"));
        assert_eq!(progress(&a, &mark(105_000, 10_010)), Err("clock_divergence"));
        assert_eq!(progress(&a, &mark(100_000, 12_010)), Err("clock_divergence"));
    }
    #[test]
    fn boot_change_and_cumulative_drift() {
        let a = mark(100_000, 10_000);
        let b = mark(102_000, 11_000);
        let mut c = mark(104_000, 11_500);
        assert!(progress(&a, &b).is_ok());
        assert!(progress(&b, &c).is_ok());
        assert_eq!(progress(&a, &c), Err("clock_divergence"));
        c.boot_id = "87654321-1234-1234-1234-123456789abc".into();
        assert_eq!(progress(&a, &c), Err("boot_identity_changed"));
    }
    #[test]
    fn conservative_exclusive_expiry() {
        let a = mark(100_000, 10_000);
        let b = mark(100_500, 11_000);
        assert_eq!(effective_now(&a, &b), Ok(101_000));
        assert!(challenge_current(&b, 101_000, 11_001).is_ok());
        assert!(challenge_current(&b, 100_500, 11_001).is_err());
        assert!(challenge_current(&b, 101_000, 11_000).is_err());
    }
}
