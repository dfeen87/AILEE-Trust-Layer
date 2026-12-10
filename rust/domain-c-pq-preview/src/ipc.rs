//! One authenticated Unix socket session per trusted supervisor invocation.
//! No administrative requests or general signing over IPC.
use super::{decode_hex, fingerprint, load_key, Enrollment, PK_BYTES, SIG_BYTES};
use ml_dsa::{MlDsa65, Signature, VerifyingKey};
use serde::Deserialize;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const DOMAIN: &[u8] = b"ailee-domain-c-ipc-request/v1\0";
const MAX_FRAME: usize = 500_000;
const SESSION_TIMEOUT: Duration = Duration::from_secs(10);
const ACCEPT_TIMEOUT: Duration = Duration::from_secs(15);

pub(super) fn client_key(e: &Enrollment) -> Result<VerifyingKey<MlDsa65>, &'static str> {
    let pin = e.ipc_client_key.as_ref().ok_or("missing_ipc_client_pin")?;
    if e.reservation_keys.contains(pin)
        || [&e.policy_key, &e.chain_key, &e.runtime_key].contains(&pin)
    {
        return Err("ipc_key_overlaps_authority");
    }
    load_key(&decode_hex(pin, PK_BYTES)?)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Command {
    operation: String,
    payload_json: String,
}

struct SocketCleanup(PathBuf);

impl Drop for SocketCleanup {
    fn drop(&mut self) {
        // Directory and ancestors are trusted; never remove arbitrary stale paths.
        let _ = fs::remove_file(&self.0);
    }
}

struct DeadlineStream {
    socket: UnixStream,
    deadline: Instant,
    clock_start: super::clock::Sample,
}

impl DeadlineStream {
    fn remaining(&self) -> io::Result<Duration> {
        let now = super::clock::sample().map_err(io::Error::other)?;
        super::clock::progress(&self.clock_start, &now).map_err(io::Error::other)?;
        let elapsed = Duration::from_millis(now.boot_ms - self.clock_start.boot_ms);
        let left = self.deadline.saturating_duration_since(Instant::now())
            .min(SESSION_TIMEOUT.saturating_sub(elapsed));
        if left.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "session_timeout"));
        }
        Ok(left)
    }
}

impl Read for DeadlineStream {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        self.socket.set_read_timeout(Some(self.remaining()?))?;
        self.socket.read(out)
    }
}

impl Write for DeadlineStream {
    fn write(&mut self, input: &[u8]) -> io::Result<usize> {
        self.socket.set_write_timeout(Some(self.remaining()?))?;
        self.socket.write(input)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.remaining()?;
        self.socket.flush()
    }
}

fn accept(listener: &UnixListener) -> Result<UnixStream, &'static str> {
    listener.set_nonblocking(true).map_err(|_| "socket_mode_failure")?;
    let deadline = Instant::now() + ACCEPT_TIMEOUT;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false).map_err(|_| "socket_mode_failure")?;
                return Ok(stream);
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return Err("accept_timeout");
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                if Instant::now() >= deadline {
                    return Err("accept_timeout");
                }
            }
            Err(_) => return Err("accept_failure"),
        }
    }
}

pub(super) fn serve_once(
    state_dir: &Path,
    anchor_dir: &Path,
    path: &Path,
    enrollment: &Enrollment,
    enrollment_bytes: &[u8],
) -> Result<(), &'static str> {
    let key = client_key(enrollment)?;
    if enrollment.continuity_anchor_id.is_none() {
        return Err("ipc_requires_anchor");
    }
    let parent = path.parent().ok_or("invalid_socket_path")?;
    let metadata = fs::symlink_metadata(parent).map_err(|_| "socket_directory_unavailable")?;
    if !path.is_absolute() || !metadata.is_dir() || metadata.mode() & 0o077 != 0 {
        return Err("insecure_socket_directory");
    }
    // bind never replaces an existing pathname. A trusted supervisor must
    // prepare a fresh private directory and authenticate the server process.
    let listener = UnixListener::bind(path).map_err(|_| "socket_bind_failure")?;
    let _cleanup = SocketCleanup(path.to_owned());
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
        .map_err(|_| "socket_permissions_failure")?;
    let socket = accept(&listener)?;
    let mut stream = DeadlineStream {
        socket,
        deadline: Instant::now() + SESSION_TIMEOUT,
        clock_start: super::clock::sample()?,
    };
    let mut nonce = [0u8; 32];
    File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut nonce))
        .map_err(|_| "ipc_randomness_failure")?;
    stream.write_all(&nonce).map_err(|_| "ipc_challenge_failure")?;
    let mut length = [0u8; 4];
    stream.read_exact(&mut length).map_err(|_| "ipc_length_failure")?;
    let size = u32::from_be_bytes(length) as usize;
    if size == 0 || size > MAX_FRAME {
        return Err("ipc_frame_limit");
    }
    let mut body = vec![0u8; size];
    let mut signature = [0u8; SIG_BYTES];
    stream.read_exact(&mut body).map_err(|_| "ipc_body_failure")?;
    stream.read_exact(&mut signature).map_err(|_| "ipc_signature_failure")?;
    // The one-shot client must half-close its write side: trailing data fails.
    let mut trailing = [0u8; 1];
    if stream.read(&mut trailing).map_err(|_| "ipc_trailing_check_failure")? != 0 {
        return Err("ipc_trailing_data");
    }
    let mut message = DOMAIN.to_vec();
    message.extend_from_slice(&nonce);
    message.extend_from_slice(&decode_hex(&fingerprint(enrollment_bytes), 32)?);
    message.extend_from_slice(&length);
    message.extend_from_slice(&body);
    let signature = Signature::<MlDsa65>::try_from(signature.as_slice())
        .map_err(|_| "ipc_invalid_signature")?;
    if !key.verify_with_context(&message, &[], &signature) {
        return Err("ipc_authentication_failed");
    }
    let command: Command = serde_json::from_slice(&body).map_err(|_| "ipc_invalid_command")?;
    if !matches!(command.operation.as_str(), "challenge" | "consume" | "fixture_cosign")
        || (command.operation == "challenge" && !command.payload_json.is_empty())
    {
        return Err("ipc_operation_denied");
    }
    stream.remaining().map_err(|_| "ipc_session_expired")?;
    // The actual response is written while BOTH state locks remain held.
    // No buffered success is released later by a wrapper outside those locks.
    super::state::run(
        state_dir,
        &command.operation,
        enrollment,
        enrollment_bytes,
        Some(anchor_dir),
        command.payload_json.as_bytes(),
        &mut stream,
    )
}
