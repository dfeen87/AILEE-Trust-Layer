//! One authenticated Unix socket session per trusted supervisor invocation.
//! No administrative requests or general signing over IPC.
use super::{decode_hex, fingerprint, load_key, Enrollment, PK_BYTES, SIG_BYTES};
use ml_dsa::{ExpandedSigningKey, MlDsa65, Seed, Signature, VerifyingKey};
use serde::Deserialize;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const DOMAIN: &[u8] = b"ailee-domain-c-ipc-request/v2\0";
const HELLO: &[u8] = b"ailee-domain-c-ipc-server/v2\0";
const RESPONSE: &[u8] = b"ailee-domain-c-ipc-response/v2\0";
const NOFOLLOW: i32 = 0x20000;
const NONBLOCK: i32 = 0x800;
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

pub(super) fn server_pin(e: &Enrollment) -> Result<VerifyingKey<MlDsa65>, &'static str> {
    let pin = e.ipc_server_key.as_ref().ok_or("missing_ipc_server_pin")?;
    if e.ipc_client_key.as_ref() == Some(pin) || e.reservation_keys.contains(pin)
        || [&e.policy_key, &e.chain_key, &e.runtime_key].contains(&pin)
    { return Err("ipc_server_key_overlaps_authority"); }
    load_key(&decode_hex(pin, PK_BYTES)?)
}

fn uid() -> Result<u32, &'static str> {
    fs::read_to_string("/proc/self/status").map_err(|_| "uid_unavailable")?
        .lines().find_map(|line| line.strip_prefix("Uid:"))
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok()).ok_or("uid_unavailable")
}

fn private_parent(path: &Path) -> Result<(), &'static str> {
    let parent = path.parent().ok_or("invalid_private_path")?;
    let m = fs::symlink_metadata(parent).map_err(|_| "private_directory_unavailable")?;
    if !path.is_absolute() || !m.is_dir() || m.uid() != uid()? || m.mode() & 0o077 != 0 {
        return Err("insecure_private_directory");
    }
    Ok(())
}

fn random32() -> Result<[u8; 32], &'static str> {
    let mut raw = [0u8; 32];
    File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut raw))
        .map_err(|_| "ipc_randomness_failure")?;
    Ok(raw)
}

fn signing_key(raw: &[u8]) -> Result<ExpandedSigningKey<MlDsa65>, &'static str> {
    let seed = Seed::try_from(raw).map_err(|_| "invalid_ipc_seed")?;
    Ok(ExpandedSigningKey::<MlDsa65>::from_seed(&seed))
}

pub(super) fn init_key(path: &Path) -> Result<(), &'static str> {
    private_parent(path)?;
    let mut raw = random32()?;
    let key = signing_key(&raw)?;
    let mut file = OpenOptions::new().write(true).create_new(true).mode(0o600)
        .custom_flags(NOFOLLOW | NONBLOCK).open(path).map_err(|_| "ipc_key_create_failure")?;
    let result = file.write_all(&raw).and_then(|_| file.sync_all());
    raw.fill(0);
    result.map_err(|_| "ipc_key_write_failure")?;
    File::open(path.parent().ok_or("invalid_private_path")?)
        .and_then(|f| f.sync_all()).map_err(|_| "ipc_key_directory_sync_failure")?;
    let public: String = key.verifying_key().encode().iter().map(|b| format!("{b:02x}")).collect();
    println!("{{\"ipc_server_key\":\"{public}\",\"signing_enabled\":false}}");
    Ok(())
}

fn load_server(path: &Path, e: &Enrollment) -> Result<ExpandedSigningKey<MlDsa65>, &'static str> {
    private_parent(path)?;
    let file = OpenOptions::new().read(true).custom_flags(NOFOLLOW | NONBLOCK)
        .open(path).map_err(|_| "ipc_key_unavailable")?;
    let m = file.metadata().map_err(|_| "ipc_key_metadata_failure")?;
    if !m.is_file() || m.uid() != uid()? || m.nlink() != 1 || m.mode() & 0o077 != 0 {
        return Err("insecure_ipc_key");
    }
    let mut raw = super::bounded_read(file, 32)?;
    let result = signing_key(&raw);
    raw.fill(0);
    let key = result?;
    if key.verifying_key().encode() != server_pin(e)?.encode() {
        return Err("ipc_server_key_mismatch");
    }
    Ok(key)
}

fn sign(key: &ExpandedSigningKey<MlDsa65>, message: &[u8]) -> Result<Vec<u8>, &'static str> {
    let sig = key.sign_deterministic(message, &[]).map_err(|_| "ipc_sign_failure")?;
    if !key.verifying_key().verify_with_context(message, &[], &sig) {
        return Err("ipc_self_verification_failure");
    }
    Ok(sig.encode().to_vec())
}

struct ResponseWriter<'a> {
    stream: &'a mut DeadlineStream,
    key: &'a ExpandedSigningKey<MlDsa65>,
    context: Vec<u8>,
    body: Vec<u8>,
    sent: bool,
}
impl Write for ResponseWriter<'_> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.sent || data.len() > MAX_FRAME.saturating_sub(self.body.len()) {
            return Err(io::Error::other("response_limit"));
        }
        self.body.extend_from_slice(data);
        Ok(data.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        if self.sent { return Ok(()); }
        if self.body.is_empty() { return Err(io::Error::other("empty_response")); }
        self.stream.remaining()?;
        let length = (self.body.len() as u32).to_be_bytes();
        let mut message = self.context.clone();
        message.extend_from_slice(&length);
        message.extend_from_slice(&self.body);
        let signature = sign(self.key, &message).map_err(io::Error::other)?;
        self.sent = true;
        self.stream.write_all(&length)?;
        self.stream.write_all(&self.body)?;
        self.stream.write_all(&signature)?;
        self.stream.flush()
    }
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
    key_path: &Path,
    enrollment: &Enrollment,
    enrollment_bytes: &[u8],
) -> Result<(), &'static str> {
    let key = client_key(enrollment)?;
    let server = load_server(key_path, enrollment)?;
    if enrollment.continuity_anchor_id.is_none() {
        return Err("ipc_requires_anchor");
    }
    private_parent(path)?;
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
    let mut client_nonce = [0u8; 32];
    stream.read_exact(&mut client_nonce).map_err(|_| "ipc_client_nonce_failure")?;
    let nonce = random32()?;
    let enrollment_hash = decode_hex(&fingerprint(enrollment_bytes), 32)?;
    let mut session = client_nonce.to_vec();
    session.extend_from_slice(&nonce);
    session.extend_from_slice(&enrollment_hash);
    let mut hello = HELLO.to_vec();
    hello.extend_from_slice(&session);
    let proof = sign(&server, &hello)?;
    stream.write_all(&nonce).and_then(|_| stream.write_all(&proof))
        .map_err(|_| "ipc_challenge_failure")?;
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
    message.extend_from_slice(&session);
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
    let mut response_context = RESPONSE.to_vec();
    response_context.extend_from_slice(&session);
    response_context.extend_from_slice(&decode_hex(&fingerprint(&message), 32)?);
    let mut output = ResponseWriter {
        stream: &mut stream, key: &server, context: response_context,
        body: Vec::new(), sent: false,
    };
    // The actual response is written while BOTH state locks remain held.
    // No buffered success is released later by a wrapper outside those locks.
    super::state::run(
        state_dir,
        &command.operation,
        enrollment,
        enrollment_bytes,
        Some(anchor_dir),
        command.payload_json.as_bytes(),
        &mut output,
    )
}
