//! Linux-only regtest enrollment/custody qualification. No signing API.
#![forbid(unsafe_code)]

#[cfg(target_os = "linux")]
mod linux {
    use bitcoin::secp256k1::{Keypair, Secp256k1, SecretKey, XOnlyPublicKey};
    use bitcoin::taproot::{LeafVersion, TapLeafHash, TaprootBuilder};
    use bitcoin::ScriptBuf;
    use ml_dsa::{EncodedVerifyingKey, MlDsa65, VerifyingKey};
    use serde::{Deserialize, Serialize};
    use sha2::{Digest, Sha256};
    use std::collections::HashSet;
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    use std::path::Path;

    const NUMS: &str = "50929b74c1a04954b78b4b6035e97a5e078a5a0f28ec96d547bfee9ace803ac0";
    // Linux open(2) flags; no fallback that follows a symlink or blocks on FIFO.
    const NOFOLLOW: i32 = 0x20000;
    const NONBLOCK: i32 = 0x800;
    const LOCK: &str = "custody.lock";
    const KEY: &str = "enforcer.key";
    const MANIFEST: &str = "enrollment.json";
    const MAX_CONFIG: usize = 100_000;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Config {
        network: String,
        wallet_id: String,
        policy_epoch: String,
        policy_commitment_sha256: String,
        operator_key: String,
        recovery_keys: [String; 3],
        reservation_keys: Vec<String>,
        policy_key: String,
        chain_key: String,
        runtime_key: String,
        quorum: usize,
    }

    #[derive(Serialize, Deserialize, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    struct Manifest {
        schema: u8,
        network: String,
        wallet_id: String,
        policy_epoch: String,
        policy_commitment_sha256: String,
        config_sha256: String,
        role_keys: [String; 5],
        domain_c_key_id: String,
        canonical_descriptor: String,
        descriptor_sha256: String,
        operational_tapleaf_hash: String,
        script_pubkey_hex: String,
        operational_control_block_hex: String,
        signing_enabled: bool,
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn sha(bytes: &[u8]) -> String {
        hex(&Sha256::digest(bytes))
    }

    fn decode(value: &str, length: usize) -> Result<Vec<u8>, &'static str> {
        if value.len() != length * 2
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

    fn effective_uid() -> Result<u32, &'static str> {
        let status = fs::read_to_string("/proc/self/status").map_err(|_| "uid_unavailable")?;
        status
            .lines()
            .find_map(|line| line.strip_prefix("Uid:"))
            .and_then(|uids| uids.split_whitespace().nth(1))
            .and_then(|uid| uid.parse().ok())
            .ok_or("uid_unavailable")
    }

    fn check_directory(path: &Path, uid: u32) -> Result<(), &'static str> {
        let m = fs::symlink_metadata(path).map_err(|_| "directory_unavailable")?;
        if !path.is_absolute() || !m.is_dir() || m.uid() != uid || m.mode() & 0o077 != 0 {
            return Err("insecure_custody_directory");
        }
        Ok(())
    }

    fn check_file(file: &File, uid: u32) -> Result<(), &'static str> {
        let m = file.metadata().map_err(|_| "metadata_unavailable")?;
        if !m.is_file() || m.uid() != uid || m.mode() & 0o077 != 0 || m.nlink() != 1 {
            return Err("insecure_custody_file");
        }
        Ok(())
    }

    fn open_private(path: &Path, uid: u32, write: bool) -> Result<File, &'static str> {
        if !path.is_absolute() {
            return Err("absolute_path_required");
        }
        let file = OpenOptions::new()
            .read(true)
            .write(write)
            .custom_flags(NOFOLLOW | NONBLOCK)
            .open(path)
            .map_err(|_| "private_file_unavailable")?;
        check_file(&file, uid)?;
        Ok(file)
    }

    fn create_private(path: &Path, uid: u32) -> Result<File, &'static str> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(NOFOLLOW | NONBLOCK)
            .open(path)
            .map_err(|_| "private_create_failure")?;
        check_file(&file, uid)?;
        Ok(file)
    }

    fn bounded(file: File, limit: usize) -> Result<Vec<u8>, &'static str> {
        let mut raw = Vec::new();
        file.take((limit + 1) as u64)
            .read_to_end(&mut raw)
            .map_err(|_| "read_failure")?;
        if raw.len() > limit {
            return Err("file_too_large");
        }
        Ok(raw)
    }

    fn sync_dir(path: &Path) -> Result<(), &'static str> {
        File::open(path)
            .and_then(|f| f.sync_all())
            .map_err(|_| "directory_sync_failure")
    }

    fn validate_config(c: &Config) -> Result<(), &'static str> {
        if c.network != "regtest"
            || c.wallet_id.is_empty()
            || c.wallet_id.len() > 64
            || !c.wallet_id.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
            || !(2..=16).contains(&c.reservation_keys.len())
            || !(2..=c.reservation_keys.len()).contains(&c.quorum)
        {
            return Err("unsupported_enrollment");
        }
        let epoch: u64 = c.policy_epoch.parse().map_err(|_| "invalid_epoch")?;
        if epoch == 0 || epoch.to_string() != c.policy_epoch {
            return Err("invalid_epoch");
        }
        decode(&c.policy_commitment_sha256, 32)?;
        let mut seen = HashSet::new();
        for key in std::iter::once(&c.operator_key).chain(c.recovery_keys.iter()) {
            decode(key, 32)?;
            let point: XOnlyPublicKey = key.parse().map_err(|_| "invalid_role_point")?;
            if key == NUMS || !seen.insert(point) {
                return Err("duplicate_or_nums_role");
            }
        }
        let mut pq = HashSet::new();
        for key in c.reservation_keys.iter().chain([&c.policy_key, &c.chain_key, &c.runtime_key]) {
            let raw = decode(key, 1952)?;
            if !pq.insert(sha(&raw)) {
                return Err("overlapping_pq_keys");
            }
            let encoded = EncodedVerifyingKey::<MlDsa65>::try_from(raw.as_slice())
                .map_err(|_| "invalid_pq_key")?;
            let _ = VerifyingKey::<MlDsa65>::decode(&encoded);
        }
        Ok(())
    }

    fn manifest(c: &Config, config_digest: &str, secret: &SecretKey) -> Result<Manifest, &'static str> {
        let secp = Secp256k1::new();
        let pair = Keypair::from_secret_key(&secp, secret);
        let (enforcer, _) = pair.x_only_public_key();
        let roles = [
            enforcer.to_string(),
            c.operator_key.clone(),
            c.recovery_keys[0].clone(),
            c.recovery_keys[1].clone(),
            c.recovery_keys[2].clone(),
        ];
        if roles[1..].contains(&roles[0]) || roles[0] == NUMS {
            return Err("enforcer_role_collision");
        }
        let points: Vec<XOnlyPublicKey> = roles
            .iter()
            .map(|k| k.parse().map_err(|_| "invalid_role_point"))
            .collect::<Result<_, _>>()?;
        let nums: XOnlyPublicKey = NUMS.parse().map_err(|_| "invalid_nums_point")?;
        let mut operational = vec![0x20];
        operational.extend(points[0].serialize());
        operational.extend([0xad, 0x20]);
        operational.extend(points[1].serialize());
        operational.push(0xac);
        let op = ScriptBuf::from_bytes(operational);
        let mut recovery = vec![0x20];
        recovery.extend(points[2].serialize());
        recovery.extend([0xac, 0x20]);
        recovery.extend(points[3].serialize());
        recovery.extend([0xba, 0x20]);
        recovery.extend(points[4].serialize());
        recovery.extend([0xba, 0x52, 0x9d, 0x5a, 0xb2]);
        let info = TaprootBuilder::new()
            .add_leaf(1, op.clone())
            .map_err(|_| "operational_leaf_failure")?
            .add_leaf(1, ScriptBuf::from_bytes(recovery))
            .map_err(|_| "recovery_leaf_failure")?
            .finalize(&secp, nums)
            .map_err(|_| "taproot_derivation_failure")?;
        let control = info.control_block(&(op.clone(), LeafVersion::TapScript))
            .ok_or("control_block_failure")?;
        let descriptor = format!(
            "tr({NUMS},{{and_v(v:pk({}),pk({})),and_v(v:multi_a(2,{},{},{}),older(10))}})",
            roles[0], roles[1], roles[2], roles[3], roles[4]
        );
        Ok(Manifest {
            schema: 1,
            network: c.network.clone(),
            wallet_id: c.wallet_id.clone(),
            policy_epoch: c.policy_epoch.clone(),
            policy_commitment_sha256: c.policy_commitment_sha256.clone(),
            config_sha256: config_digest.to_owned(),
            domain_c_key_id: sha(&enforcer.serialize()),
            role_keys: roles,
            descriptor_sha256: sha(descriptor.as_bytes()),
            canonical_descriptor: descriptor,
            operational_tapleaf_hash: TapLeafHash::from_script(&op, LeafVersion::TapScript).to_string(),
            script_pubkey_hex: hex(ScriptBuf::new_p2tr_tweaked(info.output_key()).as_bytes()),
            operational_control_block_hex: hex(&control.serialize()),
            signing_enabled: false,
        })
    }

    fn generate_key() -> Result<SecretKey, &'static str> {
        let mut rng = File::open("/dev/urandom").map_err(|_| "randomness_unavailable")?;
        let mut bytes = [0u8; 32];
        for _ in 0..16 {
            rng.read_exact(&mut bytes).map_err(|_| "randomness_failure")?;
            if let Ok(secret) = SecretKey::from_slice(&bytes) {
                bytes.fill(0);
                return Ok(secret);
            }
        }
        bytes.fill(0);
        Err("key_generation_failure")
    }

    fn create_synced(path: &Path, uid: u32, data: &[u8]) -> Result<(), &'static str> {
        let mut file = create_private(path, uid)?;
        file.write_all(data)
            .and_then(|_| file.sync_all())
            .map_err(|_| "custody_write_failure")
    }

    fn provision(dir: &Path, uid: u32, c: &Config, config_digest: &str) -> Result<Manifest, &'static str> {
        // A permanent one-time marker/lock. Interrupted enrollment fails closed.
        let lock = create_private(&dir.join(LOCK), uid)?;
        lock.try_lock().map_err(|_| "custody_lock_failure")?;
        lock.sync_all().map_err(|_| "custody_lock_sync_failure")?;
        sync_dir(dir)?;
        // create_new below never overwrites a pre-existing secret or manifest.
        let secret = generate_key()?;
        let public = manifest(c, config_digest, &secret)?;
        let mut raw = secret.secret_bytes();
        let result = create_synced(&dir.join(KEY), uid, &raw);
        raw.fill(0);
        result?;
        let encoded = serde_json::to_vec(&public).map_err(|_| "manifest_encoding_failure")?;
        create_synced(&dir.join(MANIFEST), uid, &encoded)?;
        sync_dir(dir)?;
        Ok(public)
    }

    fn status(dir: &Path, uid: u32, c: &Config, config_digest: &str) -> Result<Manifest, &'static str> {
        let lock = open_private(&dir.join(LOCK), uid, true)?;
        lock.try_lock().map_err(|_| "custody_busy")?;
        let mut raw = bounded(open_private(&dir.join(KEY), uid, false)?, 32)?;
        let parsed = SecretKey::from_slice(&raw).map_err(|_| "invalid_custody_key");
        raw.fill(0);
        let secret = parsed?;
        let expected = manifest(c, config_digest, &secret)?;
        let bytes = bounded(open_private(&dir.join(MANIFEST), uid, false)?, 16_384)?;
        let actual: Manifest = serde_json::from_slice(&bytes).map_err(|_| "invalid_manifest")?;
        if actual != expected
            || serde_json::to_vec(&actual).map_err(|_| "manifest_encoding_failure")? != bytes
        {
            return Err("custody_binding_mismatch");
        }
        Ok(expected)
    }

    pub(super) fn run() -> Result<(), &'static str> {
        let mut args = std::env::args_os().skip(1);
        let config_path = args.next().ok_or("missing_config")?;
        let dir = args.next().ok_or("missing_directory")?;
        let operation = args.next().ok_or("missing_operation")?;
        if args.next().is_some() {
            return Err("unexpected_arguments");
        }
        let operation = operation.to_str().ok_or("invalid_operation")?;
        if !matches!(operation, "provision" | "status") {
            return Err("unsupported_custody_operation");
        }
        let uid = effective_uid()?;
        let dir = Path::new(&dir);
        check_directory(dir, uid)?;
        let bytes = bounded(open_private(Path::new(&config_path), uid, false)?, MAX_CONFIG)?;
        let c: Config = serde_json::from_slice(&bytes).map_err(|_| "invalid_config")?;
        validate_config(&c)?;
        let config_digest = sha(&bytes);
        let public = if operation == "provision" {
            provision(dir, uid, &c, &config_digest)?
        } else {
            status(dir, uid, &c, &config_digest)?
        };
        println!("{}", serde_json::to_string(&public).map_err(|_| "response_encoding_failure")?);
        Ok(())
    }
}

fn main() {
    #[cfg(target_os = "linux")]
    let result = linux::run();
    #[cfg(not(target_os = "linux"))]
    let result: Result<(), &str> = Err("unsupported_custody_platform");
    if let Err(reason) = result {
        eprintln!("{reason}");
        std::process::exit(1);
    }
}
