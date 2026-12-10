//! Offline multi-runtime verification binary for AILEE wallet governance commitments.
//!
//! Independently re-derives canonical transaction commitments, input/output
//! digests, Phase 5B quorum intent commitments, and Phase 3 hybrid binding
//! messages in pure Rust, and checks satoshi conservation & policy bounds.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::io::{self, BufRead, Read, Write};
use std::process;

#[derive(Debug, Deserialize)]
struct TxInputJson {
    txid: String,
    vout: u64,
    amount_sats: u64,
    script_type: String,
    #[serde(default)]
    pubkey_hex: String,
    address: String,
    #[serde(default)]
    already_exposed_on_chain: bool,
}

#[derive(Debug, Deserialize)]
struct TxOutputJson {
    address: String,
    amount_sats: u64,
    is_change: bool,
    script_type: String,
}

#[derive(Debug, Deserialize)]
struct CandidateTxJson {
    network: String,
    action_kind: String,
    request_id: String,
    nonce: u64,
    created_at_ms: u64,
    policy_version_claimed: u64,
    fee_sats: u64,
    tx_vbytes: u64,
    inputs: Vec<TxInputJson>,
    outputs: Vec<TxOutputJson>,
    #[serde(default)]
    classical_pubkey_hex: Option<String>,
    #[serde(default)]
    pq_algorithm: Option<String>,
    #[serde(default)]
    pq_pubkey_hex: Option<String>,
}

#[derive(Debug, Deserialize)]
struct IntentRecordJson {
    request_id: String,
    expected_recipient_address: String,
    expected_spend_sats: u64,
    max_fee_sats: u64,
    owned_change_addresses: Vec<String>,
    required_quorum_approvals: u64,
    environment_attested_clean: bool,
    current_time_ms: u64,
    #[serde(default)]
    expected_inputs_digest: Option<String>,
    #[serde(default)]
    expected_outputs_digest: Option<String>,
}

#[derive(Debug, Deserialize)]
struct IntentEnvelopeJson {
    intent_id: String,
    wallet_id: String,
    issued_at_ms: u64,
    expires_at_ms: u64,
    #[serde(default)]
    policy_epoch: Option<u64>,
    intent: IntentRecordJson,
}

#[derive(Debug, Deserialize, Default)]
struct PolicyBoundsJson {
    #[serde(default)]
    max_spend_sats: Option<u64>,
    #[serde(default)]
    daily_velocity_limit_sats: Option<u64>,
    #[serde(default)]
    rolling_spent_sats: Option<u64>,
    #[serde(default)]
    prev_nonce: Option<u64>,
    #[serde(default)]
    max_fee_sats: Option<u64>,
    #[serde(default)]
    max_fee_rate_sat_vb: Option<f64>,
    #[serde(default)]
    require_hybrid_binding: Option<bool>,
}

#[derive(Debug, Deserialize, Default)]
struct ExpectedDigestsJson {
    #[serde(default)]
    tx_commitment_hex: Option<String>,
    #[serde(default)]
    inputs_digest_hex: Option<String>,
    #[serde(default)]
    outputs_digest_hex: Option<String>,
    #[serde(default)]
    intent_commitment_hex: Option<String>,
    #[serde(default)]
    intent_digest_hex: Option<String>,
    #[serde(default)]
    hybrid_signing_message_hex: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CheckRequest {
    tx: CandidateTxJson,
    #[serde(default)]
    require_psbt_evidence: bool,
    #[serde(default)]
    psbt_hex: Option<String>,
    #[serde(default)]
    signed_psbt_hex: Option<String>,
    #[serde(default)]
    raw_tx_hex: Option<String>,
    #[serde(default)]
    intent_envelope: Option<IntentEnvelopeJson>,
    #[serde(default)]
    policy_bounds: PolicyBoundsJson,
    #[serde(default)]
    expected: ExpectedDigestsJson,
}

#[derive(Debug, Serialize)]
struct CheckResponse {
    ok: bool,
    bitcoin_txid: Option<String>,
    finalized_sha256: Option<String>,
    tx_commitment_hex: String,
    inputs_digest_hex: String,
    outputs_digest_hex: String,
    intent_commitment_hex: Option<String>,
    intent_digest_hex: Option<String>,
    hybrid_signing_message_hex: Option<String>,
    total_input_sats: u64,
    total_output_sats: u64,
    spend_sats: u64,
    violations: Vec<String>,
}

fn push_python_ascii_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c if (c as u32) <= 0x7f => out.push(c),
            c => {
                let code = c as u32;
                if code <= 0xffff {
                    out.push_str(&format!("\\u{:04x}", code));
                } else {
                    let v = code - 0x10000;
                    let hi = 0xd800 + (v >> 10);
                    let lo = 0xdc00 + (v & 0x3ff);
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", hi, lo));
                }
            }
        }
    }
    out.push('"');
}

fn write_canonical_json(val: &Value, out: &mut String) {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => push_python_ascii_str(s, out),
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out);
            }
            out.push(']');
        }
        Value::Object(obj) => {
            let sorted: BTreeMap<&String, &Value> = obj.iter().collect();
            out.push('{');
            for (i, (k, v)) in sorted.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_python_ascii_str(k, out);
                out.push(':');
                write_canonical_json(v, out);
            }
            out.push('}');
        }
    }
}

fn canonical_bytes(val: &Value) -> Vec<u8> {
    let mut s = String::new();
    write_canonical_json(val, &mut s);
    s.into_bytes()
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize().into()
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
    let clean = s.trim();
    let (chunks, remainder) = clean.as_bytes().as_chunks::<2>();
    if !remainder.is_empty() {
        return Err("odd hex length".to_string());
    }
    let mut out = Vec::with_capacity(chunks.len());
    for pair_bytes in chunks {
        let pair = std::str::from_utf8(pair_bytes).map_err(|e| e.to_string())?;
        let val = u8::from_str_radix(pair, 16).map_err(|e| e.to_string())?;
        out.push(val);
    }
    Ok(out)
}

fn length_prefixed(chunks: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in chunks {
        out.extend_from_slice(&(chunk.len() as u32).to_be_bytes());
        out.extend_from_slice(chunk);
    }
    out
}

fn obj(pairs: Vec<(&str, Value)>) -> Value {
    let mut m = Map::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), v);
    }
    Value::Object(m)
}

// Independent bounded Bitcoin/PSBT byte parsing for A-03. Consensus and
// witness script validation remain Bitcoin Core's responsibility.
struct ArtifactReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ArtifactReader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(n).ok_or("length overflow")?;
        let result = self.bytes.get(self.pos..end).ok_or("truncated artifact")?;
        self.pos = end;
        Ok(result)
    }

    fn compact(&mut self) -> Result<usize, &'static str> {
        let prefix = self.take(1)?[0];
        let (value, minimum) = match prefix {
            0..=252 => (u64::from(prefix), 0),
            253 => (
                u64::from(u16::from_le_bytes(self.take(2)?.try_into().unwrap())),
                253,
            ),
            254 => (
                u64::from(u32::from_le_bytes(self.take(4)?.try_into().unwrap())),
                65536,
            ),
            _ => (
                u64::from_le_bytes(self.take(8)?.try_into().unwrap()),
                4294967296,
            ),
        };
        if value < minimum {
            return Err("noncanonical compact size");
        }
        usize::try_from(value).map_err(|_| "compact size overflow")
    }
}

fn bitcoin_txid(bytes: &[u8]) -> String {
    let mut hash = sha256_bytes(&sha256_bytes(bytes));
    hash.reverse();
    hex_encode(&hash)
}

fn artifact_hex(hex: &str, max: usize) -> Result<Vec<u8>, &'static str> {
    if hex.is_empty() || hex.len() > max || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid artifact hex");
    }
    decode_hex(hex).map_err(|_| "invalid artifact hex")
}

fn read_psbt_map<'a>(
    reader: &mut ArtifactReader<'a>,
    kind: u8,
) -> Result<BTreeMap<&'a [u8], &'a [u8]>, &'static str> {
    let mut entries = BTreeMap::new();
    loop {
        let size = reader.compact()?;
        if size == 0 {
            return Ok(entries);
        }
        let key = reader.take(size)?;
        let mut kr = ArtifactReader { bytes: key, pos: 0 };
        let typ = kr.compact()?;
        let prohibited = match kind {
            0 => matches!(typ, 2..=6),
            1 => matches!(typ, 14..=18),
            _ => matches!(typ, 3 | 4),
        };
        let singleton = match kind {
            0 => matches!(typ, 0 | 251),
            1 => matches!(typ, 0 | 1 | 3 | 4 | 5 | 7 | 8 | 9 | 19 | 23 | 24),
            _ => matches!(typ, 0 | 1 | 5 | 6),
        };
        if prohibited || (singleton && kr.pos != key.len()) {
            return Err("invalid PSBT key for v0 map");
        }
        let len = reader.compact()?;
        let val = reader.take(len)?;
        if entries.insert(key, val).is_some() {
            return Err("duplicate PSBT map key");
        }
        if kind == 1 && typ == 1 {
            let mut ur = ArtifactReader { bytes: val, pos: 0 };
            let amount = u64::from_le_bytes(ur.take(8)?.try_into().unwrap());
            if amount > 2_100_000_000_000_000 {
                return Err("invalid witness UTXO amount");
            }
            let size = ur.compact()?;
            ur.take(size)?;
            if ur.pos != val.len() {
                return Err("trailing witness UTXO bytes");
            }
        }
        if kind == 1 && typ == 3 && val.len() != 4 {
            return Err("invalid sighash length");
        }
        if kind == 1 && typ == 8 {
            let mut wr = ArtifactReader { bytes: val, pos: 0 };
            let count = wr.compact()?;
            if count > val.len() {
                return Err("invalid final witness count");
            }
            for _ in 0..count {
                let size = wr.compact()?;
                wr.take(size)?;
            }
            if wr.pos != val.len() {
                return Err("trailing final witness bytes");
            }
        }
    }
}

fn unsigned_psbt_txid(hex: &str) -> Result<String, &'static str> {
    let bytes = artifact_hex(hex, 150_000)?;
    let mut reader = ArtifactReader {
        bytes: &bytes,
        pos: 0,
    };
    if reader.take(5)? != b"psbt\xff" {
        return Err("invalid PSBT magic");
    }
    let globals = read_psbt_map(&mut reader, 0)?;
    if let Some(version) = globals.get(&[0xfb][..]) {
        if *version != [0; 4] {
            return Err("unsupported PSBT version");
        }
    }
    let tx = globals
        .get(&[0][..])
        .ok_or("missing unsigned transaction")?;
    if tx.len() < 10 || tx[4] == 0 {
        return Err("invalid unsigned transaction serialization");
    }
    let (id, _) = finalized_evidence(tx)?;
    let mut tr = ArtifactReader { bytes: tx, pos: 0 };
    tr.take(4)?;
    let inputs = tr.compact()?;
    for _ in 0..inputs {
        tr.take(36)?;
        let size = tr.compact()?;
        tr.take(size)?;
        tr.take(4)?;
    }
    let outputs = tr.compact()?;
    for _ in 0..inputs {
        read_psbt_map(&mut reader, 1)?;
    }
    for _ in 0..outputs {
        read_psbt_map(&mut reader, 2)?;
    }
    if reader.pos != bytes.len() {
        return Err("trailing PSBT bytes");
    }
    Ok(id)
}

fn finalized_evidence(bytes: &[u8]) -> Result<(String, String), &'static str> {
    let mut reader = ArtifactReader { bytes, pos: 0 };
    let version = reader.take(4)?;
    let witness = bytes.get(reader.pos) == Some(&0);
    if witness && reader.take(2)? != [0, 1] {
        return Err("invalid witness marker");
    }
    let start = reader.pos;
    let inputs = reader.compact()?;
    if inputs == 0 || inputs > bytes.len() / 41 {
        return Err("invalid input count");
    }
    for _ in 0..inputs {
        reader.take(36)?;
        if reader.compact()? != 0 {
            return Err("nonempty native SegWit scriptSig");
        }
        reader.take(4)?;
    }
    let outputs = reader.compact()?;
    if outputs == 0 || outputs > bytes.len() / 9 {
        return Err("invalid output count");
    }
    for _ in 0..outputs {
        reader.take(8)?;
        let size = reader.compact()?;
        reader.take(size)?;
    }
    let end = reader.pos;
    if witness {
        let mut any_witness = false;
        for _ in 0..inputs {
            let count = reader.compact()?;
            if count > bytes.len() - reader.pos {
                return Err("invalid witness count");
            }
            any_witness |= count > 0;
            for _ in 0..count {
                let size = reader.compact()?;
                reader.take(size)?;
            }
        }
        if !any_witness {
            return Err("superfluous witness marker");
        }
    }
    let locktime = reader.take(4)?;
    if reader.pos != bytes.len() {
        return Err("trailing transaction bytes");
    }
    let mut stripped = version.to_vec();
    stripped.extend_from_slice(&bytes[start..end]);
    stripped.extend_from_slice(locktime);
    Ok((bitcoin_txid(&stripped), hex_encode(&sha256_bytes(bytes))))
}

fn verify_psbt_evidence(req: &CheckRequest) -> Result<(String, String), &'static str> {
    let unsigned = unsigned_psbt_txid(req.psbt_hex.as_deref().ok_or("missing PSBT")?)?;
    let signed = unsigned_psbt_txid(
        req.signed_psbt_hex
            .as_deref()
            .ok_or("missing signed PSBT")?,
    )?;
    let raw = artifact_hex(
        req.raw_tx_hex.as_deref().ok_or("missing raw transaction")?,
        2_000_000,
    )?;
    let (txid, digest) = finalized_evidence(&raw)?;
    let bound = format!("ailee-psbt/v1:{txid}");
    let intent = &req.intent_envelope.as_ref().ok_or("missing intent")?.intent;
    if unsigned != txid
        || signed != txid
        || req.tx.request_id != bound
        || intent.request_id != bound
    {
        return Err("PSBT artifact binding mismatch");
    }
    Ok((txid, digest))
}

fn evaluate(req: &CheckRequest) -> CheckResponse {
    let mut violations: Vec<String> = Vec::new();
    let tx = &req.tx;

    if tx.network != "REGTEST" && tx.network != "TESTNET" {
        violations.push("network_forbidden".to_string());
    }
    if tx.inputs.is_empty() || tx.outputs.is_empty() {
        violations.push("empty_inputs_or_outputs".to_string());
    }
    if tx.tx_vbytes == 0 {
        violations.push("zero_vbytes".to_string());
    }

    let mut total_in: u64 = 0;
    for inp in &tx.inputs {
        if inp.amount_sats == 0 {
            violations.push("zero_input_amount".to_string());
        }
        match total_in.checked_add(inp.amount_sats) {
            Some(v) => total_in = v,
            None => violations.push("input_sum_overflow".to_string()),
        }
    }

    let mut total_out: u64 = 0;
    let mut spend_sats: u64 = 0;
    for out in &tx.outputs {
        if out.amount_sats == 0 {
            violations.push("zero_output_amount".to_string());
        }
        match total_out.checked_add(out.amount_sats) {
            Some(v) => total_out = v,
            None => violations.push("output_sum_overflow".to_string()),
        }
        if !out.is_change {
            match spend_sats.checked_add(out.amount_sats) {
                Some(v) => spend_sats = v,
                None => violations.push("spend_sum_overflow".to_string()),
            }
        }
    }

    match total_out.checked_add(tx.fee_sats) {
        Some(expected_in) if expected_in == total_in => {}
        _ => violations.push("satoshi_conservation_mismatch".to_string()),
    }

    if let Some(prev_nonce) = req.policy_bounds.prev_nonce {
        if tx.nonce <= prev_nonce {
            violations.push("non_monotonic_tx_nonce".to_string());
        }
    }
    if let Some(max_spend) = req.policy_bounds.max_spend_sats {
        if spend_sats > max_spend {
            violations.push("spend_exceeds_max_spend".to_string());
        }
    }
    if let Some(vel_limit) = req.policy_bounds.daily_velocity_limit_sats {
        let rolled = req.policy_bounds.rolling_spent_sats.unwrap_or(0);
        if rolled.saturating_add(spend_sats) > vel_limit {
            violations.push("daily_velocity_limit_exceeded".to_string());
        }
    }
    if let Some(max_fee) = req.policy_bounds.max_fee_sats {
        if tx.fee_sats > max_fee {
            violations.push("fee_exceeds_max_fee".to_string());
        }
    }
    if let Some(max_rate) = req.policy_bounds.max_fee_rate_sat_vb {
        if tx.tx_vbytes > 0 && ((tx.fee_sats as f64) / (tx.tx_vbytes as f64)) > max_rate {
            violations.push("fee_rate_exceeds_max".to_string());
        }
    }

    let inputs_for_tx: Vec<Value> = tx
        .inputs
        .iter()
        .map(|i| {
            obj(vec![
                ("txid", Value::String(i.txid.clone())),
                ("vout", Value::Number(i.vout.into())),
                ("amount_sats", Value::Number(i.amount_sats.into())),
                ("script_type", Value::String(i.script_type.clone())),
                ("address", Value::String(i.address.clone())),
            ])
        })
        .collect();
    let outputs_for_tx: Vec<Value> = tx
        .outputs
        .iter()
        .map(|o| {
            obj(vec![
                ("address", Value::String(o.address.clone())),
                ("amount_sats", Value::Number(o.amount_sats.into())),
                ("is_change", Value::Bool(o.is_change)),
                ("script_type", Value::String(o.script_type.clone())),
            ])
        })
        .collect();

    let tx_payload = obj(vec![
        ("network", Value::String(tx.network.clone())),
        ("action_kind", Value::String(tx.action_kind.clone())),
        ("request_id", Value::String(tx.request_id.clone())),
        ("nonce", Value::Number(tx.nonce.into())),
        ("created_at_ms", Value::Number(tx.created_at_ms.into())),
        (
            "policy_version_claimed",
            Value::Number(tx.policy_version_claimed.into()),
        ),
        ("fee_sats", Value::Number(tx.fee_sats.into())),
        ("tx_vbytes", Value::Number(tx.tx_vbytes.into())),
        ("inputs", Value::Array(inputs_for_tx)),
        ("outputs", Value::Array(outputs_for_tx.clone())),
    ]);
    let tx_encoded = canonical_bytes(&Value::Array(vec![
        Value::String("ailee-btc-tx-commitment/v1".to_string()),
        tx_payload,
    ]));
    let tx_commitment = sha256_bytes(&sha256_bytes(&tx_encoded));
    let tx_commitment_hex = hex_encode(&tx_commitment);

    let full_inputs: Vec<Value> = tx
        .inputs
        .iter()
        .map(|i| {
            obj(vec![
                ("txid", Value::String(i.txid.trim().to_lowercase())),
                ("vout", Value::Number(i.vout.into())),
                ("amount_sats", Value::Number(i.amount_sats.into())),
                ("script_type", Value::String(i.script_type.clone())),
                (
                    "pubkey_hex",
                    Value::String(i.pubkey_hex.trim().to_lowercase()),
                ),
                ("address", Value::String(i.address.clone())),
                (
                    "already_exposed_on_chain",
                    Value::Bool(i.already_exposed_on_chain),
                ),
            ])
        })
        .collect();
    let inputs_encoded = canonical_bytes(&Value::Array(vec![
        Value::String("ailee-btc-tx-inputs/v1".to_string()),
        Value::Array(full_inputs),
    ]));
    let inputs_digest_hex = hex_encode(&sha256_bytes(&inputs_encoded));

    let outputs_encoded = canonical_bytes(&Value::Array(vec![
        Value::String("ailee-btc-tx-outputs/v1".to_string()),
        Value::Array(outputs_for_tx),
    ]));
    let outputs_digest_hex = hex_encode(&sha256_bytes(&outputs_encoded));

    let mut intent_commitment_hex: Option<String> = None;
    let mut intent_digest_hex: Option<String> = None;
    let mut hybrid_signing_message_hex: Option<String> = None;

    if let Some(env) = &req.intent_envelope {
        let ir = &env.intent;
        if ir.request_id != tx.request_id {
            violations.push("intent_request_id_mismatch".to_string());
        }
        if spend_sats != ir.expected_spend_sats {
            violations.push("intent_spend_mismatch".to_string());
        }
        if tx.fee_sats > ir.max_fee_sats {
            violations.push("intent_max_fee_exceeded".to_string());
        }
        let owned_change: HashSet<&str> = ir
            .owned_change_addresses
            .iter()
            .map(String::as_str)
            .collect();
        for o in &tx.outputs {
            if o.is_change {
                if !owned_change.contains(o.address.as_str()) {
                    violations.push("unowned_change_address".to_string());
                }
            } else if o.address != ir.expected_recipient_address {
                violations.push("unexpected_recipient_address".to_string());
            }
        }
        if let Some(exp_in_dig) = &ir.expected_inputs_digest {
            if exp_in_dig.trim().to_lowercase() != inputs_digest_hex {
                violations.push("intent_inputs_digest_mismatch".to_string());
            }
        }
        if let Some(exp_out_dig) = &ir.expected_outputs_digest {
            if exp_out_dig.trim().to_lowercase() != outputs_digest_hex {
                violations.push("intent_outputs_digest_mismatch".to_string());
            }
        }

        let mut pairs: Vec<(&str, Value)> = vec![
            ("intent_id", Value::String(env.intent_id.clone())),
            ("wallet_id", Value::String(env.wallet_id.clone())),
            ("network", Value::String(tx.network.clone())),
            ("action_kind", Value::String(tx.action_kind.clone())),
            ("issued_at_ms", Value::Number(env.issued_at_ms.into())),
            ("expires_at_ms", Value::Number(env.expires_at_ms.into())),
            ("request_id", Value::String(ir.request_id.clone())),
            (
                "expected_recipient_address",
                Value::String(ir.expected_recipient_address.clone()),
            ),
            (
                "expected_spend_sats",
                Value::Number(ir.expected_spend_sats.into()),
            ),
            ("max_fee_sats", Value::Number(ir.max_fee_sats.into())),
            (
                "owned_change_addresses",
                Value::Array(
                    ir.owned_change_addresses
                        .iter()
                        .map(|s| Value::String(s.clone()))
                        .collect(),
                ),
            ),
            (
                "required_quorum_approvals",
                Value::Number(ir.required_quorum_approvals.into()),
            ),
            (
                "environment_attested_clean",
                Value::Bool(ir.environment_attested_clean),
            ),
            ("current_time_ms", Value::Number(ir.current_time_ms.into())),
        ];
        if let Some(in_d) = &ir.expected_inputs_digest {
            pairs.push((
                "expected_inputs_digest",
                Value::String(in_d.trim().to_lowercase()),
            ));
        }
        if let Some(out_d) = &ir.expected_outputs_digest {
            pairs.push((
                "expected_outputs_digest",
                Value::String(out_d.trim().to_lowercase()),
            ));
        }
        if let Some(ep) = env.policy_epoch {
            pairs.push(("policy_epoch", Value::Number(ep.into())));
        }

        let intent_bytes = canonical_bytes(&Value::Array(vec![
            Value::String("ailee-phase5b-quorum-intent/v1".to_string()),
            obj(pairs),
        ]));
        let int_commit_hex = hex_encode(&intent_bytes);
        let int_dig_hex = hex_encode(&sha256_bytes(&intent_bytes));
        intent_commitment_hex = Some(int_commit_hex);

        if req.policy_bounds.require_hybrid_binding.unwrap_or(false) {
            match (
                &tx.classical_pubkey_hex,
                &tx.pq_algorithm,
                &tx.pq_pubkey_hex,
            ) {
                (Some(c_hex), Some(pq_alg), Some(pq_hex)) => {
                    match (decode_hex(c_hex), decode_hex(pq_hex)) {
                        (Ok(c_bytes), Ok(pq_bytes)) => {
                            let c_hash = sha256_bytes(&c_bytes);
                            let pq_hash = sha256_bytes(&pq_bytes);
                            let epoch_be = env.policy_epoch.unwrap_or(1).to_be_bytes();
                            let framed = length_prefixed(&[
                                b"ailee-btc-hybrid-auth/v1",
                                tx.network.as_bytes(),
                                &tx_commitment,
                                b"secp256k1-ECDSA-SHA256",
                                pq_alg.as_bytes(),
                                &c_hash,
                                &pq_hash,
                                &epoch_be,
                                int_dig_hex.as_bytes(),
                            ]);
                            hybrid_signing_message_hex = Some(hex_encode(&sha256_bytes(&framed)));
                        }
                        _ => violations.push("invalid_hybrid_pubkey_hex".to_string()),
                    }
                }
                _ => violations.push("missing_hybrid_binding_fields".to_string()),
            }
        }
        intent_digest_hex = Some(int_dig_hex);
    }

    if let Some(exp) = &req.expected.tx_commitment_hex {
        if exp.trim().to_lowercase() != tx_commitment_hex {
            violations.push("expected_tx_commitment_mismatch".to_string());
        }
    }
    if let Some(exp) = &req.expected.inputs_digest_hex {
        if exp.trim().to_lowercase() != inputs_digest_hex {
            violations.push("expected_inputs_digest_mismatch".to_string());
        }
    }
    if let Some(exp) = &req.expected.outputs_digest_hex {
        if exp.trim().to_lowercase() != outputs_digest_hex {
            violations.push("expected_outputs_digest_mismatch".to_string());
        }
    }
    if let (Some(exp), Some(actual)) = (&req.expected.intent_commitment_hex, &intent_commitment_hex)
    {
        if exp.trim().to_lowercase() != *actual {
            violations.push("expected_intent_commitment_mismatch".to_string());
        }
    }
    if let (Some(exp), Some(actual)) = (&req.expected.intent_digest_hex, &intent_digest_hex) {
        if exp.trim().to_lowercase() != *actual {
            violations.push("expected_intent_digest_mismatch".to_string());
        }
    }
    if let (Some(exp), Some(actual)) = (
        &req.expected.hybrid_signing_message_hex,
        &hybrid_signing_message_hex,
    ) {
        if exp.trim().to_lowercase() != *actual {
            violations.push("expected_hybrid_signing_message_mismatch".to_string());
        }
    }

    let (bitcoin_txid, finalized_sha256) = if req.require_psbt_evidence {
        match verify_psbt_evidence(req) {
            Ok((id, digest)) => (Some(id), Some(digest)),
            Err(err) => {
                violations.push(format!("psbt_artifact_binding_failed:{err}"));
                (None, None)
            }
        }
    } else {
        (None, None)
    };

    CheckResponse {
        ok: violations.is_empty(),
        bitcoin_txid,
        finalized_sha256,
        tx_commitment_hex,
        inputs_digest_hex,
        outputs_digest_hex,
        intent_commitment_hex,
        intent_digest_hex,
        hybrid_signing_message_hex,
        total_input_sats: total_in,
        total_output_sats: total_out,
        spend_sats,
        violations,
    }
}

fn main() {
    if std::env::args().any(|a| a == "--batch") {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut out = io::BufWriter::new(stdout.lock());
        for line_res in stdin.lock().lines() {
            let line = match line_res {
                Ok(l) => l,
                Err(err) => {
                    eprintln!("failed to read stdin line: {err}");
                    process::exit(1);
                }
            };
            if line.trim().is_empty() {
                continue;
            }
            let payload = match serde_json::from_str::<CheckRequest>(&line) {
                Ok(req) => serde_json::to_string(&evaluate(&req))
                    .expect("CheckResponse serialization failed"),
                Err(err) => serde_json::json!({
                    "ok": false,
                    "violations": [format!("json_parse_error:{err}")]
                })
                .to_string(),
            };
            if writeln!(out, "{payload}").is_err() {
                process::exit(1);
            }
        }
        let _ = out.flush();
        return;
    }

    let mut input = String::new();
    if let Err(err) = io::stdin().read_to_string(&mut input) {
        eprintln!("failed to read stdin: {err}");
        process::exit(1);
    }
    let req: CheckRequest = match serde_json::from_str(&input) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("invalid JSON request: {err}");
            process::exit(1);
        }
    };
    let resp = evaluate(&req);
    let ok = resp.ok;
    println!(
        "{}",
        serde_json::to_string(&resp).expect("CheckResponse serialization failed")
    );
    if !ok {
        process::exit(2);
    }
}
