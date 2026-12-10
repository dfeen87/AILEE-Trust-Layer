//! Public-only pre-signing receipt interoperability verifier.
#[path = "../domain_c_receipt.rs"]
mod receipt;

use receipt::{encode, Receipt};
use std::io::{self, Read};

fn run() -> Result<(), &'static str> {
    let mut raw = Vec::new();
    io::stdin()
        .take(4097)
        .read_to_end(&mut raw)
        .map_err(|_| "input read failure")?;
    if raw.len() > 4096 {
        return Err("input too large");
    }
    let receipt: Receipt = serde_json::from_slice(&raw).map_err(|_| "invalid JSON")?;
    let canonical = serde_json::to_vec(&receipt).map_err(|_| "invalid JSON")?;
    if raw != canonical {
        return Err("noncanonical transport");
    }
    let encoded = encode(&receipt)?;
    let hex: String = encoded.iter().map(|byte| format!("{byte:02x}")).collect();
    println!("{hex}");
    Ok(())
}

fn main() {
    if run().is_err() {
        eprintln!("invalid pre-signing receipt");
        std::process::exit(1);
    }
}
