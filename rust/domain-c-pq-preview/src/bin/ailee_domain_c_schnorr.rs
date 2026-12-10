//! Public-only operator authentication qualification. No Bitcoin signing.
#![forbid(unsafe_code)]
#[path = "../../../../src/domain_c_boundary.rs"]
mod boundary;
#[path = "../operator.rs"]
mod operator;

fn main() {
    if let Err(reason) = boundary::run(Some(operator::verify_operator)) {
        eprintln!("{reason}");
        std::process::exit(1);
    }
}
