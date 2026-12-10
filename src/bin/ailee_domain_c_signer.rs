//! Public-only structural Domain C boundary, no signing.
#[path = "../domain_c_boundary.rs"]
mod boundary;

fn main() {
    if let Err(reason) = boundary::run(None) {
        eprintln!("{reason}");
        std::process::exit(1);
    }
}
