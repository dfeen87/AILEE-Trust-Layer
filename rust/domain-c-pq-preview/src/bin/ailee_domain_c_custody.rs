//! Linux-only regtest enrollment/custody qualification. No signing API.
#![forbid(unsafe_code)]

#[cfg(target_os = "linux")]
#[path = "../custody_shared.rs"]
#[allow(dead_code)] // Shared with the separately compiled execution boundary.
mod linux;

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
