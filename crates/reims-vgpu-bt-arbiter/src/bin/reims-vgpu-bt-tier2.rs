//! reims-vgpu-bt-tier2: tier 2's harness, built only under the crate's `testkit` feature and
//! never shipped. In a throwaway Linux guest it is the init, which runs the arbiter between the
//! guest kernel's own Bluetooth stack and a scripted guest and prints each item's verdict; on the
//! host it is the radio behind the guest's second serial port
//! ([`reims_vgpu_bt_arbiter::tier2`]). It runs on Linux alone.

#![cfg_attr(
    not(test),
    deny(
        clippy::indexing_slicing,
        clippy::arithmetic_side_effects,
        clippy::unreachable
    )
)]

use std::process::ExitCode;

#[cfg(target_os = "linux")]
fn main() -> ExitCode {
    reims_vgpu_bt_arbiter::tier2::linux::main()
}

#[cfg(not(target_os = "linux"))]
fn main() -> ExitCode {
    eprintln!("reims-vgpu-bt-tier2: runs on Linux alone");
    ExitCode::FAILURE
}
