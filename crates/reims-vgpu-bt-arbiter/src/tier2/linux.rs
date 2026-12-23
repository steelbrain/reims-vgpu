//! Tier 2's Linux side: the binary `reims-vgpu-bt-tier2`, in its roles.
//! - As PID 1 of the throwaway guest, its init ([`init`]): the items, run and printed.
//! - `arbiter --index N --guests PATH`, in the guest: the arbiter over a controller the radio
//!   drives on /dev/vhci ([`arbiter`]).
//! - `radio --socket PATH`, on the host: the radio behind the guest's second 16550, its bytes on
//!   the UNIX socket QEMU's serial port connects to ([`radio`]).
//! - `scripted --guests PATH`, on a host whose adapter it leaves alone: the arbiter over the
//!   radio, for a virtual machine's Bluetooth to find scripted devices with ([`machine`]).
//! - `real ...`, on a machine with a real adapter: tier 3 ([`real`]).

use std::fs;
use std::os::fd::OwnedFd;
use std::os::unix::fs::FileTypeExt;
use std::os::unix::net::UnixListener;
use std::process::ExitCode;

mod arbiter;
mod att;
mod control;
mod init;
mod machine;
mod mouse;
mod peer;
mod radio;
mod real;
mod scripted;
mod serve;
mod stream;
mod sys;
mod watch;

/// How the command line goes.
const USAGE: &str = "usage: reims-vgpu-bt-tier2 arbiter --index N --guests PATH | \
     radio --socket PATH | scripted --guests PATH | real ...";

/// Runs the role the command line, or being PID 1, names.
pub fn main() -> ExitCode {
    if std::process::id() == 1 {
        init::run();
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest = args.get(1..).unwrap_or(&[]);
    match args.first().map(String::as_str) {
        Some("arbiter") => arbiter::main(rest),
        Some("real") => real::main(rest),
        Some("scripted") => match rest {
            [flag, path] if flag == "--guests" => machine::main(path),
            _ => {
                eprintln!("{USAGE}");
                ExitCode::from(2)
            }
        },
        Some("radio") => match rest {
            [flag, path] if flag == "--socket" => serve_radio(path),
            _ => {
                eprintln!("{USAGE}");
                ExitCode::from(2)
            }
        },
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

/// The radio on the host: it listens at `path`, takes QEMU's one connection as R's end, and runs
/// until QEMU closes it.
fn serve_radio(path: &str) -> ExitCode {
    if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_socket())
        && let Err(e) = fs::remove_file(path)
    {
        eprintln!("radio: {path}: {e}");
        return ExitCode::FAILURE;
    }
    let listener = match UnixListener::bind(path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("radio: {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!("radio: listening at {path}");
    let stream = match listener.accept() {
        Ok((s, _)) => s,
        Err(e) => {
            eprintln!("radio: accept: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!("radio: the serial port connected");
    match radio::start(OwnedFd::from(stream), "radio") {
        Ok(r) => {
            r.join();
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("radio: {e}");
            ExitCode::FAILURE
        }
    }
}
