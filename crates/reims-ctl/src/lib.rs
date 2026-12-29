//! reims-ctl: creates, boots and manages macOS VMs on the QEMU scripts/install-ctl.sh builds with
//! reims-vgpu: x86-64 VMs on Linux and Windows, and arm64 VMs, restored from an IPSW (restore.rs)
//! and booted by Ambrosia (ambrosia.rs), on arm64 Macs, arm64 Linux and Linux on x86-64. With no
//! command it opens its interactive interface.
//!
//! The library holds all of it, so that a program beside `reims-ctl` runs the same code: the
//! binary (src/bin/reims-ctl.rs) calls [`main`] alone.

// Tests rename and wait as they like: nextest ends one that stands still.
#![cfg_attr(test, allow(clippy::disallowed_methods))]

mod airdrop;
mod ambrosia;
mod app_entry;
mod ask;
mod awake;
mod bluetooth_address;
mod bluetooth_advertising;
mod bluetooth_sharing;
mod bridge;
#[cfg(test)]
mod build_stamp;
#[cfg_attr(not(test), allow(dead_code))]
mod build_version;
mod cells;
mod cli;
mod commands;
mod compact;
mod copy;
mod create;
mod disc;
mod disks;
mod downloads;
mod engine;
mod film;
mod firmware_vars;
mod first_boot;
mod form;
#[cfg(all(test, unix))]
mod get_sh;
mod gpu;
mod hands;
mod hold;
mod host;
mod import;
mod install;
mod ipsw;
mod keyboard;
mod logs;
mod macos;
mod mcp;
mod migrate;
mod new_disk;
mod opencore;
mod os;
mod outbox;
mod paths;
mod piece;
mod prebuilt;
mod processor;
mod qemu;
mod qmp;
mod record;
mod reims_util;
mod release;
mod rename;
mod resize;
mod restore;
mod rootstock;
mod runtime;
mod screen;
#[cfg(any(target_os = "linux", all(test, unix)))]
mod shutdown_lock;
mod snapshot;
mod suspend;
#[cfg(test)]
mod testenv;
mod tui;
mod update;
mod upgrade;
mod usb;
mod view;
mod vm;
mod webcam;
mod wireless;
#[cfg(test)]
mod wlan_builds;
mod words;
mod work;

/// What a desktop interface runs on.
pub use tui::desktop;

/// The program `reims-ctl`: runs the command its arguments name, and exits with its status.
pub fn main() {
    #[cfg(target_os = "macos")]
    os::note_given();
    quiet_on_closed_stdout();
    update::note_binary();
    let cli = cli::parse();
    std::process::exit(exit_code(cli::main(cli)));
}

/// The status a command that ended in `result` exits with, its error told on stderr first, where
/// that still goes somewhere: one whose terminal closed fails as any other.
fn exit_code(result: anyhow::Result<i32>) -> i32 {
    result.unwrap_or_else(|e| {
        os::warn(&format!("reims-ctl: {e:#}"));
        1
    })
}

/// Output piped into a reader that stops early (`reims-ctl list | head -1`) ends the process
/// quietly with 141, the status of a death by SIGPIPE, rather than as println!'s panic. SIGPIPE
/// itself stays ignored, as Rust leaves it, so a write to a QMP socket whose QEMU just exited
/// is an error the caller handles rather than a signal that ends the interactive interface.
fn quiet_on_closed_stdout() {
    let default = std::panic::take_hook();
    let closed = format!("(os error {})", os::CLOSED_PIPE);
    std::panic::set_hook(Box::new(move |info| {
        let msg = info
            .payload()
            .downcast_ref::<String>()
            .map(String::as_str)
            .unwrap_or_default();
        if msg.starts_with("failed printing to stdout") && msg.contains(&closed) {
            std::process::exit(141);
        }
        default(info);
    }));
}

#[cfg(test)]
mod tests {
    /// A failed command whose stderr went away, as with its terminal, exits with 1, where
    /// `eprintln!` would panic. The test runs itself again on a stderr nothing reads.
    #[test]
    fn a_failed_command_exits_with_1_where_its_stderr_is_closed() {
        const CHILD: &str = "REIMS_CTL_TEST_CLOSED_STDERR";
        if std::env::var_os(CHILD).is_some() {
            std::process::exit(super::exit_code(Err(anyhow::anyhow!("stopped"))));
        }
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let name = "tests::a_failed_command_exits_with_1_where_its_stderr_is_closed";
        let ended = std::process::Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .stderr(writer)
            .output()
            .unwrap();
        assert_eq!(ended.status.code(), Some(1), "{ended:?}");
    }
}
