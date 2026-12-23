//! reims-ctl: creates, boots and manages macOS VMs on the QEMU scripts/install-ctl.sh builds with
//! reims-vgpu: x86-64 VMs on Linux and Windows, and arm64 VMs, restored from an IPSW (restore.rs)
//! and booted by Ambrosia (ambrosia.rs), on arm64 Macs, arm64 Linux and Linux on x86-64. With no
//! command it opens its interactive interface.

mod ambrosia;
mod awake;
#[cfg(test)]
mod build_stamp;
#[cfg_attr(not(test), allow(dead_code))]
mod build_version;
mod cells;
mod cli;
mod compact;
mod copy;
mod create;
mod disks;
mod downloads;
mod first_boot;
mod form;
mod gpu;
mod hold;
mod host;
mod install;
mod ipsw;
mod logs;
mod macos;
mod migrate;
mod opencore;
mod os;
mod paths;
mod prebuilt;
mod processor;
mod qemu;
mod qmp;
mod record;
mod reims_util;
mod release;
mod restore;
mod runtime;
#[cfg(any(target_os = "linux", all(test, unix)))]
mod shutdown_lock;
mod snapshot;
mod suspend;
#[cfg(test)]
mod testenv;
mod tui;
mod update;
mod usb;
mod view;
mod vm;
mod work;

fn main() {
    quiet_on_closed_stdout();
    update::note_binary();
    let cli = cli::parse();
    match cli::main(cli) {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("reims-ctl: {e:#}");
            std::process::exit(1);
        }
    }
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
