//! reims-vgpu-bt-arbiter: one Bluetooth controller shared between the host's stack and a
//! guest's ([`reims_vgpu_bt_arbiter`]).
//!
//! `reims-vgpu-bt-arbiter --index N [--guests PATH]` takes controller hciN as R over its user
//! channel, gives the host's stack a controller of its own on /dev/vhci as H, and takes each
//! guest's stream as G from the UNIX socket it listens on at PATH, a stale socket there
//! removed first; by default the socket the guests' controller models link to
//! (`reims_vgpu_wireless::bluetooth::sharing::SOCKET`, whose directory must exist). It then runs
//! until A dies (R8): R gone or refused, or a signal, whose default action ends the process and
//! so closes its ends. It needs CAP_NET_ADMIN, for R's bind, and read and write on /dev/vhci.
//! It keeps the records of whose each classic peer's key is in the file `classic-keys` in its
//! state directory, the first that STATE_DIRECTORY names (systemd's StateDirectory=), and
//! where it is given none, for the run alone (`reims_vgpu_bt_arbiter::runner`). Its lines go to
//! stderr: what it took, the first of each kind of degradation, and every count at its end. It
//! runs on Linux hosts alone.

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
    linux::main()
}

#[cfg(not(target_os = "linux"))]
fn main() -> ExitCode {
    eprintln!("reims-vgpu-bt-arbiter: runs on Linux hosts alone");
    ExitCode::FAILURE
}

#[cfg(target_os = "linux")]
mod linux {
    use std::fs;
    use std::io::{self, Write};
    use std::os::unix::fs::FileTypeExt;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::process::ExitCode;

    use reims_vgpu_bt_arbiter::arbiter::{Arbiter, Config};
    use reims_vgpu_bt_arbiter::ends;
    use reims_vgpu_bt_arbiter::runner::{self, Death, Ends};
    use reims_vgpu_wireless::bluetooth::sharing;

    /// How the command line goes.
    const USAGE: &str = "usage: reims-vgpu-bt-arbiter --index N [--guests PATH]";

    /// The records' file's name in the service's state directory.
    const RECORDS: &str = "classic-keys";

    /// What the command line names: R's index and the guests' socket's path.
    struct Args {
        index: u16,
        guests: PathBuf,
    }

    /// The lines of the arbiter, to stderr: info and above.
    struct Stderr;

    impl log::Log for Stderr {
        fn enabled(&self, metadata: &log::Metadata) -> bool {
            metadata.level() <= log::Level::Info
        }

        fn log(&self, record: &log::Record) {
            if self.enabled(record.metadata()) {
                let _ = writeln!(io::stderr(), "reims-vgpu-bt-arbiter: {}", record.args());
            }
        }

        fn flush(&self) {}
    }

    /// The one logger.
    static STDERR: Stderr = Stderr;

    /// Runs A over the ends the command line names: see the binary's documentation.
    pub fn main() -> ExitCode {
        if log::set_logger(&STDERR).is_ok() {
            log::set_max_level(log::LevelFilter::Info);
        }
        let Some(args) = args() else {
            log::error!("{USAGE}");
            return ExitCode::from(2);
        };
        match serve(&args) {
            Ok(Death::Stopped) => ExitCode::SUCCESS,
            Ok(Death::RealGone) => {
                log::error!("R's end closed: R is gone");
                ExitCode::FAILURE
            }
            Ok(Death::Refused(why)) => {
                log::error!("R cannot be shared: {why}");
                ExitCode::FAILURE
            }
            Err(e) => {
                log::error!("{e}");
                ExitCode::FAILURE
            }
        }
    }

    /// The command line's arguments, where they are as [`USAGE`] says.
    fn args() -> Option<Args> {
        let mut index = None;
        let mut guests = None;
        let mut given = std::env::args_os().skip(1);
        while let Some(arg) = given.next() {
            match arg.to_str()? {
                "--index" => index = Some(given.next()?.to_str()?.parse().ok()?),
                "--guests" => guests = Some(PathBuf::from(given.next()?)),
                _ => return None,
            }
        }
        Some(Args {
            index: index?,
            guests: guests.unwrap_or_else(|| PathBuf::from(sharing::SOCKET)),
        })
    }

    /// Opens the ends and runs A until it dies; its counts are then logged.
    fn serve(args: &Args) -> io::Result<Death> {
        let real = ends::real(args.index)?;
        let (host, h) = ends::host()?;
        let listener = listen(&args.guests)?;
        let at = args.guests.display();
        log::info!(
            "R is hci{}, H is hci{h}, guests connect at {at}",
            args.index
        );
        // The stop end's other side lives as long as A runs: a signal or R ends it.
        let (stop, _held) = UnixStream::pair()?;
        let records = records_file();
        if records.is_none() {
            log::info!("no state directory: key records kept for this run alone");
        }
        let mut a = Arbiter::new(Config::default());
        let ends = Ends {
            real,
            host,
            guests: listener,
            records,
        };
        let death = runner::run(&mut a, ends, stop.into());
        let _ = fs::remove_file(&args.guests);
        for (kind, n) in a.counts() {
            log::info!("{kind}: {n}");
        }
        death
    }

    /// The records' file in the service's state directory: the first directory of the list
    /// STATE_DIRECTORY gives, where it gives one.
    fn records_file() -> Option<PathBuf> {
        let dirs = std::env::var_os("STATE_DIRECTORY")?;
        let first = std::env::split_paths(&dirs).next()?;
        (!first.as_os_str().is_empty()).then(|| first.join(RECORDS))
    }

    /// The guests' socket, listening at `path`, a stale socket there removed first.
    fn listen(path: &Path) -> io::Result<UnixListener> {
        if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_socket()) {
            fs::remove_file(path)?;
        }
        UnixListener::bind(path)
    }
}
