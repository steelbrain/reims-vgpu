//! reims-vgpu-bt-arbiter: one Bluetooth controller shared between the host's stack and a
//! guest's ([`reims_vgpu_bt_arbiter`]).
//!
//! `reims-vgpu-bt-arbiter [--index N] [--guests PATH]` takes controller hciN as R over its user
//! channel, and without `--index` the first that is not a virtual one, powering it off first
//! where the host uses it. It gives the host's stack a controller of its own on /dev/vhci as H,
//! under R's address, so the host's Bluetooth service goes on with it as before, and takes each
//! guest's stream as G from the UNIX socket it listens on at PATH, a stale socket there
//! removed first; by default the socket the guests' controller models link to
//! (`reims_vgpu_wireless::bluetooth::sharing::SOCKET`, whose directory must exist). Run as the
//! service, where systemd passes it sockets, it takes the one named guests in place of PATH, and
//! tells systemd it is ready once its ends are open (`reims_vgpu_bt_arbiter::service`). Either
//! way it takes only the guests of the user that owns the socket's file. It then runs until A
//! dies (R8): R gone or refused, or a signal, whose default action ends the process and so
//! closes its ends. It needs CAP_NET_ADMIN, for R's bind, and read and write on /dev/vhci.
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
    use std::io::{self, ErrorKind, Write};
    use std::os::unix::fs::FileTypeExt;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::process::ExitCode;

    use reims_vgpu_bt_arbiter::arbiter::{Arbiter, Config};
    use reims_vgpu_bt_arbiter::ends;
    use reims_vgpu_bt_arbiter::runner::{self, Death, Ends};
    use reims_vgpu_bt_arbiter::service::{self, Listen};
    use reims_vgpu_wireless::bluetooth::sharing;

    /// How the command line goes.
    const USAGE: &str = "usage: reims-vgpu-bt-arbiter [--index N] [--guests PATH]";

    /// The records' file's name in the service's state directory.
    const RECORDS: &str = "classic-keys";

    /// What the command line names: R's index, where it gives one, and the guests' socket's path.
    struct Args {
        index: Option<u16>,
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
            index,
            guests: guests.unwrap_or_else(|| PathBuf::from(sharing::SOCKET)),
        })
    }

    /// Opens the ends and runs A until it dies; its counts are then logged.
    fn serve(args: &Args) -> io::Result<Death> {
        let index = match args.index {
            Some(index) => index,
            None => ends::first_real()?,
        };
        let real = ends::real(index)?;
        let (host, h) = ends::host()?;
        let (listener, bound) = guests(&args.guests)?;
        let at = match bound {
            Some(path) => path.display().to_string(),
            None => "the socket systemd passed".to_owned(),
        };
        log::info!("R is hci{index}, H is hci{h}, guests connect at {at}");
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
            guest_uid: Some(runner::socket_owner(&listener)?),
            guests: listener,
            records,
        };
        let notify = std::env::var_os("NOTIFY_SOCKET");
        if let Err(e) = service::notify_ready(notify.as_deref()) {
            log::warn!("systemd was not told the service is ready: {e}");
        }
        let death = runner::run(&mut a, ends, stop.into());
        if let Some(path) = bound {
            let _ = fs::remove_file(path);
        }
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

    /// The guests' listening socket: the one systemd passed, where it passed sockets to this
    /// process, else one bound at `path`, given back with it for its removal at the end.
    fn guests(path: &Path) -> io::Result<(UnixListener, Option<&Path>)> {
        let var = std::env::var_os;
        let (pid, fds, names) = (var("LISTEN_PID"), var("LISTEN_FDS"), var("LISTEN_FDNAMES"));
        let vars = Listen {
            pid: pid.as_deref(),
            fds: fds.as_deref(),
            names: names.as_deref(),
        };
        let refused = |why: &'static str| io::Error::new(ErrorKind::InvalidInput, why);
        match service::passed(std::process::id(), vars).map_err(refused)? {
            Some(fds) => {
                // SAFETY: the descriptors are those systemd passed to this process, LISTEN_PID
                // naming it, and nothing in the process took them before this one taking.
                let taken = unsafe { service::take_guests(fds) };
                Ok((taken.map_err(refused)?, None))
            }
            None => Ok((listen(path)?, Some(path))),
        }
    }

    /// The guests' socket, listening at `path`, a stale socket there removed first.
    fn listen(path: &Path) -> io::Result<UnixListener> {
        if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_socket()) {
            fs::remove_file(path)?;
        }
        UnixListener::bind(path)
    }
}
