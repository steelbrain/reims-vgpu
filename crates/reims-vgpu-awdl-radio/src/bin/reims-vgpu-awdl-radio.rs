//! reims-vgpu-awdl-radio: a guest's AWDL on this host's own Wi-Fi card
//! ([`reims_vgpu_awdl_radio`]).
//!
//! `reims-vgpu-awdl-radio [--card N] [--guests PATH]` takes the guests that connect to the socket
//! systemd passed it, or to one it makes at PATH, for its own user alone, and gives the first that
//! asks the card: the one numbered N, as in `phyN`, or whichever has a place for the link. Run by
//! systemd it tells systemd that it is ready, and ends 30 s after the last guest left. SIGTERM and
//! SIGINT end it, and however it ends the card is the host's alone again.
//!
//! What it finds out about a card it keeps in the folder STATE_DIRECTORY names, systemd's for it.
//!
//! `reims-vgpu-awdl-radio --check [--card N] [--guests PATH]` says in a line whether this
//! computer's card can do it, and fails where it can't. Where the link has a place now, a second line
//! says whether a VM that starts now is offered to others for AirPlay, and why not. It asks the
//! service at PATH, or at the installed one's socket, which tries a card that was never tried: that
//! takes some seconds. Where there is none for this user, or a card is named, it goes by what the
//! driver says, and changes nothing.

use std::process::ExitCode;

#[cfg(target_os = "linux")]
fn main() -> ExitCode {
    linux::main()
}

#[cfg(not(target_os = "linux"))]
fn main() -> ExitCode {
    eprintln!("reims-vgpu-awdl-radio: runs on Linux hosts alone");
    ExitCode::FAILURE
}

#[cfg(target_os = "linux")]
mod linux {
    use std::io::{self, ErrorKind, Write};
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;
    use std::path::{Path, PathBuf};
    use std::process::ExitCode;
    use std::sync::Arc;

    use reims_vgpu_awdl_radio::check;
    use reims_vgpu_awdl_radio::packet::{Packets, give_up_the_right};
    use reims_vgpu_awdl_radio::serve::{self, Given};
    use reims_vgpu_bt_arbiter::service::{self, Listen};

    const USAGE: &str = "usage: reims-vgpu-awdl-radio [--check] [--card N] [--guests PATH]";
    /// The socket of the service that an install puts there.
    const INSTALLED: &str = "/run/reims-vgpu-awdl-radio/guests";

    #[derive(Default)]
    struct Args {
        card: Option<u32>,
        guests: Option<PathBuf>,
        check: bool,
    }

    /// The service's lines, to stderr: info and above.
    struct Stderr;

    impl log::Log for Stderr {
        fn enabled(&self, metadata: &log::Metadata) -> bool {
            metadata.level() <= log::Level::Info
        }

        fn log(&self, record: &log::Record) {
            if self.enabled(record.metadata()) {
                let _ = writeln!(io::stderr(), "reims-vgpu-awdl-radio: {}", record.args());
            }
        }

        fn flush(&self) {}
    }

    static STDERR: Stderr = Stderr;

    pub fn main() -> ExitCode {
        if log::set_logger(&STDERR).is_ok() {
            log::set_max_level(log::LevelFilter::Info);
        }
        let Some(args) = args() else {
            log::error!("{USAGE}");
            return ExitCode::from(2);
        };
        let result = if args.check { says(&args) } else { serve(args) };
        result.unwrap_or_else(|e| {
            log::error!("{e}");
            ExitCode::FAILURE
        })
    }

    fn args() -> Option<Args> {
        let mut args = Args::default();
        let mut given = std::env::args_os().skip(1);
        while let Some(arg) = given.next() {
            match arg.to_str()? {
                "--card" => args.card = Some(given.next()?.to_str()?.parse().ok()?),
                "--guests" => args.guests = Some(given.next()?.into()),
                "--check" => args.check = true,
                _ => return None,
            }
        }
        Some(args)
    }

    fn says(args: &Args) -> io::Result<ExitCode> {
        let guests = args.guests.as_deref().unwrap_or(Path::new(INSTALLED));
        let asked = if args.card.is_none() {
            check::ask(guests)?
        } else {
            None
        };
        let (says, can) = if let Some(asked) = asked {
            asked
        } else {
            let said = check::driver_s(args.card, check::by_its_driver)?;
            (said.lines(), said.can)
        };
        println!("{says}");
        Ok(if can {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        })
    }

    fn serve(args: Args) -> io::Result<ExitCode> {
        // Before anything of a guest's is read.
        let packets = Packets::new()?;
        give_up_the_right()?;
        let (listener, ends) = listener(args.guests)?;
        let stop = service::stop_signals()?;
        let notify = std::env::var_os("NOTIFY_SOCKET");
        if let Err(e) = service::notify_ready(notify.as_deref()) {
            log::warn!("systemd was not told the service is ready: {e}");
        }
        let waiting = listener.try_clone()?;
        let result = serve::run(Given {
            listener,
            packets: Arc::new(packets),
            stop,
            card: args.card,
            state: std::env::var_os("STATE_DIRECTORY").map(PathBuf::from),
            ends,
        });
        if result.is_err() {
            // One left waiting would have systemd start the service again at once.
            service::refuse(&waiting)?;
        }
        result.map(|()| ExitCode::SUCCESS)
    }

    /// The guests' socket, and whether it is systemd's.
    fn listener(path: Option<PathBuf>) -> io::Result<(UnixListener, bool)> {
        let refused = |why: &'static str| io::Error::new(ErrorKind::InvalidInput, why);
        let Some(path) = path else {
            let var = std::env::var_os;
            let (pid, fds, names) = (var("LISTEN_PID"), var("LISTEN_FDS"), var("LISTEN_FDNAMES"));
            let vars = Listen {
                pid: pid.as_deref(),
                fds: fds.as_deref(),
                names: names.as_deref(),
            };
            let fds = service::passed(std::process::id(), vars).map_err(refused)?;
            let fds = fds.ok_or_else(|| refused("no socket of systemd's, and no --guests"))?;
            // SAFETY: the descriptors are those systemd passed to this process, LISTEN_PID naming
            // it, taken once here; those made before them have numbers of their own.
            return Ok((unsafe { service::take_guests(fds) }.map_err(refused)?, true));
        };
        let listener = UnixListener::bind(&path)?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
        Ok((listener, false))
    }
}
