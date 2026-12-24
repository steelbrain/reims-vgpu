//! reims-vgpu-bt-arbiter: one Bluetooth controller shared between the host's stack and a
//! guest's ([`reims_vgpu_bt_arbiter`]).
//!
//! `reims-vgpu-bt-arbiter --mend` has the host's Bluetooth service have its adapter again, where it
//! lost it as the service gave it back, and else does nothing (`reims_vgpu_bt_arbiter::mend`). It
//! ends well whatever it found, or by SIGALRM after 15 seconds.
//!
//! `reims-vgpu-bt-arbiter [--index N] [--guests PATH]` takes controller hciN as R over its user
//! channel, and without `--index` the one it took first, which it records in the file `adapter` in
//! its state directory, or where that is not there the first that is not a virtual one
//! (`reims_vgpu_bt_arbiter::chosen`), powering it off first where the host uses it. It gives the
//! host's stack a controller of its own on /dev/vhci as H, under R's address, so the host's
//! Bluetooth service goes on with it as before, and takes each
//! guest's stream as G from the UNIX socket it listens on at PATH, a stale socket there
//! removed first; by default the socket the guests' controller models link to
//! (`reims_vgpu_wireless::bluetooth::sharing::SOCKET`, whose directory must exist). Run as the
//! service, where systemd passes it sockets, it takes the one named guests in place of PATH, and
//! tells systemd it is ready once its ends are open (`reims_vgpu_bt_arbiter::service`). As the
//! service it also ends some minutes after the last guest left, and where there is no adapter
//! to take, it lets the guests that wait go and ends, with one line that says why. Either
//! way it takes only the guests of the user that owns the socket's file. It then runs until A
//! dies (R8): R gone or refused, or SIGTERM or SIGINT, on which it ends every link first; any
//! other signal ends the process, and so closes its ends. Where the host's Bluetooth is switched
//! off (airplane mode), it ends so too, and R goes back switched off
//! (`reims_vgpu_bt_arbiter::switch`). It needs CAP_NET_ADMIN, for R's bind, and read and write
//! on /dev/vhci and /dev/rfkill. It keeps the records of whose each classic peer's key is in
//! the file `classic-keys` in its state directory, the first that STATE_DIRECTORY names
//! (systemd's StateDirectory=), and where it is given none, for the run alone
//! (`reims_vgpu_bt_arbiter::runner`). In the file `guest-sets` there it says how many advertising
//! sets a guest gets on the controller it took. Its lines go to stderr: what it took, the first of each
//! kind of degradation, and every count at its end. It runs on Linux hosts alone.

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
    use std::os::fd::OwnedFd;
    use std::os::unix::fs::FileTypeExt;
    use std::os::unix::net::UnixListener;
    use std::path::{Path, PathBuf};
    use std::process::ExitCode;

    use reims_vgpu_bt_arbiter::arbiter::{Arbiter, Config};
    use reims_vgpu_bt_arbiter::mend::{self, Host, Mended, State};
    use reims_vgpu_bt_arbiter::runner::{self, Death, Ends};
    use reims_vgpu_bt_arbiter::service::{self, Listen};
    use reims_vgpu_bt_arbiter::{chosen, ends};
    use reims_vgpu_wireless::bluetooth::sharing;

    /// How the command line goes.
    const USAGE: &str = "usage: reims-vgpu-bt-arbiter [--index N] [--guests PATH] | --mend";

    /// The longest a mend takes, in seconds: SIGALRM then ends the process, and so gives the
    /// adapter back where it has it.
    const MEND_S: libc::c_uint = 15;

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
        if std::env::args_os().skip(1).eq(["--mend"]) {
            mend();
            return ExitCode::SUCCESS;
        }
        let Some(args) = args() else {
            log::error!("{USAGE}");
            return ExitCode::from(2);
        };
        match serve(&args) {
            Ok(Death::Stopped | Death::Idle | Death::SwitchedOff) => ExitCode::SUCCESS,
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

    /// Mends the adapter the service takes ([`mend::mend`]): what it did, where that is something,
    /// goes to stderr.
    fn mend() {
        // SAFETY: alarm takes a number alone; the process keeps SIGALRM's default, its end.
        unsafe { libc::alarm(MEND_S) };
        // No adapter: none to lose.
        let Ok((index, _)) = ends::chosen_real(recorded().1) else {
            return;
        };
        match mend::mend(&mut mend::Adapter(index)) {
            Ok(Mended::Untouched(_)) => {}
            Ok(Mended::Back) => {
                log::info!(
                    "the host's Bluetooth had lost its adapter hci{index}, and has it again"
                );
            }
            Ok(Mended::StillLost) => log::error!(
                "the host's Bluetooth has lost its adapter hci{index}: `systemctl restart \
                 bluetooth` as root, or restarting the computer, brings it back"
            ),
            Err(e) => log::warn!("whether the host's Bluetooth has its adapter is not known: {e}"),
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

    /// Takes the guests' socket and shares R with the guests that connect to it, until A dies. As
    /// the service, a failure lets the guests go that wait on the socket systemd keeps.
    fn serve(args: &Args) -> io::Result<Death> {
        let (listener, bound) = guests(&args.guests)?;
        if bound.is_some() {
            return share(args, listener, bound);
        }
        let waiting = listener.try_clone()?;
        service::let_go_where_failed(&waiting, share(args, listener, bound))
    }

    /// Opens the ends and runs A until it dies; its counts are then logged. `bound` is the
    /// guests' socket's path where `listener` was bound here, None as the service.
    fn share(args: &Args, listener: UnixListener, bound: Option<&Path>) -> io::Result<Death> {
        let notify = std::env::var_os("NOTIFY_SOCKET");
        let ready = || {
            if let Err(e) = service::notify_ready(notify.as_deref()) {
                log::warn!("systemd was not told the service is ready: {e}");
            }
        };
        let (index, real) = match adapter(args.index) {
            Ok(taken) => taken,
            // The service has nothing to share, which is no failure of its own.
            Err(e) if bound.is_none() => {
                ready();
                let n = service::refuse(&listener)?;
                log::info!("{e}: {n} waiting guests let go, to go on without it");
                return Ok(Death::Stopped);
            }
            Err(e) => return Err(e),
        };
        // After R's: on a kill the kernel closes H's descriptor, the higher, before R's.
        let (host, h) = ends::host()?;
        let at = match bound {
            Some(path) => path.display().to_string(),
            None => "the socket systemd passed".to_owned(),
        };
        log::info!("R is hci{index}, H is hci{h}, guests connect at {at}");
        let stop = service::stop_signals()?;
        let (switch, real_switch) = match ends::switches(index, h) {
            Ok((host, real)) => (Some(host), Some(real)),
            Err(e) => {
                log::warn!("the host's Bluetooth switch is not watched: {e}");
                (None, None)
            }
        };
        let records = state_file(RECORDS);
        if records.is_none() {
            log::info!("no state directory: key records kept for this run alone");
        }
        let owner = runner::socket_owner(&listener)?;
        let mut a = Arbiter::new(Config::default());
        let ends = Ends {
            host,
            real,
            guest_uid: Some(owner),
            guests: listener,
            records,
            guest_sets: state_file(chosen::GUEST_SETS),
            idle_ms: bound.is_none().then_some(service::IDLE_MS),
            switch,
        };
        ready();
        let death = runner::run(&mut a, ends, stop);
        if matches!(death, Ok(Death::SwitchedOff)) {
            log::info!("the host's Bluetooth was switched off: hci{index} goes back switched off");
            if let Some(real) = real_switch
                && let Err(e) = ends::set_switch(real, true)
            {
                log::error!("hci{index} could not be switched off: {e}");
            }
        }
        if let Some(path) = bound {
            let _ = fs::remove_file(path);
        }
        for (kind, n) in a.counts() {
            log::info!("{kind}: {n}");
        }
        for (ending, n) in a.connects() {
            log::info!("{ending}: {n}");
        }
        death
    }

    /// R, the controller `index` names or else the one [`chosen`] has the service take, taken,
    /// with its index. An adapter taken with none recorded is recorded.
    fn adapter(index: Option<u16>) -> io::Result<(u16, OwnedFd)> {
        if let Some(index) = index {
            return Ok((index, ends::real(index)?));
        }
        let (file, recorded) = recorded();
        let (index, address) = ends::chosen_real(recorded)?;
        // The host has H from here on, and R again once the service ends.
        if matches!(mend::Adapter(index).state(), Ok(State::Lost)) {
            log::info!("the host's Bluetooth had lost its adapter hci{index}: it gets it back");
        }
        let real = ends::real(index)?;
        if recorded.is_none()
            && let (Some(file), Some(address)) = (file, address)
            && let Err(e) = runner::write_whole(&file, chosen::record(address).as_bytes(), 0o644)
        {
            log::warn!("which adapter was taken is not recorded: {e}");
        }
        Ok((index, real))
    }

    /// The file that has the address of the adapter the service took first, and that address.
    fn recorded() -> (Option<PathBuf>, Option<chosen::Address>) {
        let file = state_file(chosen::FILE);
        let bytes = file.as_ref().and_then(|file| fs::read(file).ok());
        let recorded = bytes.and_then(|bytes| chosen::recorded(&bytes));
        (file, recorded)
    }

    /// The file `name` in the service's state directory: the first directory of the list
    /// STATE_DIRECTORY gives, where it gives one.
    fn state_file(name: &str) -> Option<PathBuf> {
        let dirs = std::env::var_os("STATE_DIRECTORY")?;
        let first = std::env::split_paths(&dirs).next()?;
        (!first.as_os_str().is_empty()).then(|| first.join(name))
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
