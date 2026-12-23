//! What the arbiter takes from systemd when it runs as the service: the sockets its socket unit
//! listens on, passed to it by socket activation, and the word that it is ready.
//!
//! - **The sockets.** systemd passes them as file descriptors from [`FIRST_FD`] up: LISTEN_FDS
//!   names how many, LISTEN_PID the process they are for, and LISTEN_FDNAMES each one's
//!   FileDescriptorName=, separated by colons (sd_listen_fds(3), sd_listen_fds_with_names(3)).
//!   They are taken only where LISTEN_PID names this process, since a child that inherited the
//!   variables does not own them. The one named [`GUESTS`] is the guests' listening socket; the
//!   others are closed here, systemd keeping its own copies.
//! - **Ready.** Once its ends are open, the arbiter sends [`READY`] as one datagram to the
//!   socket NOTIFY_SOCKET names: a path, or where it starts with '@', a name in Linux's
//!   abstract namespace (sd_notify(3)). Without NOTIFY_SOCKET it sends nothing.
//!
//! - **No guest.** The service is started by the first guest that connects, and ends
//!   [`IDLE_MS`] after the last one left, so that the host has its own controller back
//!   ([`crate::runner`]).
//! - **No R.** Where there is no adapter to share, the guests that wait are taken and let go
//!   ([`refuse`]), each going on without one, and the service ends well. So are they where the
//!   service fails, before it served anyone or later ([`let_go_where_failed`]), and it then ends
//!   as failed. A guest left waiting in the socket would have systemd start the service again
//!   at once, for as long as it fails.
//! - **Stop.** systemd ends the service with SIGTERM, a user at a terminal with SIGINT.
//!   [`stop_signals`] turns both into a descriptor that is readable once one came, the runner's
//!   stop end, so that A ends its links before it goes ([`crate::runner`]).
//!
//! The variables' values come from the caller, so the parsing is tested without them.

use std::ffi::OsStr;
use std::io;
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::{UnixDatagram, UnixListener};
use std::path::Path;

use crate::runner::Death;

/// The first descriptor systemd passes (SD_LISTEN_FDS_START).
pub const FIRST_FD: RawFd = 3;

/// The most descriptors taken (INFERRED: the service's socket unit lists two).
pub const MAX_FDS: usize = 16;

/// The FileDescriptorName= of the guests' socket in the service's socket unit.
pub const GUESTS: &str = "guests";

/// The name a passed socket has where LISTEN_FDNAMES is not set (sd_listen_fds_with_names(3)).
pub const UNNAMED: &str = "unknown";

/// The datagram that tells systemd the service is ready.
pub const READY: &[u8] = b"READY=1";

/// Why the passed sockets are refused: LISTEN_FDS is not a count the arbiter takes.
pub const BAD_COUNT: &str = "LISTEN_FDS is not a count of at most 16";

/// Why the passed sockets are refused: LISTEN_FDNAMES names another number of them.
pub const NAMES_UNLIKE: &str = "LISTEN_FDNAMES names another number of sockets than LISTEN_FDS";

/// Why the passed sockets are refused: none is the guests'.
pub const NO_GUESTS: &str = "no socket systemd passed is named guests";

/// The variables systemd sets for socket activation, where the process has them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Listen<'a> {
    /// LISTEN_PID.
    pub pid: Option<&'a OsStr>,
    /// LISTEN_FDS.
    pub fds: Option<&'a OsStr>,
    /// LISTEN_FDNAMES.
    pub names: Option<&'a OsStr>,
}

/// The sockets passed to the process `pid`, each name with its descriptor, as `listen` gives
/// them: None where none were passed to it (no LISTEN_PID, or another process's), Err where
/// the variables are not as systemd sets them.
pub fn passed(pid: u32, listen: Listen<'_>) -> Result<Option<Vec<(String, RawFd)>>, &'static str> {
    let owner = listen.pid.and_then(OsStr::to_str);
    if owner.and_then(|p| p.parse().ok()) != Some(pid) {
        return Ok(None);
    }
    let count = listen.fds.and_then(OsStr::to_str);
    let count = count.and_then(|n| n.parse::<usize>().ok());
    let count = count.filter(|n| *n <= MAX_FDS).ok_or(BAD_COUNT)?;
    let names: Vec<String> = match listen.names {
        Some(names) if names.is_empty() => Vec::new(),
        Some(names) => {
            let names = names.to_string_lossy();
            names.split(':').map(str::to_owned).collect()
        }
        None => vec![UNNAMED.to_owned(); count],
    };
    if names.len() != count {
        return Err(NAMES_UNLIKE);
    }
    Ok(Some(names.into_iter().zip(FIRST_FD..).collect()))
}

/// Takes the passed sockets `fds` ([`passed`]): the first named [`GUESTS`] is the guests'
/// listening socket, and the others are closed. Err where none is so named, all of them closed.
///
/// # Safety
///
/// Each descriptor in `fds` is open and owned by nothing else in the process, as those systemd
/// passed are until they are taken, and each is taken once.
pub unsafe fn take_guests(fds: Vec<(String, RawFd)>) -> Result<UnixListener, &'static str> {
    let mut guests = None;
    for (name, fd) in fds {
        // SAFETY: the caller vouches that `fd` is open and owned by nothing else, and takes it
        // once: it is owned here from now on.
        let owned = unsafe { OwnedFd::from_raw_fd(fd) };
        if name == GUESTS && guests.is_none() {
            guests = Some(UnixListener::from(owned));
        }
    }
    guests.ok_or(NO_GUESTS)
}

/// How long the service goes on after the last guest left, in milliseconds: 5 minutes, past a
/// guest's restart, as each end and each start of the service drops the host's links once.
pub const IDLE_MS: u64 = 5 * 60 * 1000;

/// Takes each guest that waits on `guests` and closes its stream: how many.
pub fn refuse(guests: &UnixListener) -> io::Result<usize> {
    guests.set_nonblocking(true)?;
    let mut refused = 0usize;
    loop {
        match guests.accept() {
            Ok(guest) => drop(guest),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(refused),
            Err(e) if e.kind() == io::ErrorKind::ConnectionAborted => continue,
            Err(e) => return Err(e),
        }
        refused = refused.saturating_add(1);
    }
}

/// `death`, how the service ended, as it is; where that is a failure, the guests that wait on
/// `guests` are let go first ([`refuse`]).
pub fn let_go_where_failed(guests: &UnixListener, death: io::Result<Death>) -> io::Result<Death> {
    let well = matches!(death, Ok(Death::Stopped | Death::Idle | Death::SwitchedOff));
    if !well {
        match refuse(guests) {
            Ok(n) => log::info!("the service fails: {n} waiting guests let go, to go on without it"),
            Err(e) => log::error!("the service fails, and the guests that wait are not let go: {e}"),
        }
    }
    death
}

/// Tells systemd the service is ready: [`READY`] to the socket `socket` names, NOTIFY_SOCKET's
/// value. Nothing where it is None.
pub fn notify_ready(socket: Option<&OsStr>) -> io::Result<()> {
    let Some(socket) = socket else {
        return Ok(());
    };
    let out = UnixDatagram::unbound()?;
    match socket.as_bytes().strip_prefix(b"@") {
        Some(name) => send_abstract(&out, name),
        None => out.send_to(READY, Path::new(socket)).map(drop),
    }
}

/// Sends [`READY`] on `out` to the socket named `name` in Linux's abstract namespace.
#[cfg(target_os = "linux")]
fn send_abstract(out: &UnixDatagram, name: &[u8]) -> io::Result<()> {
    use std::os::linux::net::SocketAddrExt;
    let to = std::os::unix::net::SocketAddr::from_abstract_name(name)?;
    out.send_to_addr(READY, &to).map(drop)
}

/// Linux's abstract namespace is Linux's alone.
#[cfg(not(target_os = "linux"))]
fn send_abstract(_: &UnixDatagram, _: &[u8]) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

/// A descriptor readable once SIGTERM or SIGINT came, neither of which ends the process from
/// here on: they are blocked in the calling thread and in every thread it starts after, so the
/// process's first thread calls it before it starts one.
#[cfg(target_os = "linux")]
pub fn stop_signals() -> io::Result<OwnedFd> {
    // SAFETY: an all-zero sigset_t is valid memory for sigemptyset to make an empty set of.
    let mut set: libc::sigset_t = unsafe { std::mem::zeroed() };
    // SAFETY: `set` is a live sigset_t for each call, which sigemptyset and sigaddset write and
    // the others read; the null pointer asks for no old mask, and -1 for a new descriptor.
    let raw = unsafe {
        libc::sigemptyset(&raw mut set);
        libc::sigaddset(&raw mut set, libc::SIGTERM);
        libc::sigaddset(&raw mut set, libc::SIGINT);
        let blocked = libc::pthread_sigmask(libc::SIG_BLOCK, &raw const set, std::ptr::null_mut());
        if blocked != 0 {
            return Err(io::Error::from_raw_os_error(blocked));
        }
        libc::signalfd(-1, &raw const set, libc::SFD_CLOEXEC | libc::SFD_NONBLOCK)
    };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is the descriptor signalfd just made, which nothing else owns or closes.
    Ok(unsafe { OwnedFd::from_raw_fd(raw) })
}

#[cfg(test)]
mod tests;
