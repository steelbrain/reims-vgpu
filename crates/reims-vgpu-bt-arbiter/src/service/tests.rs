//! The sockets systemd passes and the ready datagram, with the variables set by hand, as no
//! systemd runs the tests.

use std::ffi::OsStr;
use std::io::{Read, Write};
use std::os::fd::IntoRawFd;
use std::os::unix::net::{UnixDatagram, UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use reims_vgpu_wireless::bluetooth::sharing::OTHER_ADAPTER_WAIT;

use super::{
    BAD_COUNT, IDLE_MS, Listen, NAMES_UNLIKE, NO_GUESTS, READY, let_go_where_failed, notify_ready,
    passed, refuse, take_guests,
};
use crate::runner::Death;

/// The process the tests' variables are for.
const PID: u32 = 4242;

/// How long a test waits for a datagram before it fails.
const PATIENCE: Duration = Duration::from_secs(5);

/// The variables as systemd sets them: LISTEN_PID `pid`, LISTEN_FDS `fds`, and LISTEN_FDNAMES
/// `names` where given.
fn listen<'a>(pid: &'a str, fds: &'a str, names: Option<&'a str>) -> Listen<'a> {
    Listen {
        pid: Some(OsStr::new(pid)),
        fds: Some(OsStr::new(fds)),
        names: names.map(OsStr::new),
    }
}

/// A device whose guest has another adapter's address than the service's looks again only after
/// the service has ended for want of a guest: the next start takes the recorded adapter, where it
/// is back.
#[test]
fn a_service_with_another_adapter_ends_before_the_next_look() {
    assert!(OTHER_ADAPTER_WAIT > Duration::from_millis(IDLE_MS));
}

/// A socket's path, the test's alone, removed with it.
struct Socket(PathBuf);

/// The sockets this process made.
static SOCKETS: AtomicUsize = AtomicUsize::new(0);

impl Socket {
    /// A new socket's path. A socket's path is at most 104 bytes on macOS (108 on Linux), so a
    /// long temporary directory gives way to /tmp.
    fn new() -> Socket {
        let n = SOCKETS.fetch_add(1, Ordering::Relaxed);
        let name = format!("rvg-bt-service-{}-{n}", std::process::id());
        let dir = std::env::temp_dir();
        let dir = if dir.as_os_str().len() > 64 {
            PathBuf::from("/tmp")
        } else {
            dir
        };
        let path = dir.join(name);
        let _ = std::fs::remove_file(&path);
        Socket(path)
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The sockets passed to this process are named as LISTEN_FDNAMES names them, from descriptor
/// 3 up, and the one named guests is taken as the guests' listening socket: a guest connects
/// to it and is accepted.
#[test]
fn the_listen_fds_name_the_guests_socket() {
    let fds = passed(PID, listen("4242", "2", Some("control:guests")));
    let named = vec![("control".to_owned(), 3), ("guests".to_owned(), 4)];
    assert_eq!(fds, Ok(Some(named)));
    let (control, guests) = (Socket::new(), Socket::new());
    let control_fd = UnixListener::bind(&control.0).unwrap().into_raw_fd();
    let guests_fd = UnixListener::bind(&guests.0).unwrap().into_raw_fd();
    let given = vec![
        ("control".to_owned(), control_fd),
        ("guests".to_owned(), guests_fd),
    ];
    // SAFETY: each descriptor was just let go of by the listener that owned it, and is taken
    // once.
    let taken = unsafe { take_guests(given) }.unwrap();
    let mut guest = UnixStream::connect(&guests.0).unwrap();
    let (mut stream, _) = taken.accept().unwrap();
    guest.write_all(b"hello").unwrap();
    let mut heard = [0u8; 5];
    stream.read_exact(&mut heard).unwrap();
    assert_eq!(&heard, b"hello");
}

/// Sockets passed to another process, whose variables this one inherited, or to none, are not
/// taken.
#[test]
fn listen_fds_for_another_pid_are_not_taken() {
    assert_eq!(passed(PID, listen("4241", "1", Some("guests"))), Ok(None));
    let unowned = Listen {
        pid: None,
        ..listen("4242", "1", Some("guests"))
    };
    assert_eq!(passed(PID, unowned), Ok(None));
    assert_eq!(passed(PID, Listen::default()), Ok(None));
}

/// Variables that are not as systemd sets them are refused: names unlike LISTEN_FDS's count,
/// a count that is no number or past those taken. Without LISTEN_FDNAMES each socket is
/// unnamed, so none is the guests', and that is refused too.
#[test]
fn a_names_count_unlike_listen_fds_is_refused() {
    let unlike = passed(PID, listen("4242", "2", Some("guests")));
    assert_eq!(unlike, Err(NAMES_UNLIKE));
    assert_eq!(passed(PID, listen("4242", "two", None)), Err(BAD_COUNT));
    assert_eq!(passed(PID, listen("4242", "17", None)), Err(BAD_COUNT));
    let unnamed = passed(PID, listen("4242", "1", None));
    assert_eq!(unnamed, Ok(Some(vec![("unknown".to_owned(), 3)])));
    let at = Socket::new();
    let fd = UnixListener::bind(&at.0).unwrap().into_raw_fd();
    // SAFETY: the descriptor was just let go of by the listener that owned it, and is taken
    // once.
    let taken = unsafe { take_guests(vec![("unknown".to_owned(), fd)]) };
    assert_eq!(taken.err(), Some(NO_GUESTS));
}

/// A guest that connects to `at` and reads for [`PATIENCE`] at most. The limit is set before the
/// service can let the guest go: macOS refuses it, EINVAL, on a stream whose other end is closed.
fn guest(at: &Socket) -> UnixStream {
    let guest = UnixStream::connect(&at.0).unwrap();
    guest.set_read_timeout(Some(PATIENCE)).unwrap();
    guest
}

/// Every guest that waits is let go, its stream closed, and none is left for systemd to start the
/// service for again; with none waiting there is nothing to wait for.
#[test]
fn the_guests_that_wait_are_let_go_where_there_is_no_adapter() {
    let at = Socket::new();
    let listener = UnixListener::bind(&at.0).unwrap();
    let mut guests = [guest(&at), guest(&at)];
    assert_eq!(refuse(&listener).unwrap(), 2);
    for guest in &mut guests {
        assert_eq!(guest.read(&mut [0u8; 1]).unwrap(), 0);
    }
    assert_eq!(refuse(&listener).unwrap(), 0);
}

/// However the service fails, before it had its ends or later, no guest is left waiting in the
/// socket, which would start it again at once, and the failure stays one. An end that is no
/// failure leaves a guest that came meanwhile in the socket, which starts the service for it.
#[test]
fn a_failure_lets_the_waiting_guests_go() {
    let failed = || Err(std::io::Error::other("no /dev/vhci"));
    for death in [failed(), Ok(Death::RealGone), Ok(Death::Refused("why"))] {
        let at = Socket::new();
        let guests = UnixListener::bind(&at.0).unwrap();
        let mut waiting = [guest(&at), guest(&at)];
        let was = format!("{death:?}");
        assert_eq!(format!("{:?}", let_go_where_failed(&guests, death)), was);
        for guest in &mut waiting {
            assert_eq!(guest.read(&mut [0u8; 1]).unwrap(), 0, "{was}: let go");
        }
    }
    for death in [Death::Stopped, Death::Idle, Death::SwitchedOff] {
        let at = Socket::new();
        let guests = UnixListener::bind(&at.0).unwrap();
        let _waiting = UnixStream::connect(&at.0).unwrap();
        assert_eq!(let_go_where_failed(&guests, Ok(death)).unwrap(), death);
        guests.set_nonblocking(true).unwrap();
        assert!(guests.accept().is_ok(), "{death:?}: the guest still waits");
    }
}

/// The ready datagram reaches the socket NOTIFY_SOCKET names by its path, and without
/// NOTIFY_SOCKET nothing is sent.
#[test]
fn the_ready_datagram_reaches_notify_socket() {
    let at = Socket::new();
    let systemd = UnixDatagram::bind(&at.0).unwrap();
    systemd.set_read_timeout(Some(PATIENCE)).unwrap();
    notify_ready(Some(at.0.as_os_str())).unwrap();
    let mut heard = [0u8; 64];
    let n = systemd.recv(&mut heard).unwrap();
    assert_eq!(&heard[..n], READY);
    assert!(notify_ready(None).is_ok());
}

/// The ready datagram reaches the socket NOTIFY_SOCKET names in Linux's abstract namespace, its
/// name after the '@'.
#[cfg(target_os = "linux")]
#[test]
fn the_ready_datagram_reaches_an_abstract_notify_socket() {
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::net::SocketAddr;
    let name = format!("rvg-bt-notify-{}", std::process::id());
    let at = SocketAddr::from_abstract_name(name.as_bytes()).unwrap();
    let systemd = UnixDatagram::bind_addr(&at).unwrap();
    systemd.set_read_timeout(Some(PATIENCE)).unwrap();
    notify_ready(Some(OsStr::new(&format!("@{name}")))).unwrap();
    let mut heard = [0u8; 64];
    let n = systemd.recv(&mut heard).unwrap();
    assert_eq!(&heard[..n], READY);
}

/// SIGTERM, as systemd stops a service, is read from the stop end and does not end the process.
#[cfg(target_os = "linux")]
#[test]
fn a_stop_signal_is_read_and_ends_nothing() {
    let mut stop = std::fs::File::from(super::stop_signals().unwrap());
    let mut told = [0u8; 128];
    let none = stop.read(&mut told).unwrap_err();
    assert_eq!(none.kind(), std::io::ErrorKind::WouldBlock);
    // SAFETY: pthread_self is this thread, which lives; the signal is blocked in it, so it waits
    // for the descriptor's read.
    let sent = unsafe { libc::pthread_kill(libc::pthread_self(), libc::SIGTERM) };
    assert_eq!(sent, 0);
    assert_eq!(stop.read(&mut told).unwrap(), told.len());
    // struct signalfd_siginfo begins with the signal's number.
    assert_eq!(told[..4], libc::SIGTERM.to_ne_bytes());
}
