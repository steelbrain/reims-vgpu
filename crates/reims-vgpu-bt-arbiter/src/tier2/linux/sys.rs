//! The Linux calls of tier 2's guest init: its mounts and module loads, the guest's power-off,
//! the kernel's Bluetooth sockets (mgmt, the monitor channel with its stamps, an LE ATT channel),
//! the 16550 attached as an H4 controller, the clock and the guest's stolen time.

use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::{self, ErrorKind, Read};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

/// BTPROTO_L2CAP (include/net/bluetooth/bluetooth.h).
const BTPROTO_L2CAP: libc::c_int = 0;
/// BTPROTO_HCI.
const BTPROTO_HCI: libc::c_int = 1;
/// HCI_DEV_NONE (include/net/bluetooth/hci_sock.h): a socket of no one controller.
const NO_DEVICE: u16 = 0xffff;
/// HCI_CHANNEL_MONITOR: every controller's packets, read-only, stamped.
pub const MONITOR: u16 = 2;
/// HCI_CHANNEL_CONTROL: mgmt.
pub const CONTROL: u16 = 3;
/// The ATT fixed channel's CID.
const ATT_CID: u16 = 0x0004;
/// N_HCI (include/uapi/linux/tty.h): the line discipline of a UART controller.
const N_HCI: libc::c_int = 15;
/// HCIUARTSETPROTO, _IOW('U', 200, int) (drivers/bluetooth/hci_uart.h).
const HCIUARTSETPROTO: libc::Ioctl = 0x4004_55c8;
/// HCI_UART_H4: the protocol of plain H4 framing.
const HCI_UART_H4: libc::c_int = 0;

/// struct sockaddr_hci.
#[repr(C)]
struct SockaddrHci {
    family: libc::sa_family_t,
    dev: u16,
    channel: u16,
}

/// struct sockaddr_l2 (include/net/bluetooth/l2cap.h).
#[repr(C)]
struct SockaddrL2 {
    family: libc::sa_family_t,
    psm: u16,
    address: [u8; 6],
    cid: u16,
    kind: u8,
}

/// The error of a call that returned `r` below zero.
fn check(r: libc::c_int) -> io::Result<libc::c_int> {
    if r < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(r)
    }
}

/// A path as a C string.
fn c(path: &str) -> io::Result<CString> {
    CString::new(path).map_err(|_| io::Error::from(ErrorKind::InvalidInput))
}

/// The wall clock in nanoseconds (CLOCK_REALTIME): the clock the kernel stamps the monitor
/// channel's packets with, so the radio's own stamps compare with them.
pub fn now() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a live timespec clock_gettime writes and does not keep.
    unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &raw mut ts) };
    nanos(&ts)
}

/// A timespec in nanoseconds.
fn nanos(ts: &libc::timespec) -> u64 {
    let s = u64::try_from(ts.tv_sec).unwrap_or(0);
    let n = u64::try_from(ts.tv_nsec).unwrap_or(0);
    s.saturating_mul(1_000_000_000).saturating_add(n)
}

/// Mounts `fstype` at `target`, making the directory first.
pub fn mount(fstype: &str, target: &str) -> io::Result<()> {
    std::fs::create_dir_all(target)?;
    let (s, t, f) = (c(fstype)?, c(target)?, c(fstype)?);
    // SAFETY: the three are live C strings for the whole call, the data pointer is null, and
    // mount keeps none of them.
    check(unsafe { libc::mount(s.as_ptr(), t.as_ptr(), f.as_ptr(), 0, std::ptr::null()) })?;
    Ok(())
}

/// Loads the module at `path`, an uncompressed .ko: Ok where it was already loaded.
pub fn load_module(path: &Path) -> io::Result<()> {
    let file = File::open(path)?;
    let params = c("")?;
    // SAFETY: finit_module takes the module's open descriptor, a live C string of parameters and
    // flags; it reads the file and keeps none of them.
    let r = unsafe { libc::syscall(libc::SYS_finit_module, file.as_raw_fd(), params.as_ptr(), 0) };
    if r < 0 {
        let e = io::Error::last_os_error();
        if e.raw_os_error() != Some(libc::EEXIST) {
            return Err(e);
        }
    }
    Ok(())
}

/// Powers the guest off: its disks synced first (it has none but its initramfs).
pub fn power_off() {
    // SAFETY: sync and reboot take no pointer; reboot with RB_POWER_OFF does not return on
    // success, and the guest has nothing left to run.
    unsafe {
        libc::sync();
        libc::reboot(libc::RB_POWER_OFF);
    }
}

/// A socket on HCI channel `channel` for no one controller: mgmt ([`CONTROL`]) or the monitor
/// channel ([`MONITOR`]).
pub fn hci_socket(channel: u16) -> io::Result<OwnedFd> {
    let family = libc::sa_family_t::try_from(libc::AF_BLUETOOTH)
        .map_err(|_| io::Error::from(ErrorKind::InvalidInput))?;
    let len = libc::socklen_t::try_from(size_of::<SockaddrHci>())
        .map_err(|_| io::Error::from(ErrorKind::InvalidInput))?;
    // SAFETY: socket takes three ints.
    let raw = check(unsafe {
        libc::socket(
            libc::AF_BLUETOOTH,
            libc::SOCK_RAW | libc::SOCK_CLOEXEC,
            BTPROTO_HCI,
        )
    })?;
    // SAFETY: `raw` is the descriptor socket just made, owned by nothing else.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    let address = SockaddrHci {
        family,
        dev: NO_DEVICE,
        channel,
    };
    // SAFETY: `address` is a live sockaddr_hci of `len` bytes, read during the call only.
    check(unsafe { libc::bind(fd.as_raw_fd(), (&raw const address).cast(), len) })?;
    if channel == MONITOR {
        let on: libc::c_int = 1;
        let size = libc::socklen_t::try_from(size_of::<libc::c_int>())
            .map_err(|_| io::Error::from(ErrorKind::InvalidInput))?;
        // SAFETY: `on` is a live int of `size` bytes, read during the call only.
        check(unsafe {
            libc::setsockopt(
                fd.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_TIMESTAMPNS,
                (&raw const on).cast(),
                size,
            )
        })?;
    }
    Ok(fd)
}

/// Waits at most `ms` milliseconds for `fd` to be readable: false where it was not.
pub fn readable(fd: RawFd, ms: u64) -> io::Result<bool> {
    let mut p = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    let timeout = libc::c_int::try_from(ms).unwrap_or(libc::c_int::MAX);
    // SAFETY: `p` is one live pollfd poll reads and writes during the call only.
    let r = unsafe { libc::poll(&raw mut p, 1, timeout) };
    if r < 0 {
        let e = io::Error::last_os_error();
        if e.kind() == ErrorKind::Interrupted {
            return Ok(false);
        }
        return Err(e);
    }
    Ok(r > 0)
}

/// One read of `fd` into `buf`, with the kernel's stamp of it (SO_TIMESTAMPNS, in nanoseconds;
/// 0 where it gave none).
pub fn read_stamped(fd: RawFd, buf: &mut [u8]) -> io::Result<(usize, u64)> {
    let mut iov = libc::iovec {
        iov_base: buf.as_mut_ptr().cast(),
        iov_len: buf.len(),
    };
    let mut control = [0u64; 16];
    // SAFETY: an all-zero msghdr is a valid empty one.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &raw mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control.as_mut_ptr().cast();
    msg.msg_controllen = size_of_val(&control);
    // SAFETY: `msg` points at `iov` (over `buf`) and `control`, all live and exclusively
    // borrowed for the call, which writes within their lengths.
    let n = unsafe { libc::recvmsg(fd, &raw mut msg, 0) };
    if n < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut stamp = 0;
    // SAFETY: `msg` is the header recvmsg filled; CMSG_FIRSTHDR and CMSG_NXTHDR walk its control
    // buffer, still live, and give null past its end.
    let mut h = unsafe { libc::CMSG_FIRSTHDR(&raw const msg) };
    while !h.is_null() {
        // SAFETY: `h` is a control message header inside `control`, as CMSG_FIRSTHDR or
        // CMSG_NXTHDR gave it.
        let (level, kind) = unsafe { ((*h).cmsg_level, (*h).cmsg_type) };
        if level == libc::SOL_SOCKET && kind == libc::SCM_TIMESTAMPNS {
            // SAFETY: an SCM_TIMESTAMPNS message's data is one timespec, read unaligned from
            // inside `control`.
            let ts: libc::timespec = unsafe { std::ptr::read_unaligned(libc::CMSG_DATA(h).cast()) };
            stamp = nanos(&ts);
        }
        // SAFETY: as for CMSG_FIRSTHDR above.
        h = unsafe { libc::CMSG_NXTHDR(&raw const msg, h) };
    }
    Ok((usize::try_from(n).unwrap_or(0), stamp))
}

/// An LE ATT channel from the controller whose address is `local` to `peer`, of mgmt's address
/// type `kind`, as BlueZ opens one to a device's GATT: it makes the link where there is none, and
/// holds it while open. Its connect waits at most 10 s.
pub fn att(local: [u8; 6], peer: [u8; 6], kind: u8) -> io::Result<File> {
    let family = libc::sa_family_t::try_from(libc::AF_BLUETOOTH)
        .map_err(|_| io::Error::from(ErrorKind::InvalidInput))?;
    let len = libc::socklen_t::try_from(size_of::<SockaddrL2>())
        .map_err(|_| io::Error::from(ErrorKind::InvalidInput))?;
    // SAFETY: socket takes three ints.
    let raw = check(unsafe {
        libc::socket(
            libc::AF_BLUETOOTH,
            libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC,
            BTPROTO_L2CAP,
        )
    })?;
    // SAFETY: `raw` is the descriptor socket just made, owned by nothing else.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    let wait = libc::timeval {
        tv_sec: 10,
        tv_usec: 0,
    };
    let size = libc::socklen_t::try_from(size_of::<libc::timeval>())
        .map_err(|_| io::Error::from(ErrorKind::InvalidInput))?;
    // SAFETY: `wait` is a live timeval of `size` bytes, read during the call only.
    check(unsafe {
        libc::setsockopt(
            fd.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_SNDTIMEO,
            (&raw const wait).cast(),
            size,
        )
    })?;
    let at = |address: [u8; 6], kind: u8| SockaddrL2 {
        family,
        psm: 0,
        address,
        cid: ATT_CID,
        kind,
    };
    let me = at(local, 0x01);
    // SAFETY: `me` is a live sockaddr_l2 of `len` bytes, read during the call only.
    check(unsafe { libc::bind(fd.as_raw_fd(), (&raw const me).cast(), len) })?;
    let them = at(peer, kind);
    // SAFETY: as for the bind.
    check(unsafe { libc::connect(fd.as_raw_fd(), (&raw const them).cast(), len) })?;
    Ok(File::from(fd))
}

/// The 16550 at `tty` attached as an H4 controller: raw at 115200 baud with no flow control,
/// then the HCI line discipline and the H4 protocol; the kernel registers the controller, whose
/// parent is the UART's device. It stays while the returned file is open.
pub fn attach_h4(tty: &str) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NOCTTY)
        .open(tty)?;
    let fd = file.as_raw_fd();
    // SAFETY: an all-zero termios is a valid one for tcgetattr to fill.
    let mut t: libc::termios = unsafe { std::mem::zeroed() };
    // SAFETY: `t` is a live termios the calls read and write; `fd` is open.
    unsafe {
        check(libc::tcgetattr(fd, &raw mut t))?;
        libc::cfmakeraw(&raw mut t);
        check(libc::cfsetispeed(&raw mut t, libc::B115200))?;
        check(libc::cfsetospeed(&raw mut t, libc::B115200))?;
    }
    t.c_cflag |= libc::CLOCAL | libc::CREAD;
    t.c_cflag &= !libc::CRTSCTS;
    // SAFETY: as above.
    check(unsafe { libc::tcsetattr(fd, libc::TCSANOW, &raw const t) })?;
    let ldisc: libc::c_int = N_HCI;
    // SAFETY: TIOCSETD reads one int from the live `ldisc`.
    check(unsafe { libc::ioctl(fd, libc::TIOCSETD, &raw const ldisc) })?;
    // SAFETY: HCIUARTSETPROTO takes the protocol as its integer argument.
    check(unsafe { libc::ioctl(fd, HCIUARTSETPROTO, HCI_UART_H4) })?;
    Ok(file)
}

/// The guest's stolen time so far, in clock ticks: the time its vCPUs wanted to run while the
/// host ran something else (/proc/stat's first line, its eighth number); None where it cannot
/// be read.
pub fn stolen() -> Option<u64> {
    let mut s = String::new();
    File::open("/proc/stat")
        .and_then(|mut f| f.read_to_string(&mut s))
        .ok()?;
    s.lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(8))
        .and_then(|v| v.parse().ok())
}

/// The kernel's log lines so far, their text only, read once from /dev/kmsg.
pub fn kernel_lines() -> Vec<String> {
    let Ok(mut kmsg) = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open("/dev/kmsg")
    else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut buf = vec![0u8; 8192];
    // Each read gives one record; EAGAIN ends them (EPIPE, a record overwritten, is skipped).
    loop {
        match kmsg.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let Some(record) = buf.get(..n) else { break };
                let line = String::from_utf8_lossy(record);
                // The message, without the record's dictionary lines (" SUBSYSTEM=...").
                let text = line.split_once(';').map_or(&*line, |(_, t)| t);
                out.push(
                    text.lines()
                        .next()
                        .unwrap_or_default()
                        .trim_end()
                        .to_owned(),
                );
            }
            Err(e) if e.raw_os_error() == Some(libc::EPIPE) => {}
            Err(_) => break,
        }
    }
    out
}

/// A listening LE ATT channel of any of the kernel's controllers, for peers its links reach
/// under an LE public own address, as BlueZ listens for every device's GATT: the kernel gives
/// each new LE link a channel of it, which holds the link while open.
pub fn att_listen() -> io::Result<OwnedFd> {
    let family = libc::sa_family_t::try_from(libc::AF_BLUETOOTH)
        .map_err(|_| io::Error::from(ErrorKind::InvalidInput))?;
    let len = libc::socklen_t::try_from(size_of::<SockaddrL2>())
        .map_err(|_| io::Error::from(ErrorKind::InvalidInput))?;
    // SAFETY: socket takes three ints.
    let raw = check(unsafe {
        libc::socket(
            libc::AF_BLUETOOTH,
            libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC,
            BTPROTO_L2CAP,
        )
    })?;
    // SAFETY: `raw` is the descriptor socket just made, owned by nothing else.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    let any = SockaddrL2 {
        family,
        psm: 0,
        address: [0; 6],
        cid: ATT_CID,
        kind: 0x01,
    };
    // SAFETY: `any` is a live sockaddr_l2 of `len` bytes, read during the call only.
    check(unsafe { libc::bind(fd.as_raw_fd(), (&raw const any).cast(), len) })?;
    // SAFETY: listen takes the open descriptor and a backlog.
    check(unsafe { libc::listen(fd.as_raw_fd(), 256) })?;
    Ok(fd)
}

/// The next channel a listening socket was given.
pub fn accept(fd: RawFd) -> io::Result<OwnedFd> {
    // SAFETY: accept4 with null address pointers writes nothing but the new descriptor.
    let raw = check(unsafe {
        libc::accept4(
            fd,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            libc::SOCK_CLOEXEC,
        )
    })?;
    // SAFETY: `raw` is the descriptor accept4 just made, owned by nothing else.
    Ok(unsafe { OwnedFd::from_raw_fd(raw) })
}

/// Waits at most `ms` milliseconds for any of `fds` to be readable or to end: for each, whether
/// it was.
pub fn ready(fds: &[RawFd], ms: u64) -> io::Result<Vec<bool>> {
    let mut polled: Vec<libc::pollfd> = fds
        .iter()
        .map(|fd| libc::pollfd {
            fd: *fd,
            events: libc::POLLIN,
            revents: 0,
        })
        .collect();
    let n = libc::nfds_t::try_from(polled.len()).unwrap_or(0);
    let timeout = libc::c_int::try_from(ms).unwrap_or(libc::c_int::MAX);
    // SAFETY: `polled` is `n` live pollfds poll reads and writes during the call only.
    let r = unsafe { libc::poll(polled.as_mut_ptr(), n, timeout) };
    if r < 0 {
        let e = io::Error::last_os_error();
        if e.kind() == ErrorKind::Interrupted {
            return Ok(vec![false; fds.len()]);
        }
        return Err(e);
    }
    Ok(polled.iter().map(|p| p.revents != 0).collect())
}
