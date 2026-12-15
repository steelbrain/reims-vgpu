//! The arbiter over its three ends as file descriptors, in one thread, until A dies (R8). The
//! thread waits in poll(2) on R's end, H's, G's and a stop end, as long as the arbiter's next
//! deadline ([`Arbiter::deadline`]) lets it; it gives the arbiter each end's bytes as they come
//! and the time, and writes each end's packets as the end takes them.
//!
//! Every end is non-blocking, so an end whose peer stops reading never holds the others: each
//! end has at most one packet partly written, and the next is taken from the arbiter's queue for
//! the end only once that one is written whole. The arbiter's queue for each end
//! ([`crate::arbiter::OUT_BYTES`]) is the one place packets wait; past it, a packet is dropped
//! whole and counted. One read takes at most [`READ_BYTES`].
//!
//! The runner ends, A dying, where:
//! - the stop end closes or is written to ([`Death::Stopped`]): A was told to die, or whoever
//!   held the stop end died;
//! - R's end closes or fails ([`Death::RealGone`]): R is gone;
//! - the arbiter's init finds R cannot be shared ([`Death::Refused`]).
//!
//! Its ends then close, as they do when A's process dies: H's and G's peers read their end's
//! close, as a stack whose controller went away, and the kernel releases R's user channel,
//! closing R and handing it back to its own stack, whose init resets R (its links end:
//! net/bluetooth/hci_sock.c:934-952, hci_sync.c:3873). H's or G's end closing alone closes that
//! end, and the arbiter goes on; the packets for it go nowhere.
//!
//! A write to an end whose peer closed fails with EPIPE where SIGPIPE is ignored, as the Rust
//! runtime ignores it in every Rust program.

use std::fs::File;
use std::io::{self, ErrorKind, Read, Write};
use std::os::fd::{AsRawFd, OwnedFd};
use std::time::Instant;

use crate::arbiter::{Arbiter, End};

/// The most bytes one read takes from an end: one of the longest H4 packets (an ACL packet's
/// kind byte, 4-byte header and 65535-byte payload: volume 4, part E, 5.4.2).
pub const READ_BYTES: usize = 1 + 4 + 0xffff;

/// The kind counted when H's end closes while A lives.
pub const HOST_CLOSED: &str = "H's end closed: the host's packets go nowhere";

/// The kind counted when G's end closes while A lives.
pub const GUEST_CLOSED: &str = "G's end closed: the guest's packets go nowhere";

/// Why the runner ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Death {
    /// The stop end closed or was written to.
    Stopped,
    /// R's end closed or failed.
    RealGone,
    /// The arbiter's init found R could not be shared, for this reason ([`Arbiter::refused`]):
    /// the caller gives R back to the kernel.
    Refused(&'static str),
}

/// A's three ends: R's user channel, H's controller and G's stream.
#[derive(Debug)]
pub struct Ends {
    /// R's.
    pub real: OwnedFd,
    /// H's.
    pub host: OwnedFd,
    /// G's.
    pub guest: OwnedFd,
}

/// One end: its file, whether it is open, and the packet being written to it, with how much of
/// it went.
struct Port {
    end: End,
    file: File,
    open: bool,
    pending: Vec<u8>,
    sent: usize,
}

impl Port {
    /// `fd` as `end`, made non-blocking.
    fn new(end: End, fd: OwnedFd) -> io::Result<Port> {
        let file = File::from(fd);
        nonblocking(&file)?;
        Ok(Port {
            end,
            file,
            open: true,
            pending: Vec::new(),
            sent: 0,
        })
    }

    /// Whether a packet is partly written.
    fn writing(&self) -> bool {
        self.sent < self.pending.len()
    }

    /// Writes the end's packets until none waits or the end takes no more now: Err where the
    /// end failed.
    fn flush(&mut self, a: &mut Arbiter) -> io::Result<()> {
        if !self.open {
            while a.next_packet(self.end).is_some() {}
            return Ok(());
        }
        loop {
            if !self.writing() {
                let Some(packet) = a.next_packet(self.end) else {
                    return Ok(());
                };
                self.pending = packet;
                self.sent = 0;
            }
            let rest = self.pending.get(self.sent..).unwrap_or(&[]);
            match self.file.write(rest) {
                Ok(0) => return Err(ErrorKind::WriteZero.into()),
                Ok(n) => self.sent = self.sent.saturating_add(n),
                Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(()),
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }

    /// One read into `buf`: the bytes read, None where none came now, Err where the end closed
    /// or failed.
    fn read<'b>(&mut self, buf: &'b mut [u8]) -> io::Result<Option<&'b [u8]>> {
        match self.file.read(buf) {
            Ok(0) => Err(ErrorKind::UnexpectedEof.into()),
            Ok(n) => Ok(buf.get(..n)),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    /// The end closed while A lives: what it had partly written goes.
    fn close(&mut self) {
        self.open = false;
        self.pending.clear();
        self.sent = 0;
    }
}

/// Runs `a` over `ends` until A dies: see the module's documentation. Err where poll itself
/// failed.
pub fn run(a: &mut Arbiter, ends: Ends, stop: OwnedFd) -> io::Result<Death> {
    let start = origin();
    let mut ports = [
        Port::new(End::Real, ends.real)?,
        Port::new(End::Host, ends.host)?,
        Port::new(End::Guest, ends.guest)?,
    ];
    let mut buf = vec![0u8; READ_BYTES];
    loop {
        if let Some(why) = a.refused() {
            return Ok(Death::Refused(why));
        }
        for port in &mut ports {
            if port.flush(a).is_err() {
                if port.end == End::Real {
                    return Ok(Death::RealGone);
                }
                closed(a, port);
            }
        }
        let now = millis(start);
        let timeout = a.deadline().map_or(-1, |at| {
            let ms = at.saturating_sub(now);
            libc::c_int::try_from(ms).unwrap_or(libc::c_int::MAX)
        });
        let told = libc::pollfd {
            fd: stop.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let [r, h, g] = &ports;
        let mut fds = [told, poll_fd(r), poll_fd(h), poll_fd(g)];
        wait(&mut fds, timeout)?;
        let [stopped, ready @ ..] = fds.map(|f| f.revents != 0);
        if stopped {
            return Ok(Death::Stopped);
        }
        for (port, ready) in ports.iter_mut().zip(ready) {
            if !ready || !port.open {
                continue;
            }
            match port.read(&mut buf) {
                Ok(Some(bytes)) => a.input(port.end, bytes),
                Ok(None) => {}
                Err(_) if port.end == End::Real => return Ok(Death::RealGone),
                Err(_) => closed(a, port),
            }
        }
        a.at(millis(start));
    }
}

/// H's or G's end closed while A lives: counted, and the end's packets go nowhere after.
fn closed(a: &mut Arbiter, port: &mut Port) {
    if port.open {
        a.note(match port.end {
            End::Host => HOST_CLOSED,
            End::Real | End::Guest => GUEST_CLOSED,
        });
    }
    port.close();
}

/// The instant the runner's clock counts from: the arbiter's time ([`Arbiter::at`]) is the
/// milliseconds since it.
#[expect(
    clippy::disallowed_methods,
    reason = "the runner gives the arbiter its time: std's clock, read once, is its origin"
)]
fn origin() -> Instant {
    Instant::now()
}

/// The milliseconds since `start`.
fn millis(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// What poll waits for on `port`: its bytes, and room to write where a packet is partly
/// written; nothing once it closed.
fn poll_fd(port: &Port) -> libc::pollfd {
    let mut events = 0;
    if port.open {
        events |= libc::POLLIN;
        if port.writing() {
            events |= libc::POLLOUT;
        }
    }
    libc::pollfd {
        fd: if port.open { port.file.as_raw_fd() } else { -1 },
        events,
        revents: 0,
    }
}

/// Waits in poll(2) on `fds` for at most `timeout` milliseconds (-1: no limit). A signal ends
/// the wait as a timeout does.
fn wait(fds: &mut [libc::pollfd], timeout: libc::c_int) -> io::Result<()> {
    let n = libc::nfds_t::try_from(fds.len()).map_err(|_| ErrorKind::InvalidInput)?;
    // SAFETY: `fds` is an exclusively borrowed slice of `n` initialised pollfd structs, alive
    // for the whole call; poll reads their fd and events and writes their revents, and nothing
    // past them. A negative fd is one poll skips.
    let r = unsafe { libc::poll(fds.as_mut_ptr(), n, timeout) };
    if r < 0 {
        let e = io::Error::last_os_error();
        if e.kind() != ErrorKind::Interrupted {
            return Err(e);
        }
    }
    Ok(())
}

/// Makes `file` non-blocking: its other file status flags (append, async I/O, direct I/O) are
/// cleared, none of which A's ends use.
fn nonblocking(file: &File) -> io::Result<()> {
    // SAFETY: fcntl's F_SETFL takes an int and no pointer, and `file` owns its descriptor and
    // keeps it open for the whole call.
    let r = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) };
    if r < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
