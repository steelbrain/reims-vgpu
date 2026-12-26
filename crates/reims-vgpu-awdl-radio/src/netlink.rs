//! A netlink socket: requests to the kernel with their answers, and the events of its groups
//! (include/uapi/linux/netlink.h).

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::time::Duration;

use crate::serve::{after, now};

/// The kernel's answer to a request, an error's number or 0.
const ERROR: u16 = 2;
/// The end of a list.
const DONE: u16 = 3;
/// A request's flags: it is one, it wants its outcome told, and it asks for a list.
const REQUEST: u16 = 1;
const OUTCOME: u16 = 4;
/// The flags of a request for a list (NLM_F_DUMP).
pub const LIST: u16 = 0x300;
/// A message's head.
const HEAD: usize = 16;
/// More than the kernel puts into one datagram.
const DATAGRAM: usize = 1 << 16;
/// The longest an answer is waited for: a driver that hangs must not hang a guest's wait.
const WAITS: Duration = Duration::from_secs(5);
/// Groups are joined over this level and option (NETLINK_ADD_MEMBERSHIP).
const JOIN: libc::c_int = 1;

/// The socket.
pub struct Socket {
    fd: OwnedFd,
    number: u32,
}

/// The messages of one datagram, each its kind, its request's number and its body.
fn messages(mut bytes: &[u8]) -> impl Iterator<Item = (u16, u32, &[u8])> {
    std::iter::from_fn(move || {
        let len = usize::try_from(u32::from_ne_bytes(*bytes.first_chunk()?)).ok()?;
        let kind = u16::from_ne_bytes(*bytes.get(4..)?.first_chunk()?);
        let number = u32::from_ne_bytes(*bytes.get(8..)?.first_chunk()?);
        let body = bytes.get(HEAD..len)?;
        bytes = bytes.get(len.next_multiple_of(4)..).unwrap_or_default();
        Some((kind, number, body))
    })
}

fn checked(result: libc::c_int) -> io::Result<libc::c_int> {
    if result < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(result)
    }
}

impl Socket {
    /// One of the kernel's `protocol`.
    ///
    /// # Errors
    /// The kernel's.
    pub fn new(protocol: libc::c_int) -> io::Result<Socket> {
        let kind = libc::SOCK_RAW | libc::SOCK_CLOEXEC;
        // SAFETY: a call with no pointers.
        let fd = checked(unsafe { libc::socket(libc::AF_NETLINK, kind, protocol) })?;
        // SAFETY: the descriptor was just made, and nothing else has it.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        let waits = libc::timeval {
            tv_sec: libc::time_t::try_from(WAITS.as_secs()).unwrap_or(5),
            tv_usec: 0,
        };
        let len = u32::try_from(size_of_val(&waits)).unwrap_or(0);
        // SAFETY: the option's value is the live timeval of the length given.
        checked(unsafe {
            libc::setsockopt(
                fd.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_RCVTIMEO,
                (&raw const waits).cast(),
                len,
            )
        })?;
        Ok(Socket { fd, number: 0 })
    }

    /// For tests: one over a descriptor whose other end is the kernel.
    #[cfg(test)]
    pub fn made_up(fd: OwnedFd) -> Socket {
        Socket { fd, number: 0 }
    }

    /// Its descriptor, readable once events wait.
    pub fn fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// Takes part in the events of `group`.
    ///
    /// # Errors
    /// The kernel's.
    pub fn join(&self, group: u32) -> io::Result<()> {
        // SAFETY: the option's value is the live number of the length given.
        checked(unsafe {
            libc::setsockopt(
                self.fd(),
                libc::SOL_NETLINK,
                JOIN,
                (&raw const group).cast(),
                4,
            )
        })
        .map(drop)
    }

    /// Gives each event that waits to `each`, by its body, and says whether there were any. Some may
    /// have been lost, which the kernel tells as an error: that is one with an empty body.
    pub fn take(&self, mut each: impl FnMut(&[u8])) -> bool {
        let mut buffer = vec![0_u8; DATAGRAM];
        let mut any = false;
        loop {
            // SAFETY: the buffer is live and of the length given.
            let got = unsafe {
                libc::recv(
                    self.fd(),
                    buffer.as_mut_ptr().cast(),
                    buffer.len(),
                    libc::MSG_DONTWAIT,
                )
            };
            // More may wait after an error.
            if got <= 0 {
                if io::Error::last_os_error().raw_os_error() == Some(libc::ENOBUFS) {
                    any = true;
                    each(&[]);
                    continue;
                }
                return any;
            }
            any = true;
            let bytes = buffer.get(..usize::try_from(got).unwrap_or(0));
            messages(bytes.unwrap_or_default()).for_each(|(_, _, body)| each(body));
        }
    }

    /// Waits until `wanted` finds what it looks for in an event's body, for `wait` at the most.
    pub fn event<T>(&self, wait: Duration, wanted: impl Fn(&[u8]) -> Option<T>) -> Option<T> {
        let end = after(wait);
        let mut buffer = vec![0_u8; DATAGRAM];
        loop {
            let left = end.saturating_duration_since(now()).as_millis();
            let mut ready = libc::pollfd {
                fd: self.fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: the list is the one live entry.
            unsafe { libc::poll(&raw mut ready, 1, i32::try_from(left).unwrap_or(i32::MAX)) };
            // SAFETY: the buffer is live and of the length given.
            let got = unsafe {
                libc::recv(
                    self.fd(),
                    buffer.as_mut_ptr().cast(),
                    buffer.len(),
                    libc::MSG_DONTWAIT,
                )
            };
            let got = usize::try_from(got).unwrap_or(0);
            let bytes = buffer.get(..got).unwrap_or_default();
            if let Some(found) = messages(bytes).find_map(|(_, _, body)| wanted(body)) {
                return Some(found);
            }
            // Of those that came in time each is looked at, however late this is.
            if left == 0 && got == 0 {
                return None;
            }
        }
    }

    /// Asks the kernel for `body` with message kind `kind`, and gives each answer's body.
    ///
    /// # Errors
    /// The kernel's own answer, or that none came in time.
    pub fn ask(&mut self, kind: u16, flags: u16, body: &[u8]) -> io::Result<Vec<Vec<u8>>> {
        self.number = self.number.wrapping_add(1);
        let len = u32::try_from(body.len().saturating_add(HEAD)).unwrap_or(u32::MAX);
        let outcome = if flags == LIST { 0 } else { OUTCOME };
        let mut message = Vec::with_capacity(body.len().saturating_add(HEAD));
        message.extend(len.to_ne_bytes());
        message.extend(kind.to_ne_bytes());
        message.extend((flags | REQUEST | outcome).to_ne_bytes());
        message.extend(self.number.to_ne_bytes());
        message.extend([0; 4]);
        message.extend(body);
        // SAFETY: the message is live and of the length given. With no address it goes to the
        // kernel.
        let sent = unsafe { libc::send(self.fd(), message.as_ptr().cast(), message.len(), 0) };
        if sent < 0 {
            return Err(io::Error::last_os_error());
        }
        let mut answers = Vec::new();
        let mut buffer = vec![0_u8; DATAGRAM];
        loop {
            // SAFETY: the buffer is live and of the length given.
            let got = unsafe { libc::recv(self.fd(), buffer.as_mut_ptr().cast(), buffer.len(), 0) };
            let Ok(got) = usize::try_from(got) else {
                let e = io::Error::last_os_error();
                match e.kind() {
                    io::ErrorKind::Interrupted => continue,
                    io::ErrorKind::WouldBlock => return Err(io::ErrorKind::TimedOut.into()),
                    _ => return Err(e),
                }
            };
            for (kind, number, body) in messages(buffer.get(..got).unwrap_or_default()) {
                if number != self.number {
                    continue;
                }
                match kind {
                    ERROR | DONE => {
                        let code = body.first_chunk().copied().map_or(0, i32::from_ne_bytes);
                        return match code {
                            0 => Ok(answers),
                            code => Err(io::Error::from_raw_os_error(code.saturating_neg())),
                        };
                    }
                    _ => answers.push(body.to_vec()),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_datagram_s_messages_are_cut_at_their_lengths() {
        let mut b = Vec::new();
        for (kind, body) in [(7_u16, &[1_u8, 2, 3][..]), (3, &[0; 4])] {
            b.extend((HEAD as u32 + body.len() as u32).to_ne_bytes());
            b.extend(kind.to_ne_bytes());
            b.extend([0; 2]);
            b.extend(9_u32.to_ne_bytes());
            b.extend([0; 4]);
            b.extend(body);
            b.resize(b.len().next_multiple_of(4), 0);
        }
        let got: Vec<_> = messages(&b).collect();
        assert_eq!(got, [(7, 9, &[1, 2, 3][..]), (3, 9, &[0; 4][..])]);
        b[0] = 200;
        assert_eq!(messages(&b).count(), 0);
        assert_eq!(messages(&[0; 16]).count(), 0, "a length of nothing");
    }

    /// A program that was held up finds more than one.
    #[test]
    fn an_event_that_came_in_time_is_found_behind_others_however_late_it_is_looked_for() {
        let (ours, kernel) = std::os::unix::net::UnixDatagram::pair().unwrap();
        for command in [33_u8, 34] {
            let head = [20_u32, 16, 0, 0, u32::from_ne_bytes([command, 1, 0, 0])];
            kernel
                .send(head.map(u32::to_ne_bytes).as_flattened())
                .unwrap();
        }
        let events = Socket::made_up(ours.into());
        let wanted =
            |command: u8| move |body: &[u8]| (body.first() == Some(&command)).then_some(());
        assert_eq!(events.event(Duration::ZERO, wanted(34)), Some(()));
        assert_eq!(events.event(Duration::ZERO, wanted(34)), None);
    }

    #[test]
    fn the_kernel_answers_a_question_any_user_may_ask() {
        // The interfaces of this machine, its loopback among them (RTM_GETLINK).
        let mut socket = Socket::new(libc::NETLINK_ROUTE).unwrap();
        assert!(!socket.ask(18, LIST, &[0; 16]).unwrap().is_empty());
        // And refuses one it doesn't know.
        assert!(socket.ask(0x7fff, 0, &[0; 16]).is_err());
    }
}
