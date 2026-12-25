//! Unix sockets on Windows (AF_UNIX, in Winsock since Windows 10 1803), which QEMU's `-qmp unix:`
//! listens on there too: the connection QMP takes, as std's `UnixStream` is on macOS and Linux,
//! and, for tests, a listener.
//!
//! A read asks `select` first, [`ASK_AGAIN`] at most at a time, and calls `recv` once there is
//! something to read or the other side has closed. A `recv` that blocks can sleep through the
//! close: where the other side closes just as `recv` starts, Windows marks the socket, so a
//! `select` or a `recv` after it answers at once, and leaves the one under way asleep for good.
//! Measured on Windows 11 (10.0.26300) and Windows Server 2025 (10.0.26100), with 8 clients closing
//! one connection after another: 53 of 324,913 closes were missed by a `recv` that blocks, more of
//! them where the client calls `shutdown` first, and none of 1,028,320 by a server that asks
//! `select` and waits on an event, as QEMU does.

use std::io;
use std::os::windows::io::{AsRawSocket, FromRawSocket, OwnedSocket};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};
use windows_sys::Win32::Networking::WinSock as ws;

/// Starts Winsock for this process, once; it stays started until the process ends.
fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        // SAFETY: an all-zero WSADATA is valid, and WSAStartup fills it.
        unsafe {
            let mut data: ws::WSADATA = std::mem::zeroed();
            ws::WSAStartup(0x0202, &mut data);
        }
    });
}

fn last_error() -> io::Error {
    // SAFETY: WSAGetLastError has no preconditions.
    io::Error::from_raw_os_error(unsafe { ws::WSAGetLastError() })
}

/// `path` as a Unix socket's address: its UTF-8, NUL-terminated, in `sun_path`'s 108 bytes.
fn address(path: &Path) -> io::Result<ws::SOCKADDR_UN> {
    let bytes = path
        .to_str()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "a socket's path is UTF-8"))?
        .as_bytes();
    let mut a = ws::SOCKADDR_UN {
        sun_family: ws::AF_UNIX,
        sun_path: [0; 108],
    };
    if bytes.len() >= a.sun_path.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a socket's path is shorter than 108 bytes",
        ));
    }
    for (to, from) in a.sun_path.iter_mut().zip(bytes) {
        *to = *from as i8;
    }
    Ok(a)
}

/// A new Unix stream socket, which no process this one starts inherits. Winsock's `socket`
/// makes one that every new process inherits, and std's `Command` lets a new process inherit
/// each inheritable handle of its parent: a QMP connection open while any thread of reims-ctl
/// started a program would stay open in that program after reims-ctl closed it, until the
/// program ended, and QEMU, which answers one QMP client at a time (qmp.rs), would answer no
/// other meanwhile. The flags are `socket`'s own, WSA_FLAG_OVERLAPPED, which the socket's
/// timeouts need, and WSA_FLAG_NO_HANDLE_INHERIT.
fn socket() -> io::Result<OwnedSocket> {
    start();
    // SAFETY: WSASocketW has no preconditions with no protocol info; INVALID_SOCKET is its
    // failure.
    let s = unsafe {
        ws::WSASocketW(
            i32::from(ws::AF_UNIX),
            ws::SOCK_STREAM,
            0,
            std::ptr::null(),
            0,
            ws::WSA_FLAG_OVERLAPPED | ws::WSA_FLAG_NO_HANDLE_INHERIT,
        )
    };
    if s == ws::INVALID_SOCKET {
        return Err(last_error());
    }
    // SAFETY: s is a new socket that nothing else owns.
    Ok(unsafe { OwnedSocket::from_raw_socket(s as _) })
}

fn raw(s: &OwnedSocket) -> ws::SOCKET {
    s.as_raw_socket() as ws::SOCKET
}

/// How long a read waits before it asks again whether there is something to read (the module's
/// doc).
const ASK_AGAIN: Duration = Duration::from_millis(250);

/// A connection's socket.
struct Connected {
    socket: OwnedSocket,
    /// The reads' timeout in ms, 0 for none.
    read_timeout: AtomicU32,
}

/// A connection to a Unix socket. Its clones share the socket, which closes when the last drops.
pub struct UnixStream(Arc<Connected>);

impl UnixStream {
    /// A connection to the socket at `path`. Windows refuses one to a path that holds nothing as
    /// it does one to a socket that nobody listens on (WSAECONNREFUSED); here the first is
    /// `NotFound`, as on Linux and macOS.
    pub fn connect(path: &Path) -> io::Result<UnixStream> {
        let a = address(path)?;
        let s = socket()?;
        // SAFETY: a is a SOCKADDR_UN of the size given, alive for the call.
        let r = unsafe {
            ws::connect(
                raw(&s),
                (&a as *const ws::SOCKADDR_UN).cast(),
                std::mem::size_of::<ws::SOCKADDR_UN>() as i32,
            )
        };
        if r != 0 {
            let refused = last_error();
            return Err(match std::fs::symlink_metadata(path) {
                Err(none) if none.kind() == io::ErrorKind::NotFound => none,
                _ => refused,
            });
        }
        Ok(UnixStream::of(s))
    }

    fn of(socket: OwnedSocket) -> UnixStream {
        UnixStream(Arc::new(Connected {
            socket,
            read_timeout: AtomicU32::new(0),
        }))
    }

    /// A timeout of `t` in ms: 0, none, where None, and, as std refuses it on Unix, not 0.
    fn timeout(t: Option<Duration>) -> io::Result<u32> {
        match t {
            None => Ok(0),
            Some(d) if d.is_zero() => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot set a 0 duration timeout",
            )),
            Some(d) => Ok(d.as_millis().clamp(1, u128::from(u32::MAX)) as u32),
        }
    }

    pub fn set_read_timeout(&self, t: Option<Duration>) -> io::Result<()> {
        let ms = Self::timeout(t)?;
        self.0.read_timeout.store(ms, Ordering::Relaxed);
        Ok(())
    }

    pub fn set_write_timeout(&self, t: Option<Duration>) -> io::Result<()> {
        let ms = Self::timeout(t)?;
        // SAFETY: the option's value is a u32 of milliseconds, alive for the call.
        let r = unsafe {
            ws::setsockopt(
                raw(&self.0.socket),
                ws::SOL_SOCKET,
                ws::SO_SNDTIMEO,
                (&ms as *const u32).cast(),
                4,
            )
        };
        if r != 0 { Err(last_error()) } else { Ok(()) }
    }

    /// Waits until there is something to read or the other side has closed; an error at the
    /// reads' timeout, WSAETIMEDOUT, as `recv` gives.
    fn readable(&self) -> io::Result<()> {
        let limit = match self.0.read_timeout.load(Ordering::Relaxed) {
            0 => None,
            ms => Some(Duration::from_millis(ms.into())),
        };
        let since = Instant::now();
        loop {
            let left = limit.map(|l| l.saturating_sub(since.elapsed()));
            let wait = left.map_or(ASK_AGAIN, |l| l.min(ASK_AGAIN));
            let mut set = ws::FD_SET {
                fd_count: 1,
                fd_array: [0; 64],
            };
            set.fd_array[0] = raw(&self.0.socket);
            let wait = ws::TIMEVAL {
                tv_sec: 0,
                tv_usec: wait.as_micros() as i32,
            };
            // SAFETY: the set names one open socket, and it and the timeout are alive for the
            // call; Winsock takes no first argument.
            let n = unsafe {
                ws::select(
                    0,
                    &mut set,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &wait,
                )
            };
            match n {
                n if n < 0 => return Err(last_error()),
                0 if left.is_some_and(|l| l <= ASK_AGAIN) => {
                    return Err(io::Error::from_raw_os_error(ws::WSAETIMEDOUT));
                }
                0 => {}
                _ => return Ok(()),
            }
        }
    }

    pub fn try_clone(&self) -> io::Result<UnixStream> {
        Ok(UnixStream(self.0.clone()))
    }
}

impl io::Read for UnixStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.readable()?;
        let len = buf.len().min(i32::MAX as usize) as i32;
        // SAFETY: buf holds `len` bytes or more.
        let n = unsafe { ws::recv(raw(&self.0.socket), buf.as_mut_ptr(), len, 0) };
        if n < 0 {
            Err(last_error())
        } else {
            Ok(n as usize)
        }
    }
}

impl io::Write for UnixStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let len = buf.len().min(i32::MAX as usize) as i32;
        // SAFETY: buf holds `len` bytes or more.
        let n = unsafe { ws::send(raw(&self.0.socket), buf.as_ptr(), len, 0) };
        if n < 0 {
            Err(last_error())
        } else {
            Ok(n as usize)
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A Unix socket listening at a path, as std's `UnixListener` on macOS and Linux.
pub struct UnixListener(OwnedSocket);

impl UnixListener {
    pub fn bind(path: impl AsRef<Path>) -> io::Result<UnixListener> {
        let a = address(path.as_ref())?;
        let s = socket()?;
        // SAFETY: a is a SOCKADDR_UN of the size given, alive for the call.
        let bound = unsafe {
            ws::bind(
                raw(&s),
                (&a as *const ws::SOCKADDR_UN).cast(),
                std::mem::size_of::<ws::SOCKADDR_UN>() as i32,
            )
        };
        // SAFETY: listen on the socket this function holds.
        if bound != 0 || unsafe { ws::listen(raw(&s), ws::SOMAXCONN as i32) } != 0 {
            return Err(last_error());
        }
        Ok(UnixListener(s))
    }

    pub fn accept(&self) -> io::Result<UnixStream> {
        // SAFETY: no address is asked for.
        let s = unsafe { ws::accept(raw(&self.0), std::ptr::null_mut(), std::ptr::null_mut()) };
        if s == ws::INVALID_SOCKET {
            return Err(last_error());
        }
        // SAFETY: s is a new socket that nothing else owns.
        Ok(UnixStream::of(unsafe {
            OwnedSocket::from_raw_socket(s as _)
        }))
    }

    pub fn incoming(&self) -> impl Iterator<Item = io::Result<UnixStream>> + '_ {
        std::iter::repeat_with(move || self.accept())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    /// A read under way ends as the other side closes, however close the two are: of 20,000
    /// connections, each closed the moment its answer was read, as [`crate::qmp::Qmp`] closes
    /// its own, every read of the server's after the answer ends with the close. A `recv` that
    /// blocks missed about three of as many (the module's doc).
    #[test]
    fn a_read_sees_every_close() {
        const EACH: usize = 2500;
        let dir = crate::testenv::SocketDir::new("socket-closes");
        let missed: Vec<String> = std::thread::scope(|threads| {
            let servers: Vec<_> = (0..8)
                .map(|n| {
                    let path = dir.0.join(format!("{n}.sock"));
                    let listener = UnixListener::bind(&path).unwrap();
                    threads.spawn(move || {
                        for _ in 0..EACH {
                            let mut c = UnixStream::connect(&path).unwrap();
                            c.write_all(b"?").unwrap();
                            c.read_exact(&mut [0]).unwrap();
                        }
                    });
                    threads.spawn(move || {
                        let mut missed = Vec::new();
                        for (n, c) in listener.incoming().take(EACH).enumerate() {
                            let mut c = c.unwrap();
                            c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                            c.read_exact(&mut [0]).unwrap();
                            c.write_all(b"!").unwrap();
                            match c.read(&mut [0]) {
                                Ok(0) => {}
                                other => missed.push(format!("close {n}: {other:?}")),
                            }
                        }
                        missed
                    })
                })
                .collect();
            servers
                .into_iter()
                .flat_map(|s| s.join().unwrap())
                .collect()
        });
        assert!(missed.is_empty(), "{missed:?}");
    }

    /// A read with a timeout ends at it, sooner or later than [`ASK_AGAIN`], and one without
    /// waits for what comes.
    #[test]
    fn a_read_ends_at_its_timeout() {
        let dir = crate::testenv::SocketDir::new("socket-timeout");
        let path = dir.0.join("s.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let mut c = UnixStream::connect(&path).unwrap();
        let mut held = listener.accept().unwrap();
        for ms in [50, 600] {
            let (t, since) = (Duration::from_millis(ms), Instant::now());
            c.set_read_timeout(Some(t)).unwrap();
            let e = c.read(&mut [0]).unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::TimedOut, "{e}");
            let took = since.elapsed();
            assert!(took + Duration::from_millis(20) >= t, "{took:?}");
        }
        c.set_read_timeout(None).unwrap();
        let late = std::thread::spawn(move || {
            std::thread::sleep(ASK_AGAIN * 2);
            held.write_all(b"!").unwrap();
        });
        c.read_exact(&mut [0]).unwrap();
        late.join().unwrap();
    }
}
