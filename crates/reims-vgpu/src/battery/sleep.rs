//! The sleep of a source on Linux and macOS: until its time passed, its waker asked, or the
//! descriptor the host says its changes on can be read.

use std::io::{self, Read as _, Write as _};
use std::os::fd::{AsRawFd as _, RawFd};
use std::os::unix::net::UnixStream;
use std::time::Duration;

/// The sleeper's half.
pub(super) struct Sleeper(UnixStream);

/// The half that wakes it.
pub(crate) struct Waker(UnixStream);

/// A sleeper and its waker.
pub(super) fn pair() -> io::Result<(Sleeper, Waker)> {
    let (sleeper, waker) = UnixStream::pair()?;
    sleeper.set_nonblocking(true)?;
    waker.set_nonblocking(true)?;
    Ok((Sleeper(sleeper), Waker(waker)))
}

impl Waker {
    /// Ends the sleep in progress, else the next at once. Waits for nothing.
    pub(crate) fn wake(&self) {
        // A socket with no room holds a wake that was not taken yet.
        let _ = (&self.0).write(&[1]);
    }
}

impl Sleeper {
    /// Sleeps for `time` at most: whether `changes` can be read.
    pub(super) fn sleep(&self, time: Duration, changes: Option<RawFd>) -> bool {
        let entry = |fd| libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // One below 0 is looked at by no poll.
        let mut looked_at = [entry(self.0.as_raw_fd()), entry(changes.unwrap_or(-1))];
        let time = i32::try_from(time.as_millis()).unwrap_or(i32::MAX);
        // SAFETY: the array is live, and of the two entries given. A signal ends the sleep early,
        // which is a read too many.
        unsafe { libc::poll(looked_at.as_mut_ptr(), 2, time) };
        let mut wakes = [0; 64];
        while (&self.0).read(&mut wakes).is_ok_and(|read| read != 0) {}
        looked_at[1].revents & libc::POLLIN != 0
    }
}
