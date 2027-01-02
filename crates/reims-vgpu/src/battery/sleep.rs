//! The sleep of a source on Linux and macOS: until its time passed, its waker asked, or the
//! descriptor the host says its changes on can be read.

use std::io::{self, Read as _, Write as _};
use std::os::fd::{AsRawFd as _, RawFd};
use std::os::unix::net::UnixStream;
use std::time::Duration;

/// The sleeper's half.
pub(super) struct Sleeper(UnixStream);

/// The half that wakes it, which holds the sleeper's open too: a write to a socket whose other end
/// is closed ends a process that does not ignore `SIGPIPE`, and a sleeper may go first.
pub(crate) struct Waker {
    to: UnixStream,
    _sleeper: UnixStream,
}

/// A sleeper and its waker.
pub(super) fn pair() -> io::Result<(Sleeper, Waker)> {
    let (sleeper, waker) = UnixStream::pair()?;
    sleeper.set_nonblocking(true)?;
    waker.set_nonblocking(true)?;
    let waker = Waker {
        to: waker,
        _sleeper: sleeper.try_clone()?,
    };
    Ok((Sleeper(sleeper), waker))
}

impl Waker {
    /// Ends the sleep in progress, else the next at once. Waits for nothing.
    pub(crate) fn wake(&self) {
        // A socket with no room holds a wake that was not taken yet.
        let _ = (&self.to).write(&[1]);
    }
}

impl Sleeper {
    /// Sleeps for `time` at most: whether `changes` can be read and its waker did not ask. Where both
    /// came at once the waker goes first, as its wake is taken here, and `changes` ends the next
    /// sleep at once.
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
        let mut asked = false;
        while (&self.0).read(&mut wakes).is_ok_and(|read| read != 0) {
            asked = true;
        }
        !asked && looked_at[1].revents & libc::POLLIN != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A waker whose sleeper is gone writes to a socket that is still open. Closed, it would end a
    /// host in C, whose `SIGPIPE` is the default; a Rust test sees the write refused.
    #[test]
    fn a_waker_writes_to_no_closed_socket() {
        let (sleeper, waker) = pair().unwrap();
        drop(sleeper);
        assert_eq!((&waker.to).write(&[1]).unwrap(), 1);
    }

    /// A wake that comes together with a change of the host's is told, not taken for the change:
    /// most changes are another device's, after which the source sleeps on
    #[test]
    fn a_wake_beside_a_change_is_told() {
        let (sleeper, waker) = pair().unwrap();
        let (changes, mut host) = UnixStream::pair().unwrap();
        let changes = Some(changes.as_raw_fd());
        let long = Duration::from_secs(60);
        host.write_all(&[1]).unwrap();
        waker.wake();
        assert!(!sleeper.sleep(long, changes), "the wake was lost");
        assert!(sleeper.sleep(long, changes), "the change was lost");
    }
}
