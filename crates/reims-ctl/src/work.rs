//! What this process has under way: counted, so that whoever ends the process can wait for it (the
//! compactions of disks, the takes and restores of snapshots, the creates, and the suspends), how
//! often it says how far it is, and how long it has waited ([`Waited`]).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// How many pieces of one kind of work run in this process.
pub struct Count(AtomicUsize);

/// One of them, while it is held ([`Count::one`]).
#[must_use]
pub struct Counted(&'static Count);

impl Count {
    pub const fn new() -> Count {
        Count(AtomicUsize::new(0))
    }

    /// Counts one more, until what it returns drops.
    pub fn one(&'static self) -> Counted {
        self.0.fetch_add(1, Ordering::SeqCst);
        Counted(self)
    }

    /// How many run.
    pub fn now(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }

    /// Waits up to `timeout` for all of them to end; whether they did.
    pub fn wait(&self, timeout: Duration) -> bool {
        let end = Instant::now() + timeout;
        while self.now() > 0 {
            if Instant::now() >= end {
                return false;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        true
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// How long a wait that looks again and again has lasted while the computer was awake. Windows'
/// `Instant` runs on while the computer sleeps, where Linux's and macOS's stop: a wait for a VM to
/// shut down would be over at the wake, in the middle of the guest's shutdown.
pub struct Waited {
    awake: Duration,
    looked: Instant,
}

impl Waited {
    /// The most the time between two looks counts, longer than a look and the pause after it: what
    /// is over it was the computer's sleep.
    const STEP: Duration = Duration::from_secs(1);

    /// A wait that starts now.
    pub fn new() -> Waited {
        Waited {
            awake: Duration::ZERO,
            looked: Instant::now(),
        }
    }

    /// Looks: how long the wait has lasted now.
    pub fn look(&mut self) -> Duration {
        self.look_at(Instant::now())
    }

    fn look_at(&mut self, now: Instant) -> Duration {
        let since = now.saturating_duration_since(self.looked);
        self.awake += since.min(Waited::STEP);
        self.looked = now;
        self.awake
    }
}

/// How far a step is, told at most once a second but for its first and its last.
#[derive(Default)]
pub struct Paced(Option<(u64, Instant)>);

impl Paced {
    /// Whether to say `at` now, the `last` there is or not: where it is the first, or another
    /// than was said last and that a second ago.
    pub fn due(&mut self, at: u64, last: bool) -> bool {
        let due = self.0.is_none_or(|(said, when)| {
            said != at && (last || when.elapsed() >= Duration::from_secs(1))
        });
        if due {
            self.0 = Some((at, Instant::now()));
        }
        due
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sleep of an hour between two looks of a wait counts for a second of it, and the looks
    /// while the computer is awake count whole.
    #[test]
    fn a_wait_does_not_count_the_computers_sleep() {
        let mut waited = Waited::new();
        let start = waited.looked;
        let at = |ms| start + Duration::from_millis(ms);
        assert_eq!(waited.look_at(at(0)), Duration::ZERO);
        assert_eq!(waited.look_at(at(300)), Duration::from_millis(300));
        assert_eq!(waited.look_at(at(900)), Duration::from_millis(900));
        const HOUR: u64 = 3_600_000;
        assert_eq!(waited.look_at(at(900 + HOUR)), Duration::from_millis(1900));
        assert_eq!(waited.look_at(at(1200 + HOUR)), Duration::from_millis(2200));
    }
}
