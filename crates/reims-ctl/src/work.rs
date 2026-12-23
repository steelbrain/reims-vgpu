//! What this process has under way: counted, so that whoever ends the process can wait for it (the
//! compactions of disks, the takes and restores of snapshots, the creates, and the suspends), and
//! how often it says how far it is.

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
