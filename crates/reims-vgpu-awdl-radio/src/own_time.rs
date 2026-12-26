//! The time that a thread had, by a clock that stands while the computer gives its threads none.
//!
//! A computer short of memory or of processor time may hold a whole program up for seconds, and in a
//! command to a Wi-Fi card that looks as if the card didn't answer. A second thread that only sleeps
//! tells the two apart: it needs no card, so what it wakes too late by was the computer's doing.

use std::io;
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use crate::serve::now;

/// How long the second thread sleeps.
const SLEEPS: Duration = Duration::from_millis(50);
/// What it may wake later by with nothing wrong.
const LATE: Duration = Duration::from_millis(10);

/// The clock. It is right while the second thread looks at it, which it does for as long as somebody has it.
#[derive(Debug)]
pub struct OwnTime {
    begins: Instant,
    /// When the second thread last woke, and what was lost until then.
    woke: Mutex<(Instant, Duration)>,
}

impl OwnTime {
    /// From now on.
    ///
    /// # Errors
    /// There is no second thread, so nothing would tell the two apart.
    pub fn begin() -> io::Result<Arc<OwnTime>> {
        let time = Arc::new(OwnTime::at(now()));
        let its = Arc::downgrade(&time);
        #[allow(
            clippy::disallowed_types,
            reason = "it calls no driver of a graphics card's"
        )]
        let thread = std::thread::Builder::new().name("reims-vgpu.awdl-time".into());
        thread.spawn(move || {
            while let Some(time) = Weak::upgrade(&its) {
                time.wakes(now());
                drop(time);
                std::thread::sleep(SLEEPS);
            }
        })?;
        Ok(time)
    }

    fn at(begins: Instant) -> OwnTime {
        OwnTime {
            begins,
            woke: Mutex::new((begins, Duration::ZERO)),
        }
    }

    /// What was lost until `now`. The second thread may just be held up too.
    fn lost(woke: (Instant, Duration), now: Instant) -> Duration {
        let (last, lost) = woke;
        let late = now.saturating_duration_since(last).saturating_sub(SLEEPS);
        if late > LATE {
            lost.saturating_add(late)
        } else {
            lost
        }
    }

    /// The second thread is awake at `now`.
    fn wakes(&self, now: Instant) {
        let mut woke = self.woke.lock().unwrap_or_else(PoisonError::into_inner);
        *woke = (now, OwnTime::lost(*woke, now));
    }

    /// How much of it there was until `now`.
    pub fn until(&self, now: Instant) -> Duration {
        let woke = *self.woke.lock().unwrap_or_else(PoisonError::into_inner);
        let all = now.saturating_duration_since(self.begins);
        all.saturating_sub(OwnTime::lost(woke, now))
    }

    /// How much of it there was until now.
    pub fn had(&self) -> Duration {
        self.until(now())
    }

    /// For tests: one that began this long ago, all of which was had.
    #[cfg(test)]
    pub fn that_had(all: Duration) -> Arc<OwnTime> {
        let now = now();
        Arc::new(OwnTime {
            begins: now.checked_sub(all).unwrap(),
            woke: Mutex::new((now, Duration::ZERO)),
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// One whose second thread woke in time but for the `held` milliseconds after the first second, and the
    /// time at the end of `all` milliseconds.
    pub fn held_up(all: u64, held: u64) -> (OwnTime, Instant) {
        let begins = now();
        let time = OwnTime::at(begins);
        let at = |ms: u64| begins + Duration::from_millis(ms);
        for ms in (0..all).step_by(50) {
            if ms <= 1000 || ms >= 1000 + held {
                time.wakes(at(ms));
            }
        }
        (time, at(all))
    }

    #[test]
    fn time_that_the_computer_gave_nobody_is_not_had() {
        let had = |(time, now): (OwnTime, _)| time.until(now).as_millis();
        assert_eq!(had(held_up(20_000, 0)), 20_000);
        assert_eq!(had(held_up(20_000, 6000)), 14_050);
        // It is held up still, or just woke, whichever thread is the first to look.
        assert_eq!(had(held_up(7000, 6000)), 1050);
        let (time, now) = held_up(7000, 6000);
        time.wakes(now);
        assert_eq!(time.until(now).as_millis(), 1050);
        assert_eq!(time.until(now + SLEEPS + LATE).as_millis(), 1110);
    }

    #[test]
    fn the_second_thread_keeps_the_clock_and_goes_with_it() {
        let time = OwnTime::begin().unwrap();
        let its = Arc::downgrade(&time);
        std::thread::sleep(Duration::from_millis(400));
        // Without it no more than its sleep would be had. The computer may be busy now.
        assert!(time.had() > SLEEPS + LATE);
        drop(time);
        let end = now() + Duration::from_secs(20);
        while its.strong_count() > 0 && now() < end {
            std::thread::sleep(SLEEPS);
        }
        assert_eq!(its.strong_count(), 0);
    }
}
