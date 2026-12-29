//! The rate a display refreshes at, said in the log ([`RateLog`]): a line at info as the guest
//! first sets its display's rate (`SET_DISPLAY_RATE`), and one at each change of the rate or of
//! its screen's after it. So the log of a VM that has ended tells a guest at 60 Hz from one at
//! 120.
//!
//! The option ROM and Ambrosia's module set no rate, so nothing is said of a display until the
//! guest's kext drives it. What was said stands across the device's resets: a guest that starts
//! again at the same rate has no second line.
//!
//! A change is said once two refreshes in a row found it. As a window moves to another screen, the
//! first refresh to find it there still has the modes of the screen before, which the guest was
//! told, and tells it the new ones: the rate it finds stands for that refresh alone.
//!
//! **Its cost.** The display's refresh thread compares the two rates with those last said at each
//! refresh. Only where they differ does it read the clock and take a lock.
//!
//! **The rate of lines.** A display begins at most one line every [`SAID_EVERY`], as a window
//! dragged to and fro between two screens changes the rate at each crossing. A change held back so
//! is not forgotten: it is said at the first refresh past that time, where it still stands.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use parking_lot::Mutex;

/// How long after a display's line its next may go.
pub(crate) const SAID_EVERY: Duration = Duration::from_secs(10);

/// Who chose the rate a display refreshes at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Chosen {
    /// The guest, among those its display offers.
    Guest,
    /// The VM's settings ([`Screen::fixed_rate`](crate::display::Screen::fixed_rate)), at this
    /// rate, in thousandths of a hertz: above the display's where the screen's is lower.
    Settings(u32),
    /// No one: the display does not offer the rate the guest set, this one, in thousandths of a
    /// hertz, and refreshes at its screen's.
    Neither(u32),
}

/// What a line says of a display's rate, each rate in thousandths of a hertz.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rate {
    /// The display's.
    pub(crate) display: u32,
    /// Its window's screen's, where it has a window whose screen is known.
    pub(crate) screen: Option<u32>,
    /// Who chose the display's.
    pub(crate) chosen: Chosen,
}

/// A rate in thousandths of a hertz, in hertz with two decimals, as the late frames' lines have it.
struct Hertz(u32);

impl fmt::Display for Hertz {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.2} Hz", f64::from(self.0) / 1000.0)
    }
}

impl fmt::Display for Rate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "refreshes at {}, ", Hertz(self.display))?;
        match self.chosen {
            Chosen::Guest => write!(f, "which the guest chose")?,
            Chosen::Settings(set) if set == self.display => {
                write!(f, "which the VM's settings set")?;
            }
            Chosen::Settings(set) => write!(
                f,
                "the most its screen gives of the {} the VM's settings set",
                Hertz(set)
            )?,
            Chosen::Neither(set) => {
                write!(f, "as it doesn't offer the {} the guest set", Hertz(set))?;
            }
        }
        match self.screen {
            Some(screen) => write!(f, " (its screen's is {})", Hertz(screen)),
            None => Ok(()),
        }
    }
}

/// What was last said of a display's rate (the module doc).
#[derive(Debug, Default)]
pub(crate) struct RateLog {
    /// The display's rate last said and its screen's mode's, as [`Self::pair`] has them; 0 before
    /// the first line.
    said: AtomicU64,
    /// What the next line waits for.
    next: Mutex<Next>,
    /// The lines.
    #[cfg(test)]
    pub(crate) lines: Mutex<Vec<String>>,
}

/// What a display's next line waits for.
#[derive(Debug, Default)]
struct Next {
    /// When the last went, on the monotonic clock; `None` before the first.
    at_ns: Option<u64>,
    /// The rates the last refresh to find others than those said found, as [`RateLog::pair`] has
    /// them.
    found: u64,
}

impl RateLog {
    /// The two rates in one.
    fn pair(display: u32, screen: u32) -> u64 {
        u64::from(display) << 32 | u64::from(screen)
    }

    /// Whether a display at `display` whose screen's mode is at `screen`, in thousandths of a
    /// hertz, was last said to be at others, or nothing was said of it.
    pub(crate) fn differs(&self, display: u32, screen: u32) -> bool {
        self.said.load(Ordering::Relaxed) != Self::pair(display, screen)
    }

    /// Says, `now` on the monotonic clock, that display `id` refreshes at `rate`, its screen's mode
    /// at `screen`, where the refresh that found other rates before found these too, but not within
    /// [`SAID_EVERY`] of its line before.
    pub(crate) fn say(&self, id: usize, screen: u32, rate: &Rate, now: u64) {
        let every = u64::try_from(SAID_EVERY.as_nanos()).unwrap_or(u64::MAX);
        let pair = Self::pair(rate.display, screen);
        let mut next = self.next.lock();
        let stands = std::mem::replace(&mut next.found, pair) == pair;
        if !stands || next.at_ns.is_some_and(|at| now.saturating_sub(at) < every) {
            return;
        }
        next.at_ns = Some(now);
        self.said.store(pair, Ordering::Relaxed);
        drop(next);
        log::info!("display {id} {rate}");
        #[cfg(test)]
        self.lines.lock().push(format!("display {id} {rate}"));
    }

    /// Lets the next line go at once, as [`SAID_EVERY`] after the last.
    #[cfg(test)]
    pub(crate) fn let_go(&self) {
        self.next.lock().at_ns = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A change within [`SAID_EVERY`] of a line is said once that time is over and it still stands,
    /// so a window dragged to and fro has a line in that time at most, and one that came back none
    #[test]
    fn a_display_has_one_line_in_ten_seconds_at_most() {
        let log = RateLog::default();
        let every = u64::try_from(SAID_EVERY.as_nanos()).unwrap();
        // Two refreshes at `now` that find the display and its screen at `mhz`.
        let refresh = |mhz: u32, now: u64| {
            let rate = Rate {
                display: mhz,
                screen: Some(mhz),
                chosen: Chosen::Guest,
            };
            for _ in 0..2 {
                if log.differs(mhz, mhz) {
                    log.say(1, mhz, &rate, now);
                }
            }
            log.lines.lock().len()
        };
        assert_eq!(refresh(120_000, 5), 1, "the first, however early");
        for i in 0..100 {
            assert_eq!(refresh(if i % 2 == 0 { 60_000 } else { 120_000 }, 6 + i), 1);
        }
        assert_eq!(refresh(120_000, 5 + every), 1, "back at what was said");
        assert_eq!(refresh(60_000, 6 + every), 2);
        assert_eq!(refresh(120_000, 5 + 2 * every), 2, "held back");
        assert_eq!(refresh(120_000, 6 + 2 * every), 3, "said as it stands");
    }

    /// Rates that one refresh alone found are not said, and don't hold back the line of those the
    /// next ones find
    #[test]
    fn rates_found_once_are_not_said() {
        let log = RateLog::default();
        for (display, lines) in [(60_000, 0), (144_000, 0), (144_000, 1), (144_000, 1)] {
            let rate = Rate {
                display,
                screen: Some(144_000),
                chosen: Chosen::Guest,
            };
            if log.differs(display, 144_000) {
                log.say(0, 144_000, &rate, 5);
            }
            assert_eq!(log.lines.lock().len(), lines);
        }
        assert!(log.lines.lock()[0].starts_with("display 0 refreshes at 144.00 Hz, "));
    }

    /// A line has the display's rate, who chose it, and its screen's where there is a window
    #[test]
    fn a_line_says_who_chose_the_rate() {
        let line = |display, screen, chosen| {
            let rate = Rate {
                display,
                screen,
                chosen,
            };
            rate.to_string()
        };
        assert_eq!(
            line(119_880, Some(119_880), Chosen::Guest),
            "refreshes at 119.88 Hz, which the guest chose (its screen's is 119.88 Hz)"
        );
        assert_eq!(
            line(60_000, None, Chosen::Guest),
            "refreshes at 60.00 Hz, which the guest chose"
        );
        assert_eq!(
            line(60_000, Some(120_000), Chosen::Settings(60_000)),
            "refreshes at 60.00 Hz, which the VM's settings set (its screen's is 120.00 Hz)"
        );
        assert_eq!(
            line(60_000, Some(60_000), Chosen::Settings(144_000)),
            "refreshes at 60.00 Hz, the most its screen gives of the 144.00 Hz the VM's settings \
             set (its screen's is 60.00 Hz)"
        );
        assert_eq!(
            line(60_000, Some(60_000), Chosen::Neither(120_000)),
            "refreshes at 60.00 Hz, as it doesn't offer the 120.00 Hz the guest set (its screen's \
             is 60.00 Hz)"
        );
    }
}
