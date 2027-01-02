//! The size of what a display shows, said in the log ([`SizeLog`]): a line at info with the size
//! of the guest's picture and that of its window as the guest first sets its display's rate, as
//! [`RateLog`](crate::rate_log::RateLog)'s first, and one at each change of either after it. So the
//! log of a VM that has ended tells a guest that was started in a small window from one whose
//! window was made small later, and has when.
//!
//! The two differ for a moment at each resize, until the guest takes the window's new size, and for
//! good where the person chose another resolution in the guest. Sizes are said once every refresh
//! for [`STANDS`] found them, so the moment has no line, nor has a window while it is dragged. A
//! display that refreshes nothing finds nothing: its line goes at its next refreshes.
//!
//! **Its cost.** The display's refresh thread reads the clock and takes a lock no other thread
//! waits for, at each refresh.

use std::fmt;
use std::time::Duration;

use parking_lot::Mutex;

/// How long a display's sizes stand before its line goes, and so the least time between two lines.
pub(crate) const STANDS: Duration = Duration::from_secs(3);

/// What a line says of a display, each size in pixels, width then height.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Sizes {
    /// The guest's picture's ([`Scanout`](crate::display::Scanout)).
    pub(crate) guest: (u32, u32),
    /// Its window's ([`Screen::mode`](crate::display::Screen::mode)).
    pub(crate) window: (u32, u32),
}

impl fmt::Display for Sizes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (width, height) = self.guest;
        write!(f, "shows the guest's {width}x{height}")?;
        if self.window != self.guest {
            let (width, height) = self.window;
            write!(f, ", scaled to {width}x{height}")?;
        }
        Ok(())
    }
}

/// What was last said of a display's sizes (the module doc).
#[derive(Debug, Default)]
pub(crate) struct SizeLog {
    /// What the next line waits for.
    state: Mutex<State>,
    /// The lines.
    #[cfg(test)]
    pub(crate) lines: Mutex<Vec<String>>,
}

/// What a display's log last said, and what its refreshes found since.
#[derive(Debug, Default)]
struct State {
    /// The sizes last said; `None` before the first line.
    said: Option<Sizes>,
    /// The sizes the last refresh found, where they are not those said, and when the first of the
    /// refreshes in a row that found them did, on the monotonic clock.
    found: Option<(Sizes, u64)>,
}

impl SizeLog {
    /// A refresh of display `id`, `now` on the monotonic clock, found it at `sizes`: says so where
    /// it has stood at them for [`STANDS`] and they are not those last said.
    pub(crate) fn found(&self, id: usize, sizes: Sizes, now: u64) {
        let stands = u64::try_from(STANDS.as_nanos()).unwrap_or(u64::MAX);
        let mut state = self.state.lock();
        if state.said == Some(sizes) {
            state.found = None;
            return;
        }
        let since = match state.found {
            Some((found, since)) if found == sizes => since,
            _ => now,
        };
        state.found = Some((sizes, since));
        if now.saturating_sub(since) < stands {
            return;
        }
        *state = State {
            said: Some(sizes),
            found: None,
        };
        drop(state);
        log::info!("display {id} {sizes}");
        #[cfg(test)]
        self.lines.lock().push(format!("display {id} {sizes}"));
    }

    /// Takes the sizes the last refresh found as found since the clock began.
    #[cfg(test)]
    pub(crate) fn let_stand(&self) {
        if let Some((_, since)) = &mut self.state.lock().found {
            *since = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A display's sizes at `guest` and `window`.
    fn sizes(guest: (u32, u32), window: (u32, u32)) -> Sizes {
        Sizes { guest, window }
    }

    /// Sizes are said once, when they have stood for [`STANDS`]: a window dragged, and a guest that
    /// follows it a moment later, have one line, with the size both came to, and a window that came
    /// back to what was said has none
    #[test]
    fn a_resize_has_one_line_once_it_stands() {
        let log = SizeLog::default();
        let stands = u64::try_from(STANDS.as_nanos()).unwrap();
        let (small, large) = ((1280, 720), (1824, 1032));
        let lines = || std::mem::take(&mut *log.lines.lock());
        log.found(1, sizes(small, small), 7);
        log.found(1, sizes(small, small), 6 + stands);
        assert_eq!(lines(), [""; 0], "not stood yet");
        log.found(1, sizes(small, small), 7 + stands);
        assert_eq!(lines(), ["display 1 shows the guest's 1280x720"]);
        log.found(1, sizes(small, small), 9 * stands);
        assert_eq!(lines(), [""; 0], "the same");
        // The window is dragged for longer than sizes need to stand, then the guest follows.
        let mut now = 10 * stands;
        for wider in 0..40 {
            now += stands / 10;
            log.found(1, sizes(small, (1280 + wider, 720)), now);
        }
        log.found(1, sizes(small, large), now);
        log.found(1, sizes(large, large), now + 5);
        log.found(1, sizes(large, large), now + stands);
        assert_eq!(lines(), [""; 0], "moving");
        log.found(1, sizes(large, large), now + 5 + stands);
        assert_eq!(lines(), ["display 1 shows the guest's 1824x1032"]);
        // Away and back, and away again: the time away before counts for nothing.
        now += 5 * stands;
        log.found(1, sizes(small, large), now);
        log.found(1, sizes(large, large), now + 1);
        log.found(1, sizes(small, large), now + stands);
        assert_eq!(lines(), [""; 0], "back at what was said");
        log.found(1, sizes(small, large), now + 2 * stands);
        assert_eq!(
            lines(),
            ["display 1 shows the guest's 1280x720, scaled to 1824x1032"]
        );
    }
}
