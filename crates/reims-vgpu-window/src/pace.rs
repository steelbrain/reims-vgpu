//! The pace of a window's draws for the guest's cursor alone ([`CursorPace`]).
//!
//! Where the window draws the guest's cursor (`handle`'s module doc, "Who moves the guest's
//! cursor"), each change of it (a move, a glyph, a show or a hide) asks the render thread for a
//! draw of the whole image. Such a draw comes at most once a refresh of the window's screen: one
//! asked within a refresh of the last draw, of any kind, waits for the refresh to pass, and every
//! change asked meanwhile folds into it, which draws the cursor where the guest last put it
//! (`Window::drawn_cursor`, read at the draw). A draw of anything else (a frame, a layout, the
//! window showing again) is made at once, as before, and draws the cursor where it is then, so a
//! change asked before it needs no draw of its own. The trade: the guest's cursor shows at most
//! a refresh later than the guest put it, against a whole draw a move, which the swapchain does
//! not pace where it presents MAILBOX (`reims_vgpu_vulkan::swapchain`), and no screen shows more
//! than one of a refresh. Measured on Linux with an x86-64 macOS 26.7.2 guest, a scripted drag of
//! 1620 moves at 125 a second, before this pace: 1620 draws more than the guest presented, 78 to
//! 145 ms of GPU a second on a Radeon 780M (RADV) and an Iris Xe (ANV).
//!
//! The refresh is the window's screen's ([`Window::screen_refresh`](crate::handle::Window)): the
//! screen the OS's side last found the window on, titled or borderless, else the one the display
//! was told at its make, else 60 Hz.
//! The window's own pointer moves draw nothing of the cursor: over the image the host's cursor
//! shows the guest's glyph, and the guest follows it.

use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::MonoTime;

/// A refresh of a screen whose rate the window was not told: 60 Hz.
pub(crate) const DEFAULT_REFRESH: Duration = Duration::from_nanos(16_666_667);

/// A refresh of a screen running at `hz`: [`DEFAULT_REFRESH`] for a rate that is not a number
/// from 1 to 1000 Hz.
pub(crate) fn refresh_of(hz: f64) -> Duration {
    if hz.is_finite() && (1.0..=1000.0).contains(&hz) {
        Duration::from_secs_f64(1.0 / hz)
    } else {
        DEFAULT_REFRESH
    }
}

/// The cursor's draws a render thread owes: whether one is asked, and when the window last drew.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CursorPace {
    /// A change of the guest's cursor asked for a draw, which no draw made since.
    asked: bool,
    /// When the window last drew, of any kind.
    drawn: Option<MonoTime>,
}

impl CursorPace {
    /// A change of the guest's cursor asks for a draw.
    pub(crate) fn ask(&mut self) {
        self.asked = true;
    }

    /// The window drew at `at`, the cursor where the guest last put it: no draw is owed.
    pub(crate) fn drawn(&mut self, at: MonoTime) {
        self.asked = false;
        self.drawn = Some(at);
    }

    /// When the draw asked for is due, a `refresh` after the last draw (at once where the
    /// window has not drawn); `None` where none is asked.
    pub(crate) fn due(&self, refresh: Duration) -> Option<MonoTime> {
        self.asked.then(|| {
            self.drawn
                .map_or(MonoTime::from_nanos(0), |at| at.saturating_add(refresh))
        })
    }

    /// Whether the draw asked for is due at `now`.
    pub(crate) fn is_due(&self, now: MonoTime, refresh: Duration) -> bool {
        self.due(refresh).is_some_and(|due| due <= now)
    }

    /// How long from `now` until the draw asked for is due, where one is asked and is not due
    /// yet.
    pub(crate) fn wait(&self, now: MonoTime, refresh: Duration) -> Option<Duration> {
        let due = self.due(refresh)?;
        (due > now).then(|| due.saturating_duration_since(now))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> MonoTime {
        MonoTime::from_nanos(n * 1_000_000)
    }

    /// Changes asked inside a refresh of the last draw wait for it to pass and are drawn once;
    /// one asked a refresh or more after is due at once; a draw of any kind takes what was asked
    #[test]
    fn the_cursor_is_drawn_at_most_once_a_refresh() {
        let refresh = Duration::from_millis(16);
        let mut pace = CursorPace::default();
        assert_eq!(pace.due(refresh), None, "nothing asked");
        pace.ask();
        assert!(pace.is_due(ms(5), refresh), "never drawn: at once");
        pace.drawn(ms(100));
        for at in [101, 105, 115] {
            pace.ask();
            assert!(!pace.is_due(ms(at), refresh), "inside the refresh");
            assert_eq!(
                pace.wait(ms(at), refresh),
                Some(Duration::from_millis(116 - at))
            );
        }
        assert!(pace.is_due(ms(116), refresh), "the refresh passed");
        assert_eq!(pace.wait(ms(116), refresh), None);
        pace.drawn(ms(116));
        assert_eq!(pace.due(refresh), None, "one draw for every change");
        pace.drawn(ms(140));
        pace.ask();
        assert!(
            !pace.is_due(ms(150), refresh),
            "a frame's draw starts a refresh"
        );
        pace.drawn(ms(151));
        assert_eq!(pace.due(refresh), None, "and takes the change with it");
        pace.ask();
        assert!(
            pace.is_due(ms(400), refresh),
            "long after the last draw: at once"
        );
    }

    /// A screen's rate gives its refresh; a rate that is no number from 1 to 1000 Hz gives 60 Hz
    #[test]
    fn a_screen_s_rate_gives_its_refresh() {
        assert_eq!(refresh_of(120.0), Duration::from_secs_f64(1.0 / 120.0));
        assert_eq!(refresh_of(59.94), Duration::from_secs_f64(1.0 / 59.94));
        for hz in [0.0, -60.0, 0.5, 2000.0, f64::NAN, f64::INFINITY] {
            assert_eq!(refresh_of(hz), DEFAULT_REFRESH, "{hz}");
        }
    }
}
