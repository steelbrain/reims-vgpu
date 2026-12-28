//! Whether the person shakes the pointer: macOS then shows where it is ("Shake mouse pointer to
//! locate it", on by default since 10.11). It hides the hardware cursor and draws a large one
//! into the picture, so an arm64 guest's kernel sees the hide a game makes, a swap whose cursor
//! layer has no surface (read), and the window would take the pointer from a person who looks for
//! it ([`crate::game`]).
//!
//! macOS counts the turns of the pointer, where it goes back on either axis, each at most 200 ms
//! after the one before, and looks at each tenth: a shake where the ten lie about on a line, at
//! least half of them 32 pixels or more from their middle, or all of them that far and around it
//! as on a circle. The large cursor shrinks from 100 ms after the last turn on (read, macOS
//! 27.0.1's window server).
//!
//! Measured on an arm64 macOS 27.3 guest, the pointer swept to and fro at 1,000 reports a second:
//! - the cursor hid at the tenth turn, 1.02 to 1.13 s after the first move at 100 ms between the
//!   turns, 1.54 s at 150 and 1.93 s at 190; never after fewer turns, at 210 or 250 ms, over 40 or
//!   60 pixels, or on a circle, tried once;
//! - of 25 shakes that met the rule, 6 hid it; why the others did not is not known;
//! - a hide began up to 30 ms after the last turn, and the cursor was back 120 to 170 ms after it;
//!   where the guest's CPUs stood still for 150 ms of each 200, 80 and 300 ms.
//!
//! That is 7 hides in all, those of the slowed guest among them. On an x86-64 macOS 26.7.2 guest
//! none of 20 shakes, 200 pixels wide with a turn each 100 ms for 3 s, hid the cursor.
//!
//! The window counts more loosely ([`SHAKE_TURNS`], [`SHAKE_TURN_NS`], [`SHAKE_SPAN`]): the guest
//! hears of the pointer later and by other steps, and its cursor is hidden for as long as it says.
//! A shake too many costs a game that hides the cursor in it a second of motion, one too few takes
//! the person's pointer away.

use reims_vgpu_vulkan::core::platform::os::MonoTime;

use crate::game::Stretch;

/// The turns of a shake: macOS's ten, less the ones a guest may see and the window does not, and
/// so that the window is sure of the shake before the guest hides its cursor for it.
const SHAKE_TURNS: u32 = 6;

/// The most between two turns of a shake: macOS's 200 ms and half as much again.
const SHAKE_TURN_NS: u64 = 300_000_000;

/// How far the pointer goes back on an axis at a turn, in the window's points: more than a hand
/// that trembles, and no more than a shake too narrow for macOS, 60 pixels of the guest's
/// (measured), comes to in a window that shows the guest's screen at a seventh of its size.
const SHAKE_SPAN: f64 = 8.0;

/// The pointer on one axis: the way it goes, and how far it has come that way.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Axis {
    /// The furthest it has come the way it goes, or where it was first seen.
    furthest: Option<f64>,
    /// Whether it goes up the axis: `None` until it has gone [`SHAKE_SPAN`] either way.
    up: Option<bool>,
}

impl Axis {
    /// The pointer at `at` on the axis: whether it turned.
    fn turns(&mut self, at: f64) -> bool {
        let furthest = *self.furthest.get_or_insert(at);
        let gone = at - furthest;
        let on = self.up.is_some_and(|up| (gone > 0.0) == up && gone != 0.0);
        if !on && gone.abs() < SHAKE_SPAN {
            return false;
        }
        self.furthest = Some(at);
        !on && self.up.replace(gone > 0.0).is_some()
    }
}

/// The turns of the pointer, and the last shake they made.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Shake {
    axes: [Axis; 2],
    /// The turns so far, each at most [`SHAKE_TURN_NS`] after the one before.
    turns: u32,
    /// When the last was.
    last: Option<MonoTime>,
    /// The last shake: from the turn that made it one to its last.
    shook: Option<Stretch>,
}

impl Shake {
    /// The pointer moved to `point`, in the window's points, at `now`.
    pub(crate) fn moved(&mut self, point: (f64, f64), now: MonoTime) {
        let [x, y] = &mut self.axes;
        // Both axes look at the move.
        if !(x.turns(point.0) | y.turns(point.1)) {
            return;
        }
        self.turns = if self.goes_on(now) { self.turns } else { 0 }.saturating_add(1);
        self.last = Some(now);
        if self.turns == SHAKE_TURNS {
            self.shook = Some(Stretch::new(now));
        } else if self.turns > SHAKE_TURNS
            && let Some(shook) = &mut self.shook
        {
            shook.goes_on(now);
        }
    }

    /// Whether the last turn is recent enough for the next to go on from it.
    fn goes_on(&self, now: MonoTime) -> bool {
        self.last.is_some_and(|last| {
            now.saturating_duration_since(last).as_nanos() <= u128::from(SHAKE_TURN_NS)
        })
    }

    /// Whether the person is shaking the pointer at `now`.
    pub(crate) fn is_on(&self, now: MonoTime) -> bool {
        self.turns >= SHAKE_TURNS && self.goes_on(now)
    }

    /// Whether a hide of the guest's cursor that has lasted `hidden` nanoseconds at `now` may be
    /// the last shake's ([`Stretch::hid`]).
    pub(crate) fn hid(&self, hidden: u64, now: MonoTime) -> bool {
        self.shook.is_some_and(|shook| shook.hid(hidden, now))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The pointer at `ms` ms of a sweep to and fro along x, `span` points wide, that turns each
    /// `turn` ms.
    pub(crate) fn sweep(ms: u64, span: f64, turn: u64) -> (f64, f64) {
        let part = span * (ms % turn) as f64 / turn as f64;
        let x = if (ms / turn).is_multiple_of(2) {
            part
        } else {
            span - part
        };
        (20.0 + x, 25.0)
    }

    /// The pointer at `ms` ms of a circle of `across` points that goes round once each `round` ms.
    pub(crate) fn circle(ms: u64, across: f64, round: u64) -> (f64, f64) {
        let angle = std::f64::consts::TAU * (ms % round) as f64 / round as f64;
        let r = across / 2.0;
        (40.0 + r * angle.cos(), 25.0 + r * angle.sin())
    }

    /// When, in ms, the pointer moved each ms for `ms` ms along `path` first makes a shake.
    fn shakes_at(ms: u64, path: impl Fn(u64) -> (f64, f64)) -> Option<u64> {
        let mut shake = Shake::default();
        (0..ms).find(|&ms| {
            let now = MonoTime::from_nanos(1_000_000_000 + ms * 1_000_000);
            shake.moved(path(ms), now);
            shake.is_on(now)
        })
    }

    /// A pointer that goes to and fro or round quickly is shaken before macOS says so, at its tenth
    /// turn, and in a window that shows the guest's screen small too
    #[test]
    fn a_quick_sweep_or_circle_is_a_shake() {
        for (span, turn) in [(200.0, 100), (64.0, 200), (10.0, 100), (64.0, 40)] {
            let at = shakes_at(5_000, |ms| sweep(ms, span, turn));
            assert!(
                at.is_some_and(|at| at < 10 * turn),
                "{span} points, a turn each {turn} ms: {at:?}"
            );
        }
        // A circle turns four times a round, twice on each axis.
        for (across, round) in [(64.0, 800), (200.0, 400)] {
            let at = shakes_at(5_000, |ms| circle(ms, across, round));
            assert!(
                at.is_some_and(|at| at < 10 * round / 4),
                "{across} points, a round each {round} ms: {at:?}"
            );
        }
    }

    /// A slow sweep or circle, one way without a turn, a pointer that trembles as it goes or
    /// stands, and a few quick turns are none
    #[test]
    fn slow_turns_and_trembling_are_no_shake() {
        assert_eq!(shakes_at(20_000, |ms| sweep(ms, 200.0, 310)), None);
        assert_eq!(shakes_at(20_000, |ms| circle(ms, 200.0, 1_300)), None);
        assert_eq!(shakes_at(20_000, |ms| (ms as f64 / 10.0, 25.0)), None);
        let trembles = |ms: u64| (ms / 4 % 2) as f64 * (SHAKE_SPAN - 1.0);
        assert_eq!(shakes_at(20_000, |ms| (20.0 + trembles(ms), 25.0)), None);
        assert_eq!(
            shakes_at(20_000, |ms| (ms as f64 / 10.0, 25.0 + trembles(ms))),
            None
        );
        // Five turns, then on.
        assert_eq!(shakes_at(5_000, |ms| sweep(ms.min(599), 200.0, 100)), None);
    }

    /// A shake ends once the pointer has not turned for [`SHAKE_TURN_NS`], moving on or at rest,
    /// and what it may have hidden is the hides from its beginning to a while after it
    #[test]
    fn a_shake_ends_and_its_hides_with_it() {
        let mut shake = Shake::default();
        let at = |ms: u64| MonoTime::from_nanos(1_000_000_000 + ms * 1_000_000);
        for ms in 0..=1_000 {
            shake.moved(sweep(ms, 200.0, 100), at(ms));
        }
        // The last turn is seen a little after 900 ms.
        assert!(shake.is_on(at(1_000)) && shake.is_on(at(1_200)));
        assert!(!shake.is_on(at(1_250)));
        let hid = |from: u64| shake.hid(100_000_000, at(from + 100));
        assert!(!hid(300), "before it was a shake");
        assert!(hid(700) && hid(1_000) && hid(2_800));
        assert!(!hid(3_000), "long after it");
    }
}
