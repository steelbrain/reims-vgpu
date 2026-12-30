//! The fingers of a gesture on the host's touchpad, on the trackpad the guest has
//! ([`crate::PointerMotion::touched`]): which of them the guest is told of, and where on its
//! trackpad they are.
//!
//! The guest's trackpad has a size of its own ([`HALF_WIDTH`], [`HALF_HEIGHT`]), and the host's
//! another. A finger moves as far on the one as on the other, so a gesture is as fast in the guest
//! as it is under the hand. Where a gesture begins is where it begins on the host's in proportion,
//! by its outermost finger, so one that comes in over an edge comes in over the guest's edge too.
//! Such a move of the whole gesture is worked out as it begins, and kept to its end.
//!
//! Only two fingers and more are told: the trackpad's gestures. A finger alone would move the
//! guest's pointer, which the host's pointer moves. So a gesture is at its end once a finger is
//! left alone, and the fingers lift together in the guest; a second finger down again begins
//! another.
//!
//! macOS coasts on from a gesture whose fingers lifted as they moved, until a finger touches the
//! trackpad. The host knows of that touch and the guest does not, so the host's window is told how
//! long the guest coasts ([`Gesture::coast`]), and puts a finger on the guest's trackpad where one
//! touches the host's meanwhile ([`REST`]). How long is measured in the guest, by an app's own
//! events (macOS 11.7.11, 14.8.9 and 26.7.2): two fingers that went 30 mm in 100 ms coasted for
//! 1.07 s, and in 150, 200, 300, 400 and 600 ms for 0.93, 0.82, 0.68, 0.60 and 0.47 s; in 900 ms
//! they did not coast. A finger stops it as it touches, and no tap comes of it.
//!
//! Linux's window systems tell how far a touchpad's fingers went and not where they are. The guest
//! then gets fingers in a row that go as far, together, from a place with room ahead of them
//! ([`Row`]).

use std::collections::VecDeque;

#[cfg(any(target_os = "macos", test))]
use crate::config::ScrollPhase;
use crate::config::{GuestTouch, PointerMotion};

/// Half the guest's trackpad's width, in 1/100 mm (the wire's `RGFX_TOUCH_HALF_WIDTH`).
pub const HALF_WIDTH: i32 = 8000;
/// Half its height (`RGFX_TOUCH_HALF_HEIGHT`).
pub const HALF_HEIGHT: i32 = 5700;

/// The fewest fingers a gesture has.
const LEAST: usize = 2;

/// The finger that stops what the guest coasts, in the middle of its trackpad. It lifts after
/// [`REST_MS`]: a shorter touch could be a tap, where the guest had stopped by itself.
pub(crate) const REST: GuestTouch = GuestTouch {
    finger: u32::MAX,
    x: 0,
    y: 0,
};
/// How long it rests there, in ms.
pub(crate) const REST_MS: u32 = 500;

/// How far apart a pinch's fingers begin on the guest's trackpad where the host tells only by how
/// much they have come apart ([`turned`]): it can go to four times that and an eighth of it.
#[cfg(any(target_os = "linux", target_os = "macos", test))]
const PINCH: f64 = 4000.0;

/// What the guest knows of a touchpad of the host's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Touchpad {
    /// The host has none, or the window does not know of one yet.
    #[default]
    None,
    /// It has one, and the guest does not know.
    Found,
    /// The guest knows.
    Told,
}

impl Touchpad {
    /// The host has a touchpad: the guest is told as the pointer next moves over the window
    /// ([`Self::tell`]).
    pub(crate) fn found(&mut self) {
        if *self == Touchpad::None {
            *self = Touchpad::Found;
        }
    }

    /// Tells the guest of a touchpad found, which makes its trackpad then
    /// ([`PointerMotion::has_touchpad`]), once its device is there to hear it.
    pub(crate) fn tell(&mut self, motion: Option<&dyn PointerMotion>) {
        if *self == Touchpad::Found && motion.is_some_and(PointerMotion::has_touchpad) {
            *self = Touchpad::Told;
        }
    }
}

/// A gesture on the host's touchpad, as the log tells of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Made {
    /// Of two fingers: on Linux one that begins as a scroll, on Windows any.
    Two,
    /// Of two that come apart or together, where the window system tells of it.
    #[cfg(any(target_os = "linux", test))]
    Pinch,
    /// Of three fingers and more, which a desktop's shell may act on.
    More,
}

/// Why a gesture on the host's touchpad is not on the guest's trackpad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kept {
    /// The guest makes its trackpad only once it has heard of a touchpad.
    NotHeard,
    /// The guest names no trackpad: its drivers are older, or its macOS did not take the one it
    /// made.
    NoTrackpad,
    /// The pointer is not over the image.
    OffImage,
    /// A game has the pointer.
    Locked,
    /// A question over the window, or the host's own drag, has the input.
    Elsewhere,
    /// The window has no keyboard, or gave the shell's keys back.
    NoKeyboard,
    /// Of five fingers or more.
    #[cfg(any(target_os = "linux", test))]
    TooMany,
}

/// What became of the gestures on the host's touchpad, each kind's outcome told once a window: a
/// guest that makes nothing of a gesture says nothing, so the log tells how far it came.
#[derive(Debug, Default)]
pub(crate) struct Tale(Vec<(Made, Result<(), Kept>)>);

impl Tale {
    /// The log's line of a gesture that begins, `made`, and of `went`, whether it goes to the guest's
    /// trackpad: none where one like it has been told.
    pub(crate) fn line(&mut self, made: Made, went: Result<(), Kept>) -> Option<String> {
        if self.0.contains(&(made, went)) {
            return None;
        }
        self.0.push((made, went));
        let made = match made {
            Made::Two => "a gesture of two fingers",
            #[cfg(any(target_os = "linux", test))]
            Made::Pinch => "a pinch",
            Made::More => "a gesture of three fingers or more",
        };
        let went = match went {
            Ok(()) => "goes to the guest's trackpad",
            Err(why) => match why {
                Kept::NotHeard => {
                    "is not on the guest's trackpad: the guest has yet to hear of the touchpad"
                }
                Kept::NoTrackpad => "is not on a trackpad of the guest's: the guest has none",
                Kept::OffImage => {
                    "is not on the guest's trackpad: the pointer is not over the guest's picture"
                }
                Kept::Locked => "is not on the guest's trackpad: a game has the pointer",
                Kept::Elsewhere => {
                    "is not on the guest's trackpad: a question or a drag of the host's has the input"
                }
                Kept::NoKeyboard => {
                    "is not on the guest's trackpad: the window has no keyboard, or gave the host's \
                     shortcuts back"
                }
                #[cfg(any(target_os = "linux", test))]
                Kept::TooMany => "is not on the guest's trackpad: it has more than four fingers",
            },
        };
        Some(format!("the touchpad: {made} {went} (told once)"))
    }
}

/// The two fingers of a pinch that are `scale` times as far apart as they began, turned by `degrees`
/// against the clock about the trackpad's middle since they began beside each other. macOS zooms by
/// about how many times farther apart its trackpad's fingers are: 2.3 times where they went to 2.4 times
/// as far (measured, 14.8.9). As far apart as they would leave the trackpad, they stay at its edge.
#[cfg(any(target_os = "linux", target_os = "macos", test))]
pub(crate) fn turned(scale: f64, degrees: f64) -> [GuestTouch; 2] {
    let (up, right) = if degrees.is_finite() { degrees } else { 0.0 }
        .to_radians()
        .sin_cos();
    let edge = (f64::from(HALF_WIDTH) / right.abs()).min(f64::from(HALF_HEIGHT) / up.abs());
    // A scale that is no number is none.
    let half = (PINCH / 2.0 * scale.max(0.0)).clamp(PINCH / 16.0, edge);
    [(1, -half), (2, half)].map(|(finger, out)| GuestTouch {
        finger,
        x: (out * right).round() as i32,
        y: (out * up).round() as i32,
    })
}

/// The touchpad a [`Row`]'s fingers are on: as wide and high as the guest's trackpad, so they are
/// on the one where they are on the other.
pub(crate) const ROW_PAD: (i32, i32) = (2 * HALF_WIDTH, 2 * HALF_HEIGHT);

/// How far a finger goes for each unit a Linux session counts of its scrolling, in 1/100 mm.
/// libinput counts a touchpad's movement at 1000 units an inch and gives 0.9 x 0.2968 of each
/// (`touchpad_constant_filter`, read from its code, 1.15 to 1.29), whatever the pointer's speed is
/// set to, which a compositor passes on where the person set no scrolling speed of their own.
/// A swipe of three fingers and more counts as much up to 130 mm a second and more above it, times
/// the pointer's speed setting (`touchpad_accel_profile_linear`).
const ROW_UNIT: f64 = 2540.0 / 1000.0 / (0.9 * 0.2968);

/// How far apart a row's fingers are, and how far against their way from the middle of the trackpad
/// they begin, sideways and up or down: none comes near an edge, where macOS takes two of them for
/// Notification Center's.
const ROW_GAP: f64 = 1800.0;
const ROW_BACK: (f64, f64) = (2500.0, 2000.0);

/// Fingers beside each other that move together, on a touchpad whose window system tells how far
/// they went and not where they are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Row {
    count: u32,
    /// Where their middle is, right of and below the middle of [`ROW_PAD`], in 1/100 mm.
    middle: (f64, f64),
}

impl Row {
    /// `count` fingers about to go `towards`, right and down.
    pub(crate) fn new(count: u32, towards: (f64, f64)) -> Row {
        let far = towards.0.hypot(towards.1);
        let part = |by: f64| if far > 0.0 { by / far } else { 0.0 };
        Row {
            count,
            middle: (-ROW_BACK.0 * part(towards.0), -ROW_BACK.1 * part(towards.1)),
        }
    }

    /// They went `by`, right and down, in the session's units: as far on the trackpad, up to where
    /// the outermost is at its edge.
    pub(crate) fn moved(&mut self, by: (f64, f64)) {
        let wide = ROW_GAP * f64::from(self.count.saturating_sub(1)) / 2.0;
        let go = |at: f64, by: f64, half: i32, wide: f64| {
            let room = (f64::from(half) - wide).max(0.0);
            // What is no number is no distance.
            let by = if by.is_finite() { by } else { 0.0 };
            (at + by * ROW_UNIT).clamp(-room, room)
        };
        self.middle = (
            go(self.middle.0, by.0, HALF_WIDTH, wide),
            go(self.middle.1, by.1, HALF_HEIGHT, 0.0),
        );
    }

    /// Where they are on [`ROW_PAD`].
    pub(crate) fn fingers(&self) -> Vec<Finger> {
        let first = -ROW_GAP * f64::from(self.count.saturating_sub(1)) / 2.0;
        (0..self.count)
            .map(|n| Finger {
                id: n + 1,
                at: (
                    HALF_WIDTH + (self.middle.0 + first + ROW_GAP * f64::from(n)).round() as i32,
                    HALF_HEIGHT + self.middle.1.round() as i32,
                ),
            })
            .collect()
    }
}

/// How the two fingers of a gesture moved, as AppKit tells a window of a Mac's trackpad: not where
/// they are, but since its last event.
#[cfg(any(target_os = "macos", test))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Turn {
    /// Apart, by this part of how far apart they were: below 0 together (`magnification`).
    Apart(f64),
    /// About each other, by these degrees against the clock (`rotation`).
    Around(f64),
}

/// A pinch, a twist or both at once of the host's touchpad's fingers, as AppKit tells of them, each
/// with a beginning and an end: two fingers on the guest's trackpad from the first's to the last's.
#[cfg(any(target_os = "macos", test))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Turning {
    /// Whether a pinch and a twist are under way.
    pinches: bool,
    twists: bool,
    /// How many times as far apart as they began, less one, and how far they turned, in degrees.
    grown: f64,
    around: f64,
}

#[cfg(any(target_os = "macos", test))]
impl Turning {
    /// Whether the guest has the fingers on its trackpad.
    pub(crate) fn is_on(&self) -> bool {
        self.pinches || self.twists
    }

    /// The fingers moved by `by`, in `phase`: where the guest is to have them, none where they
    /// lifted, and nothing for a movement whose beginning was not the guest's.
    pub(crate) fn moved(&mut self, by: Turn, phase: ScrollPhase) -> Option<Vec<GuestTouch>> {
        let one = match by {
            Turn::Apart(_) => &mut self.pinches,
            Turn::Around(_) => &mut self.twists,
        };
        match phase {
            ScrollPhase::Began => *one = true,
            ScrollPhase::Changed if *one => {}
            ScrollPhase::Ended | ScrollPhase::Cancelled if *one => {
                *one = false;
                if !self.is_on() {
                    *self = Turning::default();
                    return Some(Vec::new());
                }
            }
            _ => return None,
        }
        match by {
            Turn::Apart(part) => self.grown = (1.0 + self.grown) * (1.0 + part) - 1.0,
            Turn::Around(degrees) => self.around += degrees,
        }
        Some(turned(1.0 + self.grown, self.around).to_vec())
    }
}

/// How far back the speed the fingers lifted at looks, in microseconds, and how long before it the
/// last place may be for them to have been moving still.
const SPEED_US: u32 = 60_000;
const STILL_US: u32 = 40_000;

/// The slowest the guest coasts from, in mm a second.
const COAST_LEAST: f64 = 40.0;
/// How long the guest coasts from a speed: this many ms for each time the speed is e times this many
/// mm a second (the module doc's times).
const COAST_FALLS_MS: f64 = 334.0;
const COAST_ENDS: f64 = 12.4;

/// A finger on the host's touchpad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Finger {
    /// Which finger it is, from its touch to its lift.
    pub(crate) id: u32,
    /// Its place right of the touchpad's left edge and below its top one, in 1/100 mm.
    pub(crate) at: (i32, i32),
}

/// Where a finger is on a Mac's trackpad, and how wide and high that is, both in 1/100 mm: `at` in
/// parts of it from its bottom left corner (`normalizedPosition`), `size` in points, 72 an inch
/// (`deviceSize`).
#[cfg(any(target_os = "macos", test))]
pub(crate) fn on_pad(at: (f64, f64), size: (f64, f64)) -> ((i32, i32), (i32, i32)) {
    let (wide, high) = (size.0 * 2540.0 / 72.0, size.1 * 2540.0 / 72.0);
    let whole = |v: f64| v.round() as i32;
    (
        (whole(at.0 * wide), whole((1.0 - at.1) * high)),
        (whole(wide), whole(high)),
    )
}

/// The gesture under way.
#[derive(Debug, Default)]
pub(crate) struct Gesture {
    /// What a place on the host's touchpad is moved by to be one right of the middle of the
    /// guest's trackpad and below it, while a gesture is under way.
    by: Option<(i32, i32)>,
    /// Where the middle of its fingers was of late, in 1/100 mm, and when, oldest first: of the
    /// fingers it has now, as the middle leaps where one more comes.
    middles: VecDeque<(u32, (f64, f64))>,
    /// The fingers it had last.
    count: usize,
}

impl Gesture {
    /// Whether the guest has its fingers on its trackpad.
    pub(crate) fn is_on(&self) -> bool {
        self.by.is_some()
    }

    /// The fingers on the host's touchpad, `pad` wide and high in 1/100 mm, are `fingers` now: the
    /// guest's to be told, none where they lift, and nothing where it has none and gets none.
    pub(crate) fn fingers(
        &mut self,
        fingers: &[Finger],
        pad: (i32, i32),
        time_us: u32,
    ) -> Option<Vec<GuestTouch>> {
        if fingers.len() < LEAST {
            return self.end();
        }
        self.goes_on(fingers, time_us);
        let (right, down) = *self.by.get_or_insert_with(|| {
            let axis = |place: fn(&Finger) -> i32, pad: i32, half: i32| {
                begins_by(fingers.iter().map(place), pad, half)
            };
            (
                axis(|f| f.at.0, pad.0, HALF_WIDTH),
                axis(|f| f.at.1, pad.1, HALF_HEIGHT),
            )
        });
        Some(
            fingers
                .iter()
                .map(|f| GuestTouch {
                    finger: f.id,
                    x: (f.at.0.saturating_add(right)).clamp(-HALF_WIDTH, HALF_WIDTH),
                    y: -(f.at.1.saturating_add(down)).clamp(-HALF_HEIGHT, HALF_HEIGHT),
                })
                .collect(),
        )
    }

    /// Notes where the middle of `fingers` is at `time_us`.
    fn goes_on(&mut self, fingers: &[Finger], time_us: u32) {
        if self.count != fingers.len() {
            self.count = fingers.len();
            self.middles.clear();
        }
        let middle = |place: fn(&Finger) -> i32| {
            fingers.iter().map(|f| f64::from(place(f))).sum::<f64>() / fingers.len() as f64
        };
        self.middles
            .push_back((time_us, (middle(|f| f.at.0), middle(|f| f.at.1))));
        while self.middles.len() > 2
            && self
                .middles
                .front()
                .is_some_and(|&(then, _)| time_us.wrapping_sub(then) > SPEED_US)
        {
            self.middles.pop_front();
        }
    }

    /// How long the guest coasts on from the gesture that ended at `time_us`, in ms: not at all where
    /// its fingers had stopped, crept, or moved apart and together alone, nor from more than two, which
    /// scroll nothing.
    pub(crate) fn coast(&self, time_us: u32) -> Option<u32> {
        let (&(first, from), &(last, to)) = (self.middles.front()?, self.middles.back()?);
        let took = last.wrapping_sub(first);
        if self.count != LEAST || time_us.wrapping_sub(last) > STILL_US || took == 0 {
            return None;
        }
        // 1/100 mm in a microsecond is 10 000 mm in a second.
        let speed = (to.0 - from.0).hypot(to.1 - from.1) / f64::from(took) * 10_000.0;
        (speed >= COAST_LEAST).then(|| (COAST_FALLS_MS * (speed / COAST_ENDS).ln()) as u32)
    }

    /// The gesture ends: no finger, where the guest had some.
    pub(crate) fn end(&mut self) -> Option<Vec<GuestTouch>> {
        self.by.take().map(|_| Vec::new())
    }
}

/// What the places `places` along an axis of the host's touchpad, `pad` long, are moved by to be
/// on the guest's trackpad, `half` either way from its middle, as a gesture begins there: the
/// finger nearest an edge goes as near the guest's in proportion, the rest with it.
fn begins_by(places: impl Iterator<Item = i32> + Clone, pad: i32, half: i32) -> i32 {
    let middle = pad.max(1) / 2;
    let outermost = places
        .max_by_key(|&at| (i64::from(at) - i64::from(middle)).abs())
        .unwrap_or(middle);
    let (outermost, middle) = (i64::from(outermost), i64::from(middle));
    let to = ((outermost - middle) * i64::from(half) / middle.max(1))
        .clamp(-i64::from(half), i64::from(half));
    i32::try_from(to - outermost).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAD: (i32, i32) = (10_000, 6_000);

    fn finger(id: u32, x: i32, y: i32) -> Finger {
        Finger { id, at: (x, y) }
    }

    fn places(told: &[GuestTouch]) -> Vec<(u32, i32, i32)> {
        told.iter().map(|t| (t.finger, t.x, t.y)).collect()
    }

    /// Each kind of gesture's outcome is told once, and another outcome of it again
    #[test]
    fn each_outcome_of_a_gesture_is_told_once() {
        let mut tale = Tale::default();
        let mut said = |made, went| tale.line(made, went);
        let late = said(Made::Two, Err(Kept::NotHeard)).expect("the first");
        assert!(late.contains("two fingers") && late.contains("has yet to hear"));
        assert_eq!(said(Made::Two, Err(Kept::NotHeard)), None);
        assert!(
            said(Made::Two, Ok(())).is_some_and(|l| l.contains("goes to the guest's trackpad"))
        );
        assert!(said(Made::Pinch, Ok(())).is_some());
        assert!(said(Made::More, Err(Kept::NoKeyboard)).is_some());
        for made in [Made::Two, Made::Pinch] {
            assert_eq!(said(made, Ok(())), None);
        }
    }

    /// Fingers that turn go around the trackpad's middle against the clock, as far apart as they are,
    /// and stay on it however far apart they come
    #[test]
    fn turned_fingers_stay_on_the_trackpad() {
        assert_eq!(places(&turned(1.0, 90.0)), [(1, 0, -2000), (2, 0, 2000)]);
        assert_eq!(places(&turned(2.0, -90.0)), [(1, 0, 4000), (2, 0, -4000)]);
        assert_eq!(places(&turned(1.0, 180.0)), [(1, 2000, 0), (2, -2000, 0)]);
        for degrees in 0..360 {
            for scale in [0.0, 1.0, 9.0, f64::INFINITY, f64::NAN] {
                let on = turned(scale, f64::from(degrees));
                assert!(
                    on.iter()
                        .all(|f| f.x.abs() <= HALF_WIDTH && f.y.abs() <= HALF_HEIGHT),
                    "{degrees} {on:?}"
                );
                assert_ne!((on[0].x, on[0].y), (on[1].x, on[1].y));
            }
        }
        assert_eq!(turned(1.0, f64::NAN), turned(1.0, 0.0));
    }

    /// A pinch and a twist told apart are one gesture, from the first's beginning to the last's end,
    /// each event's share taken from where the fingers were; one whose beginning was missed, or
    /// that was told of nothing, is none
    #[test]
    fn a_pinch_and_a_twist_are_one_gesture() {
        use ScrollPhase as P;
        let mut turning = Turning::default();
        assert_eq!(turning.moved(Turn::Apart(1.0), P::Changed), None);
        assert_eq!(turning.moved(Turn::Around(1.0), P::Ended), None);
        assert_eq!(turning.moved(Turn::Apart(1.0), P::None), None);
        assert!(!turning.is_on());
        turning.moved(Turn::Around(0.0), P::Began).unwrap();
        assert_eq!(turning.moved(Turn::Apart(1.0), P::Changed), None);
        turning.moved(Turn::Apart(0.5), P::Began).unwrap();
        turning.moved(Turn::Around(60.0), P::Changed).unwrap();
        turning.moved(Turn::Around(30.0), P::Ended).unwrap();
        let on = turning.moved(Turn::Apart(1.0), P::Changed).unwrap();
        assert_eq!(places(&on), [(1, 0, -5700), (2, 0, 5700)]);
        assert_eq!(turning.moved(Turn::Apart(0.0), P::Cancelled), Some(vec![]));
        assert_eq!(turning, Turning::default());
    }

    /// A row's fingers go as far on the guest's trackpad as the hand went, 315 of the session's
    /// units for 30 mm, beside each other all the way, begin with room ahead of them and none
    /// near an edge, and stop together where the first is at it
    #[test]
    fn a_row_s_fingers_go_as_far_as_the_hand() {
        for count in [2, 3, 4] {
            for (right, down) in [(315.0, 0.0), (-315.0, 0.0), (0.0, 315.0), (0.0, -315.0)] {
                let mut gesture = Gesture::default();
                let mut row = Row::new(count, (right, down));
                let begun = gesture.fingers(&row.fingers(), ROW_PAD, 1).unwrap();
                assert_eq!(begun.len(), count as usize);
                assert!(begun.iter().all(|f| f.x.abs() <= 5200 && f.y.abs() <= 2000));
                for _ in 0..10 {
                    row.moved((right / 10.0, down / 10.0));
                }
                let moved = gesture.fingers(&row.fingers(), ROW_PAD, 2).unwrap();
                for (from, to) in begun.iter().zip(&moved) {
                    let went = (to.x - from.x, to.y - from.y);
                    let meant = (3000.0 * right / 315.0, -3000.0 * down / 315.0);
                    assert!(
                        (f64::from(went.0) - meant.0).abs() < 10.0
                            && (f64::from(went.1) - meant.1).abs() < 10.0,
                        "{count} fingers {right} {down}: {went:?}"
                    );
                }
                row.moved((f64::NAN, f64::INFINITY));
                let still = gesture.fingers(&row.fingers(), ROW_PAD, 3).unwrap();
                assert_eq!(places(&still), places(&moved));
                row.moved((right * 100.0, down * 100.0));
                let edge = gesture.fingers(&row.fingers(), ROW_PAD, 4).unwrap();
                assert!(edge.windows(2).all(|two| two[1].x - two[0].x == 1800));
                assert!(
                    edge.iter()
                        .any(|f| f.x.abs() == HALF_WIDTH || f.y.abs() == HALF_HEIGHT)
                );
            }
        }
    }

    /// A Mac's trackpad tells places in parts of itself, up from its bottom left corner, and its size in
    /// points: 453.5 of them are 160 mm
    #[test]
    fn a_mac_s_finger_is_where_its_trackpad_has_it() {
        let size = (160.0 / 25.4 * 72.0, 100.0 / 25.4 * 72.0);
        let pad = (16_000, 10_000);
        assert_eq!(on_pad((0.0, 1.0), size), ((0, 0), pad));
        assert_eq!(on_pad((1.0, 0.0), size), (pad, pad));
        assert_eq!(on_pad((0.25, 0.75), size), ((4000, 2500), pad));
    }

    /// Fingers move as far on the guest's trackpad as on the host's touchpad, up on the one as on
    /// the other, whatever size each has
    #[test]
    fn a_gesture_goes_as_far_in_the_guest() {
        let mut gesture = Gesture::default();
        let begun = gesture
            .fingers(&[finger(7, 4000, 5000), finger(9, 6000, 5000)], PAD, 0)
            .unwrap();
        let moved = gesture
            .fingers(&[finger(7, 4000, 3000), finger(9, 6500, 3000)], PAD, 0)
            .unwrap();
        let (begun, moved) = (places(&begun), places(&moved));
        assert_eq!(moved[0], (7, begun[0].1, begun[0].2 + 2000));
        assert_eq!(moved[1], (9, begun[1].1 + 500, begun[1].2 + 2000));
        assert_eq!(begun[1].1 - begun[0].1, 2000, "as far apart as they are");
    }

    /// A gesture that comes in over an edge of the touchpad comes in over the guest's, and one in
    /// the middle is in the middle
    #[test]
    fn a_gesture_begins_as_near_the_guest_s_edge() {
        let begun = |a: (i32, i32), b: (i32, i32)| {
            let told = Gesture::default()
                .fingers(&[finger(1, a.0, a.1), finger(2, b.0, b.1)], PAD, 0)
                .unwrap();
            places(&told)
        };
        let right = begun((10_000, 3000), (8000, 3000));
        assert_eq!((right[0].1, right[1].1), (HALF_WIDTH, HALF_WIDTH - 2000));
        let left = begun((0, 0), (2000, 0));
        assert_eq!((left[0].1, left[0].2), (-HALF_WIDTH, HALF_HEIGHT));
        let middle = begun((5000, 3000), (5000, 3000));
        assert_eq!((middle[0].1, middle[0].2), (0, 0));
    }

    /// A finger alone is not told, as it would move the guest's pointer: the fingers of a gesture
    /// lift together as one is left, once, and a second one down again begins another
    #[test]
    fn a_finger_alone_is_no_gesture() {
        let mut gesture = Gesture::default();
        let (a, b) = (finger(1, 4000, 3000), finger(2, 6000, 3000));
        assert_eq!(gesture.fingers(&[a], PAD, 0), None);
        assert!(!gesture.by.is_some());
        assert_eq!(gesture.fingers(&[a, b], PAD, 0).unwrap().len(), 2);
        assert!(gesture.by.is_some());
        assert_eq!(gesture.fingers(&[a], PAD, 0), Some(Vec::new()), "lifted");
        assert_eq!(gesture.fingers(&[a], PAD, 0), None, "once");
        assert_eq!(gesture.fingers(&[a, b], PAD, 0).unwrap().len(), 2, "again");
        assert_eq!(gesture.end(), Some(Vec::new()));
        assert_eq!(gesture.end(), None);
    }

    /// The guest coasts from a gesture whose fingers moved as they lifted, as long as its macOS does
    /// from the same speed (the module doc), and not where they had stopped, crept or pinched
    #[test]
    fn a_gesture_coasts_as_long_as_the_guest_does() {
        // 30 mm in `ms`, then still for `rest` ms, at one place every 8 ms, over the clock's wrap.
        let swiped = |ms: i32, rest: i32, apart: bool| {
            let mut gesture = Gesture::default();
            let at = |t: i32| (t * 1000).wrapping_sub(50_000).cast_unsigned();
            for t in (0..=ms + rest).step_by(8) {
                let gone = 3000 * t.min(ms) / ms;
                let other = if apart { 5000 - gone } else { gone };
                let two = [finger(1, 3000, gone), finger(2, 6000, other)];
                gesture.fingers(&two, PAD, at(t)).unwrap();
            }
            gesture.fingers(&[], PAD, at(ms + rest + 8));
            gesture.coast(at(ms + rest + 8))
        };
        for (ms, measured) in [
            (100, 1066),
            (150, 933),
            (200, 817),
            (300, 683),
            (400, 600),
            (600, 467),
        ] {
            let coast = swiped(ms, 0, false).unwrap();
            assert!(
                coast.abs_diff(measured) < 40,
                "{ms} ms: {coast}, {measured}"
            );
        }
        assert_eq!(swiped(900, 0, false), None, "crept");
        assert_eq!(swiped(200, 100, false), None, "stopped");
        assert_eq!(swiped(200, 0, true), None, "pinched");
        let mut three = Gesture::default();
        for at in 0..9 {
            let y = 3000 - 200 * at;
            let fingers = [1, 2, 3].map(|id| finger(id, 2000 * id.cast_signed(), y));
            three.fingers(&fingers, PAD, at.cast_unsigned() * 8000);
        }
        assert_eq!(three.coast(64_000), None, "three fingers scroll nothing");
        assert_eq!(Gesture::default().coast(0), None);
    }

    /// A pinch's fingers stay on the guest's trackpad and apart, whatever the host says of them
    #[test]
    fn a_pinch_s_fingers_stay_on_the_trackpad() {
        let half = |scale| {
            let [left, right] = turned(scale, 0.0);
            assert_eq!((left.x, left.y, right.y), (-right.x, 0, 0));
            right.x
        };
        assert_eq!([half(1.0), half(0.5), half(3.0)], [2000, 1000, 6000]);
        assert_eq!([half(1e9), half(0.0)], [HALF_WIDTH, 250]);
        assert_eq!([half(-1.0), half(f64::NAN)], [250, 250]);
    }

    /// A finger past what the guest's trackpad has stays at its edge, and a touchpad that says no
    /// size has its fingers somewhere on it
    #[test]
    fn every_finger_is_on_the_guest_s_trackpad() {
        for pad in [(0, 0), (30_000, 20_000), (1, 1)] {
            let mut gesture = Gesture::default();
            for at in [(0, 0), (i32::MAX, i32::MIN), (30_000, 20_000)] {
                let told = gesture
                    .fingers(&[finger(1, at.0, at.1), finger(2, 5000, 5000)], pad, 0)
                    .unwrap();
                assert!(
                    told.iter()
                        .all(|t| t.x.abs() <= HALF_WIDTH && t.y.abs() <= HALF_HEIGHT),
                    "{pad:?} {told:?}"
                );
            }
        }
    }
}
