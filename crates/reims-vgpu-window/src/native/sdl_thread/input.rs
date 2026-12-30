//! A window's input through SDL: its pointer, wheel and key events to the host's callbacks
//! ([`crate::config::WindowCallbacks`]), on the UI thread.
//!
//! [`Input`] belongs to one window. The UI thread reads each SDL event's values and hands them
//! to it with what the window knows ([`At`]: the event's point in the window, the image's
//! rectangle, the guest's mode). It decides with the crate's pure logic ([`crate::keys`],
//! [`crate::grab`], [`crate::geometry`], [`crate::scroll`]), the pointer and its buttons with what
//! every OS's window shares ([`Guest`]), and queues what to send, which [`crate::input::send`]
//! then hands the host's callbacks, taken from the [`crate::handle::Window`] at each event: after
//! the window's end there are none, and nothing is sent.
//!
//! What the guest gets:
//! - **The pointer** once the guest has a mode, at the guest pixel under the host's pointer, over
//!   the image alone; outside it only in a drag, held at the image's nearest edge
//!   ([`crate::grab::pointer_outside_image`]), so a drag that leaves the image ends in the guest.
//!   A move is sent where that pixel changes. A click in the image is sent, the one that focuses
//!   the window too; a click outside the image is not sent and starts nothing. A button's release
//!   is sent wherever it happens. The left, middle and right buttons and the two side buttons
//!   each have their bit. Nothing holds the host's pointer but a game's lock, a drag gone on
//!   onto another display and, where no warp moves the host's pointer, the pointer such a drag
//!   left there, below.
//! - **The wheel** over the image, once the guest has a mode: each event's distance at
//!   [`crate::scroll::POINTS_PER_LINE`] points a line, with SDL's whole notches as its wheel
//!   notches, in no gesture (SDL gives no phases). The guest gets the device's own direction:
//!   SDL's "flipped" (natural scrolling) deltas are flipped back, so the guest's own setting
//!   applies; left is above 0, as the host's callbacks take it. Where the guest's own devices
//!   take scrolling ([`crate::PointerMotion::scrolled`]), it goes to them instead: an event in
//!   whole lines as its notches, one in parts of a line (a touchpad's) as its distance, at the
//!   same [`crate::scroll::POINTS_PER_LINE`], and so one in whole lines right after it
//!   ([`PRECISE_NS`]). Its notches glide there while no modifier is held; a key or a button down
//!   ends the glide. Where the host says which scrolls are a touchpad's fingers' and when they
//!   lift (`super::super::fingers_scrolled`: a Wayland session, or an X server on libinput), the
//!   guest gets them as one gesture, with its beginning and its end, and coasts on from the speed
//!   they lifted at ([`Swipe`]), which either leaves to its client. A key or a button down cancels
//!   a gesture under way and ends the coast; the pointer leaving the window ends it with none.
//! - **Fingers on the guest's trackpad** ([`crate::PointerMotion::touched`]), where it has one, for
//!   what a scroll can't do there, two of the window's own that go as far as the host's
//!   ([`touch::Row`]): a gesture that begins sideways, which a browser then follows back and
//!   forward, and, in a guest whose scroller doesn't take a touchpad's scrolling (an arm64 one, the
//!   host's tablet knowing no gesture of Linux's), one that begins up or down, which then coasts
//!   and stretches a page past its edge. It is the fingers' to its end and scrolls nothing beside
//!   them, also where the window ends it before they lift ([`Way`]). An x86-64 guest's scrolling up
//!   and down stays its scroller's, which does all of that: by the trackpad macOS sets the speed,
//!   and a slow swipe would scroll half as far. 30 mm in 1.5 s scrolls 170 points on the guest's
//!   trackpad (measured, 26.7.2), and 315 by the scroller at any speed (worked out from libinput's
//!   scale). A pinch and its twist, which nothing else carries, go to the trackpad too
//!   (`Input::pinch_begins`). Fingers that come to rest on the touchpad while the guest coasts, from
//!   its scroller or its trackpad, stop it (`Input::fingers_rest`), where the compositor tells of them.
//!   So does a swipe of three fingers or four over the image, for Mission Control and spaces, where
//!   the compositor passes it on and while the guest gets the shell's keys (`Input::swipe_begins`).
//!   A finger more or less makes another gesture of one under way: the first's fingers lift from the
//!   guest's trackpad before the next one's touch it.
//! - **Keys** by position ([`super::keymap`]), one down and one up each: the host's repeats are
//!   dropped, since the guest repeats a held key itself. With no menu of the host's to drive,
//!   every key goes to the guest while the window has the keyboard, and the window holds the
//!   keyboard grab then ([`Input::holds_keyboard`], `crate::grab`), so the compositor's own
//!   shortcuts reach the guest too. Pressing Ctrl, Alt and SDL's GUI key together lifts every key
//!   held, gives the compositor its shortcuts back until the window next gains the keyboard, and
//!   ends a game's lock: the chord the title names, as the host's OS names its keys
//!   (`super::super::HOST_OS`): Ctrl+Alt+Super on Linux, Ctrl+Alt+Win on Windows. Ctrl+Alt+Enter
//!   is the window's too ([`crate::grab::full_screen_chord`]): it takes the window into full
//!   screen or out of it ([`Reaction::full_screen`]), and its Enter never reaches the guest, down,
//!   repeat or up, while its Ctrl and Alt, sent as they went down, come up as the person lets
//!   go. Caps Lock pressed while another window has the keyboard reaches the guest as this one
//!   gains it, or before its next key ([`Input::host_caps_lock`]).
//! - **No stuck keys**: losing the keyboard, the release chord and closing send an up for every
//!   key held; losing the keyboard and closing lift the buttons held too, and so does the start of
//!   a modal loop of Windows' over the window (`Input::modal_loop_started`: moving or sizing
//!   it, its system menu), where SDL's own ups of the keys come only once the loop ends, and the
//!   compositor taking the keyboard for itself while the window keeps its focus
//!   (`Input::keyboard_taken`: another X client's keyboard grab), whose ups
//!   never reach the window.
//! - **While a close's question is open** ([`Input::question_opened`], `crate::close`), nothing of
//!   the window's reaches the guest, no key, button, pointer or wheel, from the close's lift of
//!   every key and button to the answer. A key that goes down after the lift never reaches it,
//!   nor does its up: SDL on Windows hands Alt+F4's close over before F4's down (read from SDL
//!   3.4.22's code, `WIN_WindowProc`), and a question in a dialog of its own takes the ups of the
//!   keys held as it shows (SDL lifts the keys it holds as the window loses the keyboard to the
//!   dialog, and SDL's message box as it shows, `SDL_ResetKeyboard`, their ups coming once it is
//!   answered). The keys and clicks that answer the question are the question's.
//! - **For games**, where the guest has its own mouse ([`crate::PointerMotion`]): while the window
//!   has the keyboard, once the guest's hide of its cursor on every display has outlived the
//!   hide's first move over the image, which the tablet takes, by the settle
//!   ([`crate::game::SETTLE_NS`]), the window locks the host's pointer (SDL's relative mode, its
//!   motion the device's own counts) and hands its motion, its buttons pressed meanwhile and its
//!   wheel's whole notches to the guest's mouse ([`crate::game`]), until the guest shows its
//!   cursor again, where the host's pointer is let go over it; a button comes up by the route it
//!   went down by. The release chord, losing the keyboard and closing let the pointer go where it
//!   was held; the release chord also leaves the rest of that hide to the tablet until the guest
//!   shows its cursor ([`crate::game::Game::released`]).
//! - **Past the image's edge**, where the host gives the window the guest's other displays
//!   ([`crate::PointerBeyond`]): a drag (a button the guest was told is down) moving toward an
//!   edge another display meets, within reach of it, goes on onto it ([`crate::beyond`]). The
//!   window locks the host's pointer (SDL's relative mode, [`Input::take_hold`]) and hands its
//!   motion to the guest's desktop, which sends the guest the pointer, and the buttons and their
//!   changes, on whichever display it lands on, through that display's window; the wheel goes on
//!   where the pointer is. Back over the window's display, out of reach of the edge, the pointer
//!   is unlocked there and is the window's again; the drag's last button up while away unlocks
//!   it where it is, moved nowhere, the guest's cursor left where the drag took it, except where
//!   no warp can move the host's pointer (a Wayland session), where it stays locked and away,
//!   its moves and buttons going on to the guest's desktop, until it comes back over the
//!   window's display ([`Guest::staying_away_after_drops`]); the release chord, losing the
//!   keyboard and closing unlock it where it was held.

use std::collections::VecDeque;
use std::sync::Arc;

use super::super::HOST_OS;
use crate::beyond::Hold;
use crate::config::{
    BUTTON_EXTRA, BUTTON_LEFT, BUTTON_MIDDLE, BUTTON_RIGHT, BUTTON_SIDE, GuestScroll,
    PointerBeyond, PointerMotion, ScrollEvent, ScrollPhase,
};
use crate::geometry;
#[cfg(any(target_os = "windows", test))]
use crate::grab::ProgramKey;
use crate::grab::{self, Grab};
use crate::input::Guest;
pub(crate) use crate::input::{At, ToHost};
use crate::keys::{CAPS_LOCK, KeyEvent, Modifiers, USAGE_CAPS_LOCK};
use crate::scroll::POINTS_PER_LINE;
use crate::touch::{self, Kept, Made, Touchpad};

/// What the window does after an event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Reaction {
    /// The keyboard grab or the window's focus changed: the grab and the title follow it.
    pub(crate) held_changed: bool,
    /// The full-screen chord: the window goes into full screen, or out of it.
    pub(crate) full_screen: bool,
}

/// One SDL wheel event's values.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Wheel {
    /// SDL's whole notches, right then away from the person (`integer_x`, `integer_y`).
    pub(crate) notches: (i32, i32),
    /// SDL's distance in lines, right then away (`x`, `y`): an event's own, in parts of a line where
    /// the device reports them, which `notches` counts at the event that makes a line whole (read
    /// from SDL 3.4.22's `SDL_SendMouseWheel`).
    pub(crate) lines: (f32, f32),
    /// SDL reports the deltas flipped (natural scrolling on).
    pub(crate) flipped: bool,
    /// The event's time, in ns (`timestamp`).
    pub(crate) at: u64,
    /// Whether a touchpad's fingers scrolled it, where the host says so
    /// (`super::super::fingers_scrolled`).
    pub(crate) fingers: bool,
}

/// How long after an event in parts of a line one in whole lines is still the same precise
/// device's, in ns: a touchpad's moves come far closer together, and a hand takes longer from it
/// to a wheel.
const PRECISE_NS: u64 = 100_000_000;

/// How far back a gesture's speed at its end looks, in ns, and how long before the fingers lifted
/// its last scroll may be for them to have been moving still.
const SPEED_NS: u64 = 80_000_000;
const STILL_NS: u64 = 50_000_000;

/// The slowest speed the guest coasts on from, in points a second.
const COAST_LEAST: f64 = 50.0;

/// A touchpad's gesture since its first scroll, where the host says which scrolls are the fingers'.
#[derive(Debug, Default)]
struct Swipe {
    /// Its last scrolls, oldest first: when each came, in ns, and its points, up then left.
    scrolls: VecDeque<(u64, (f64, f64))>,
}

impl Swipe {
    /// Takes a scroll of `by` points at `at`.
    fn moved(&mut self, at: u64, by: (f64, f64)) {
        self.scrolls.push_back((at, by));
        while self.scrolls.len() > 2
            && self
                .scrolls
                .front()
                .is_some_and(|&(then, _)| at.saturating_sub(then) > SPEED_NS)
        {
            self.scrolls.pop_front();
        }
    }

    /// The speed in points a second, up then left, the fingers lifted at `at` with: none where they
    /// had stopped before.
    fn speed(&self, at: u64) -> Option<(f64, f64)> {
        let (&(first, _), &(last, _)) = (self.scrolls.front()?, self.scrolls.back()?);
        if at.saturating_sub(last) > STILL_NS || last <= first {
            return None;
        }
        // The first scroll's distance is from before the time it counts from.
        let sum = |axis: fn(&(f64, f64)) -> f64| -> f64 {
            self.scrolls.iter().skip(1).map(|(_, by)| axis(by)).sum()
        };
        let seconds = (last - first) as f64 / 1e9;
        let speed = (sum(|by| by.0) / seconds, sum(|by| by.1) / seconds);
        (speed.0.hypot(speed.1) >= COAST_LEAST).then_some(speed)
    }
}

/// Where a touchpad's scrolling goes in the guest: decided at its first scroll, until its fingers
/// lift.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    /// To the guest's scroller, or the host's tablet.
    Scrolls,
    /// To the guest's trackpad, as these fingers.
    Fingers(touch::Row),
    /// Nowhere: the window ended the gesture before the fingers lifted.
    Over,
}

/// What the guest coasts on from after a touchpad's gesture.
#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Coast {
    /// Its scroller's, until it ends by itself.
    Scroller,
    /// Its trackpad's, until then, in ns.
    Trackpad(u64),
}

/// How long before the first distance of a gesture its fingers touch the guest's trackpad, in us:
/// a report of a touchpad's.
const TOUCHES_BEFORE_US: u32 = 8000;

/// `ns` on the clock the guest's fingers are told by, in us, never 0, which says none.
fn micros(ns: u64) -> u32 {
    ((ns / 1000) as u32).max(1)
}

/// The `BUTTON_*` bit of SDL's button `button` (`SDL_BUTTON_LEFT` 1 to `SDL_BUTTON_X2` 5), 0 for
/// any other.
pub(crate) fn button_bit(button: u8) -> u32 {
    match button {
        1 => BUTTON_LEFT,
        2 => BUTTON_MIDDLE,
        3 => BUTTON_RIGHT,
        4 => BUTTON_SIDE,
        5 => BUTTON_EXTRA,
        _ => 0,
    }
}

/// `points` in 1/256 point, rounded; 0 for what is not a number.
fn fixed(points: f64) -> i32 {
    if points.is_finite() {
        (points * 256.0)
            .round()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
    } else {
        0
    }
}

/// How far `wheel` scrolls, in points, up then left, in the device's own direction.
fn points(wheel: &Wheel) -> (f64, f64) {
    let sign = if wheel.flipped { -1.0 } else { 1.0 };
    let (right, up) = wheel.lines;
    (
        sign * POINTS_PER_LINE * f64::from(up),
        -sign * POINTS_PER_LINE * f64::from(right),
    )
}

/// One window's input decisions (the module doc).
#[derive(Default)]
pub(crate) struct Input {
    /// What the guest was told is down, and what it is told next (`crate::input`).
    guest: Guest,
    /// Whether the window holds the keyboard grab.
    grab: Grab,
    /// The keys held as the release chord last let the keyboard grab go, in the order they went
    /// down, until the window's line of the grab's letting go takes them ([`Self::take_chord`]).
    chord: Vec<u16>,
    /// Whether the window has the keyboard.
    focused: bool,
    /// When the last wheel event in parts of a line came, in ns.
    precise_at: Option<u64>,
    /// The touchpad's gesture under way in the guest.
    swipe: Option<Swipe>,
    /// Where the touchpad's scrolling goes, and when it last scrolled, in ns, from its first scroll
    /// until its fingers lift.
    way: Option<(Way, u64)>,
    /// The gesture on the host's touchpad whose fingers are on the guest's trackpad
    /// ([`Self::gesture_begins`]).
    touches: Option<touch::Gesture>,
    /// A finger rests on the guest's trackpad for one that touched the host's ([`Self::rests`]).
    resting: bool,
    /// The fingers of a pinch are on the guest's trackpad ([`Self::pinch_begins`]).
    #[cfg(any(target_os = "linux", test))]
    pinches: bool,
    /// The swipe of three fingers or four that is on the guest's trackpad: how many they are, and
    /// where, once they have moved ([`Self::swipe_begins`]).
    #[cfg(any(target_os = "linux", test))]
    swiping: Option<(u32, Option<touch::Row>)>,
    /// What the guest coasts on from since the fingers last lifted.
    #[cfg(any(target_os = "linux", test))]
    coast: Option<Coast>,
    /// Until when the finger that stopped it rests on the guest's trackpad, in ns.
    #[cfg(any(target_os = "linux", test))]
    rests_until: Option<u64>,
    /// What the guest knows of a touchpad of the host's.
    touchpad: Touchpad,
    /// What the log has told of the touchpad's gestures ([`Self::tells`]).
    tale: touch::Tale,
    /// A close's question is open over the window: nothing reaches the guest (the module doc).
    question: bool,
    /// The ways a program made a key the window got since it gained the keyboard
    /// ([`Self::program_key`]).
    #[cfg(any(target_os = "windows", test))]
    program_keys: Vec<ProgramKey>,
    /// The host's own drag took the guest's over, and has the input ([`Self::drag_out_starts`]).
    dragged_out: bool,
}

impl std::fmt::Debug for Input {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Input")
            .field("grab", &self.grab)
            .field("guest", &self.guest)
            .finish_non_exhaustive()
    }
}

impl Input {
    /// Nothing held, no keyboard.
    #[cfg(test)]
    pub(crate) fn new() -> Input {
        Input::default()
    }

    /// `Self::new`, a drag going past the image's edge through `beyond`, and the locked pointer
    /// driving the guest's own mouse `motion` while the guest hides its cursor, where the host
    /// gives each.
    pub(crate) fn with_links(
        beyond: Option<Arc<dyn PointerBeyond>>,
        motion: Option<Arc<dyn PointerMotion>>,
    ) -> Input {
        Input {
            guest: Guest::with_links(beyond, motion),
            ..Input::default()
        }
    }

    /// `self`, a drag's end over another display keeping the pointer gone there where `on`
    /// ([`Guest::staying_away_after_drops`]).
    pub(crate) fn staying_away_after_drops(mut self, on: bool) -> Input {
        self.guest = self.guest.staying_away_after_drops(on);
        self
    }

    /// `self`, on a host with a touchpad where `on` ([`Self::found_touchpad`]).
    #[cfg(any(target_os = "windows", test))]
    pub(crate) fn with_touchpad(mut self, on: bool) -> Input {
        if on {
            self.found_touchpad();
        }
        self
    }

    /// The host has a touchpad: the guest is told as the pointer next moves over the window, and
    /// makes its trackpad ([`PointerMotion::has_touchpad`]).
    fn found_touchpad(&mut self) {
        self.touchpad.found();
    }

    /// Whether a drag has gone past the image's edge.
    #[cfg(test)]
    pub(crate) fn is_away(&self) -> bool {
        self.guest.is_away()
    }

    /// Whether the host's pointer is locked: gone past the image's edge, or driving the guest's
    /// mouse. SDL reports its moves as motion alone ([`Self::moved_by`]).
    pub(crate) fn is_locked(&self) -> bool {
        self.guest.is_locked()
    }

    /// Whether a drag of the guest's that may leave it is under way ([`Guest::drags`]).
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    pub(crate) fn drags(&self) -> bool {
        self.guest.drags()
    }

    /// Whether the guest's pointer is at an edge of its desktop ([`Guest::at_outer_edge`]).
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    pub(crate) fn at_outer_edge(&self, image: geometry::Rect, mode: (u16, u16)) -> bool {
        self.guest.at_outer_edge(image, mode)
    }

    /// The host's own drag takes the guest's over ([`Guest::drag_out_starts`]): nothing the person
    /// does reaches the guest until it ended, so that the pointer stays where the drag left it, and
    /// the button down until the guest has ended its own by Escape.
    #[cfg(any(target_os = "windows", target_os = "linux", test))]
    pub(crate) fn drag_out_starts(&mut self) {
        self.lift_fingers();
        self.guest.drag_out_starts();
        self.dragged_out = true;
    }

    /// The host's own drag took the guest's over and ended ([`Guest::drag_out_ended`]).
    #[cfg(any(target_os = "windows", target_os = "linux", test))]
    pub(crate) fn drag_out_ended(&mut self) {
        self.dragged_out = false;
        self.guest.drag_out_ended();
    }

    /// Whether the input is not the guest's: a close's question's, or the host's own drag's.
    fn is_elsewhere(&self) -> bool {
        self.question || self.dragged_out
    }

    /// Whether the locked pointer drives the guest's own mouse.
    #[cfg(test)]
    pub(crate) fn drives_the_guest_s_mouse(&self) -> bool {
        self.guest.game.is_on()
    }

    /// What the window does with the host's pointer next, taken: lock it as it goes past the
    /// edge, or let it go where it comes back.
    pub(crate) fn take_hold(&mut self) -> Option<Hold> {
        self.guest.take_hold()
    }

    /// The window could not lock the host's pointer: the pointer is the window's again, where it
    /// was held.
    pub(crate) fn lock_refused(&mut self) {
        self.guest.lock_refused();
    }

    /// Whether the window asks for the keyboard grab ([`Grab::holds_keyboard`]): with no click,
    /// until the release chord, which holds until the window next gains the keyboard. The OS holds
    /// it only while the window has the keyboard.
    pub(crate) fn holds_keyboard(&self) -> bool {
        self.grab.holds_keyboard(HOST_OS)
    }

    /// What the title ends with: the release chord while the window has the keyboard and holds
    /// its grab, or a game's lock holds the pointer, in the host's OS's names for its keys
    /// ([`grab::held_suffix`]); nothing otherwise.
    pub(crate) fn title_suffix(&self) -> &'static str {
        grab::held_suffix(
            HOST_OS,
            self.focused && self.holds_keyboard(),
            self.guest.game.is_on(),
        )
    }

    /// What to send, taken.
    pub(crate) fn take(&mut self) -> Vec<ToHost> {
        std::mem::take(&mut self.guest.out)
    }

    /// The pointer moved ([`Guest::moved`]). A place SDL reports while the pointer is locked is
    /// SDL's own (the lock's warp): the pointer's moves are [`Self::moved_by`]'s.
    pub(crate) fn moved(&mut self, at: &At) {
        self.touchpad.tell(self.guest.motion.as_deref());
        if !self.is_elsewhere() {
            self.guest.moved(at, self.focused);
        }
    }

    /// The locked pointer moved by `by` (SDL's relative motion): driving the guest's mouse, by
    /// the device's counts, until the guest shows its cursor; gone past the edge, by the window's
    /// points, on, coming back where it lands on the window's display, away from the edge, or
    /// driving the guest's mouse from where it is once the guest hides its cursor.
    pub(crate) fn moved_by(&mut self, by: (f64, f64), at: &At) {
        if self.is_elsewhere() {
            return;
        }
        if self.guest.game.is_on() {
            self.guest.drive(by, at);
        } else if !self.guest.away_into_game() {
            self.guest.moved_away(by, at);
        }
    }

    /// Button `bit` went down ([`Guest::button_down`]).
    pub(crate) fn button_down(&mut self, bit: u32, at: &At) {
        if self.is_elsewhere() {
            return;
        }
        self.end_glide();
        self.guest.button_down(bit, None, at);
    }

    /// Button `bit` went up ([`Guest::button_up`]).
    pub(crate) fn button_up(&mut self, bit: u32, at: &At) {
        if !self.is_elsewhere() {
            self.guest.button_up(bit, at);
        }
    }

    /// A key or a button went down: what the guest glides of the wheel's notches ends, and so does
    /// a gesture under way, cancelled, as its fingers may have lifted already, unseen: it would
    /// coast on past the press. Fingers that scroll on begin another.
    fn end_glide(&mut self) {
        let swiped = self.swipe.take().is_some();
        if let Some(motion) = &self.guest.motion {
            if swiped {
                motion.scrolled(GuestScroll {
                    precise: true,
                    phase: ScrollPhase::Cancelled,
                    ..GuestScroll::default()
                });
            }
            motion.end_glide();
        }
    }

    /// The wheel turned (the module doc).
    pub(crate) fn wheel(&mut self, mut wheel: Wheel, at: &At) {
        if self.is_elsewhere() {
            return;
        }
        if wheel.fingers {
            self.found_touchpad();
            // Two fingers scroll: a swipe of more is over, before its own end is taken.
            #[cfg(any(target_os = "linux", test))]
            self.swipe_ends(wheel.at);
            let (up, left) = points(&wheel);
            match self.way {
                Some((Way::Fingers(_), _)) => return self.goes((-left, -up), wheel.at),
                Some((Way::Over, _)) => {
                    self.way = Some((Way::Over, wheel.at));
                    return;
                }
                _ => {}
            }
        }
        let (Some(point), Some(_)) = (at.point, at.mode()) else {
            return;
        };
        if self.guest.game.is_on() {
            // The guest's mouse has the wheel's notches, whole. SDL adds up the parts of one that a
            // high-resolution wheel reports, so they go nowhere themselves.
            if !wheel.fingers {
                let sign = if wheel.flipped { -1 } else { 1 };
                let up = wheel.notches.1.saturating_mul(sign);
                if up != 0 {
                    self.guest.game.wheel(self.guest.motion.as_deref(), up);
                    return;
                }
                wheel.lines.1 = 0.0;
            }
        } else if !self.guest.is_away() {
            if !geometry::contains(at.image, point) {
                return;
            }
            self.moved(at);
        }
        let sign = if wheel.flipped { -1 } else { 1 };
        let notches = (
            wheel.notches.1.saturating_mul(sign),
            wheel.notches.0.saturating_mul(-sign),
        );
        let lines = (f64::from(wheel.lines.1), f64::from(wheel.lines.0));
        let (up, left) = points(&wheel);
        let smooth = (fixed(up), fixed(left));
        if notches == (0, 0) && smooth == (0, 0) {
            return;
        }
        let begins = wheel.fingers && self.way.is_none();
        if begins && left.abs() > up.abs() && self.begins_as_fingers((-left, -up), wheel.at, at) {
            return;
        }
        // Lines in parts are a precise device's (a touchpad's), and so are whole ones among them;
        // whole lines alone, a wheel's notches.
        let precise = wheel.fingers
            || lines.0.fract() != 0.0
            || lines.1.fract() != 0.0
            || self
                .precise_at
                .is_some_and(|then| wheel.at.saturating_sub(then) < PRECISE_NS);
        if precise {
            self.precise_at = Some(wheel.at);
        }
        // With a modifier held a notch may mean something else than scrolling (a zoom), so it
        // stays whole.
        let scroll = GuestScroll {
            delta: if precise { smooth } else { notches },
            precise,
            glide: !precise && self.guest.keys.held_modifiers() == Modifiers::default(),
            phase: match (wheel.fingers, &self.swipe) {
                (false, _) => ScrollPhase::None,
                (true, None) => ScrollPhase::Began,
                (true, Some(_)) => ScrollPhase::Changed,
            },
            ..GuestScroll::default()
        };
        if !wheel.fingers {
            self.end_swipe(None);
        }
        let motion = self.guest.motion.as_ref();
        let took = motion.is_some_and(|motion| motion.scrolled(scroll));
        if begins && !took && self.begins_as_fingers((-left, -up), wheel.at, at) {
            return;
        }
        if wheel.fingers {
            self.way = Some((Way::Scrolls, wheel.at));
        }
        if !took {
            self.guest.out.push(ToHost::Scroll(ScrollEvent {
                dy: smooth.0,
                dx: smooth.1,
                notches,
                ..ScrollEvent::default()
            }));
        } else if wheel.fingers {
            let by = (f64::from(smooth.0) / 256.0, f64::from(smooth.1) / 256.0);
            self.swipe.get_or_insert_default().moved(wheel.at, by);
        }
    }

    /// The touchpad's scrolling begins at `ns` by `by`, right and down, with the pointer at `at`:
    /// whether it goes to the guest's trackpad as two fingers ([`Self::gesture_begins`]).
    fn begins_as_fingers(&mut self, by: (f64, f64), ns: u64, at: &At) -> bool {
        let begins = self.gesture_begins(at);
        if begins {
            let row = touch::Row::new(2, by);
            let before = micros(ns).wrapping_sub(TOUCHES_BEFORE_US).max(1);
            self.fingers(&row.fingers(), touch::ROW_PAD, before);
            self.way = Some((Way::Fingers(row), ns));
            self.goes(by, ns);
        }
        begins
    }

    /// The fingers the touchpad's scrolling is on the guest's trackpad went `by` at `ns`.
    fn goes(&mut self, by: (f64, f64), ns: u64) {
        if let Some((Way::Fingers(row), last)) = &mut self.way {
            row.moved(by);
            *last = ns;
            let fingers = row.fingers();
            self.fingers(&fingers, touch::ROW_PAD, micros(ns));
        }
    }

    /// A gesture of two fingers or more begins on the host's touchpad with the pointer at `at`:
    /// whether the window takes it for the guest's trackpad. It does over the image, where the
    /// guest has one; the wheel's events of a gesture it leaves come as they would without it. It
    /// leaves one on a touchpad the guest has not heard of, plugged in since the window opened: the
    /// guest makes its trackpad only then.
    pub(crate) fn gesture_begins(&mut self, at: &At) -> bool {
        self.lift_fingers();
        self.rests(false);
        let known = self.touchpad == Touchpad::Told;
        self.found_touchpad();
        let goes = self.goes_to_trackpad(at);
        let takes = self.tells(Made::Two, if known { goes } else { Err(Kept::NotHeard) });
        if takes {
            self.end_swipe(None);
            self.moved(at);
            self.touches = Some(Default::default());
        }
        takes
    }

    /// Whether a gesture that begins with the pointer at `at` goes to the guest's trackpad, or why
    /// it does not: it does over the image, where the guest has one and the input is the guest's.
    fn goes_to_trackpad(&self, at: &At) -> Result<(), Kept> {
        if self.is_elsewhere() {
            Err(Kept::Elsewhere)
        } else if self.guest.is_locked() {
            Err(Kept::Locked)
        } else if at.over_image().is_none() {
            Err(Kept::OffImage)
        } else if !self.takes_touches() {
            Err(Kept::NoTrackpad)
        } else {
            Ok(())
        }
    }

    /// Whether the gesture `made` goes to the guest's trackpad, as `went` says, whose first such
    /// outcome is told in the log ([`touch::Tale`]).
    fn tells(&mut self, made: Made, went: Result<(), Kept>) -> bool {
        if let Some(line) = self.tale.line(made, went) {
            log::info!("{line}");
        }
        went.is_ok()
    }

    /// Whether the guest has a trackpad and the input is the guest's.
    fn takes_touches(&self) -> bool {
        let motion = self.guest.motion.as_ref();
        !self.is_elsewhere() && motion.is_some_and(|motion| motion.takes_touches())
    }

    /// Whether the guest gets the touchpad's gestures the host's own shell acts on, of three fingers
    /// and four: as it gets the shell's keys, while the window has the keyboard and holds its grab
    /// ([`Self::holds_keyboard`]).
    pub(crate) fn takes_shell_gestures(&self) -> bool {
        self.focused && self.holds_keyboard() && self.takes_touches()
    }

    /// Such a gesture begins, wherever the pointer is: whether the window takes it for
    /// the guest's trackpad.
    pub(crate) fn shell_gesture_begins(&mut self) -> bool {
        self.lift_fingers();
        self.rests(false);
        let went = if self.takes_shell_gestures() {
            Ok(())
        } else if self.is_elsewhere() {
            Err(Kept::Elsewhere)
        } else if !self.takes_touches() {
            Err(Kept::NoTrackpad)
        } else {
            Err(Kept::NoKeyboard)
        };
        let takes = self.tells(Made::More, went);
        if takes {
            self.end_swipe(None);
            self.touches = Some(Default::default());
        }
        takes
    }

    /// The fingers of the gesture the window took are at `fingers` on the host's touchpad, `pad`
    /// wide and high in 1/100 mm, at `time_us`: the guest's trackpad has them, or none where they
    /// lifted. Nothing where the window has ended the gesture itself. How long the guest coasts on,
    /// in ms, where they lifted and it does ([`touch::Gesture::coast`]): a finger that touches the
    /// host's touchpad meanwhile stops it ([`Self::rests`]).
    pub(crate) fn fingers(
        &mut self,
        fingers: &[touch::Finger],
        pad: (i32, i32),
        time_us: u32,
    ) -> Option<u32> {
        let gesture = self.touches.as_mut()?;
        let told = gesture.fingers(fingers, pad, time_us)?;
        self.guest.motion.as_ref()?.touched(&told, time_us);
        told.is_empty().then(|| gesture.coast(time_us)).flatten()
    }

    /// A finger touched the host's touchpad where the guest still coasts from a gesture
    /// (`on`), or it is time to lift the finger that then rests on the guest's trackpad: the guest
    /// stops, as at any finger's touch, and makes nothing else of it.
    pub(crate) fn rests(&mut self, on: bool) {
        if on == self.resting || on && (self.touches_now() || self.is_elsewhere()) {
            return;
        }
        self.resting = on;
        if let Some(motion) = &self.guest.motion {
            let finger = [touch::REST];
            motion.touched(if on { &finger } else { &[] }, 0);
        }
    }

    /// Whether the fingers of a gesture are on the guest's trackpad.
    fn touches_now(&self) -> bool {
        self.touches.as_ref().is_some_and(|gesture| gesture.is_on())
    }

    /// The gesture the window took ends here, whatever its fingers do on the host's touchpad after
    /// it: they lift from the guest's trackpad.
    pub(crate) fn lift_fingers(&mut self) {
        let mut lifted = false;
        if let Some((way @ Way::Fingers(_), _)) = &mut self.way {
            *way = Way::Over;
        }
        if let Some(mut gesture) = self.touches.take() {
            lifted = gesture.end().is_some();
        }
        #[cfg(any(target_os = "linux", test))]
        {
            lifted |= std::mem::take(&mut self.pinches);
            self.swiping = None;
        }
        if let (true, Some(motion)) = (lifted, &self.guest.motion) {
            motion.touched(&[], 0);
        }
    }

    /// Two fingers begin to pinch on the host's touchpad, with the pointer at `at`: over
    /// the image, where the guest has a trackpad, it gets two fingers of its own there, which
    /// [`Self::pinched`] moves. Linux's window systems tell how far the fingers have come apart and
    /// not where they are.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn pinch_begins(&mut self, at: &At, time_us: u32) {
        self.lift_fingers();
        self.rests(false);
        self.found_touchpad();
        self.moved(at);
        let went = self.goes_to_trackpad(at);
        if self.tells(Made::Pinch, went) {
            self.end_swipe(None);
            self.pinches = true;
            self.pinched(1.0, 0.0, time_us);
        }
    }

    /// The pinching fingers are `scale` times as far apart at `time_us` as they began, and turned by
    /// `degrees` against the clock.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn pinched(&mut self, scale: f64, degrees: f64, time_us: u32) {
        if let (true, Some(motion)) = (self.pinches, &self.guest.motion) {
            motion.touched(&touch::turned(scale, degrees), time_us);
        }
    }

    /// `count` fingers begin to swipe on the host's touchpad at `ns`, with the pointer at `at`: three
    /// or four, over the image, go to the guest's trackpad as its shell's gesture does
    /// ([`Self::shell_gesture_begins`]), from their first distance on ([`Self::swiped`]). Whatever
    /// two of them did before is over, and what the guest coasts stops. Nothing for a swipe that was
    /// over before the touchpad last scrolled, which the window hears of first.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn swipe_begins(&mut self, count: u32, ns: u64, at: &At) {
        if self.scrolled_at().is_some_and(|last| last > ns) {
            return;
        }
        self.lift_fingers();
        self.way = None;
        self.end_swipe(None);
        if let (Some(Coast::Scroller), Some(motion)) = (self.coast.take(), &self.guest.motion) {
            motion.end_glide();
        }
        self.found_touchpad();
        self.moved(at);
        let went = match count {
            0..=2 => return,
            3 | 4 => self.goes_to_trackpad(at),
            _ => Err(Kept::TooMany),
        };
        let begins = match went {
            Ok(()) => self.shell_gesture_begins(),
            Err(_) => self.tells(Made::More, went),
        };
        if begins {
            self.swiping = Some((count, None));
        }
    }

    /// The swiping fingers went `by`, right and down, at `ns`. They lift from the guest's trackpad
    /// where it gets the shell's gestures no more, and stay off it until another swipe begins.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn swiped(&mut self, by: (f64, f64), ns: u64) {
        let Some((count, row)) = self.swiping else {
            return;
        };
        if !self.takes_shell_gestures() {
            return self.lift_fingers();
        }
        if by == (0.0, 0.0) {
            return;
        }
        let mut row = row.unwrap_or_else(|| {
            let row = touch::Row::new(count, by);
            let before = micros(ns).wrapping_sub(TOUCHES_BEFORE_US).max(1);
            self.fingers(&row.fingers(), touch::ROW_PAD, before);
            row
        });
        row.moved(by);
        self.fingers(&row.fingers(), touch::ROW_PAD, micros(ns));
        self.swiping = Some((count, Some(row)));
    }

    /// The swiping fingers lifted at `ns`, or go on as another gesture: they lift from the guest's
    /// trackpad.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn swipe_ends(&mut self, ns: u64) {
        if self.swiping.take().is_some() {
            self.fingers(&[], touch::ROW_PAD, micros(ns));
            self.touches = None;
        }
    }

    /// The touchpad's fingers lifted at `at`, in ns: the guest's gesture ends, and coasts on at the
    /// speed they had, which Linux's window systems leave to their client. macOS works that out
    /// itself of fingers on its trackpad.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn fingers_lifted(&mut self, at: u64) {
        if let Some((Way::Fingers(_), _)) = self.way.take() {
            let coasts = self.fingers(&[], touch::ROW_PAD, micros(at));
            self.touches = None;
            self.coast = coasts.map(|ms| Coast::Trackpad(at + u64::from(ms) * 1_000_000));
        }
        if self.end_swipe(Some(at)) {
            self.coast = Some(Coast::Scroller);
        }
    }

    /// Fingers came to rest on the host's touchpad, at `now` in ns: what the guest coasts on from
    /// the last gesture stops, as macOS stops it at a touch of its own trackpad, where a finger then
    /// rests for [`touch::REST_MS`].
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn fingers_rest(&mut self, now: u64) {
        match self.coast.take() {
            Some(Coast::Scroller) => {
                if let Some(motion) = &self.guest.motion {
                    motion.end_glide();
                }
            }
            Some(Coast::Trackpad(until)) if now < until => {
                self.rests(true);
                let rested = now + u64::from(touch::REST_MS) * 1_000_000;
                self.rests_until = self.resting.then_some(rested);
            }
            _ => {}
        }
    }

    /// The finger that stopped the guest's coasting lifts, where it has rested long enough at
    /// `now`.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn rested(&mut self, now: u64) {
        if self.rests_until.is_some_and(|until| until <= now) {
            self.rests_until = None;
            self.rests(false);
        }
    }

    /// When the touchpad last scrolled in the gesture under way, in ns.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn scrolled_at(&self) -> Option<u64> {
        self.way.map(|(_, last)| last)
    }

    /// The pointer left the window (another window opened under it, or a shortcut switched the
    /// workspace): the fingers' lift goes to no one here, so the guest's gesture ends where it is.
    pub(crate) fn pointer_left(&mut self) {
        #[cfg(any(target_os = "linux", test))]
        let swiping = self.swiping.is_some();
        #[cfg(not(any(target_os = "linux", test)))]
        let swiping = false;
        if swiping || matches!(self.way, Some((Way::Fingers(_), _))) {
            self.lift_fingers();
        }
        self.way = None;
        self.end_swipe(None);
    }

    /// Whether a touchpad's gesture is under way, whose end is still to be seen, or a finger is to
    /// lift that stopped what the guest coasted: how long the window may wait at `now` before it
    /// looks again, in ms, short while the guest would coast on from the gesture.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn swipe_wait(&self, now: u64) -> Option<i32> {
        let gesture = self.scrolled_at().map(|last| {
            if now.saturating_sub(last) > STILL_NS {
                50
            } else {
                10
            }
        });
        let rest = (self.rests_until).map(|until| (until.saturating_sub(now) / 1_000_000) as i32);
        gesture.into_iter().chain(rest.map(|ms| ms + 1)).min()
    }

    /// Ends the guest's gesture where one is under way: coasting on where the fingers lifted at a
    /// time, `lifted`, and were moving. Whether it coasts.
    fn end_swipe(&mut self, lifted: Option<u64>) -> bool {
        let Some(swipe) = self.swipe.take() else {
            return false;
        };
        let speed = lifted.and_then(|at| swipe.speed(at));
        if let Some(motion) = &self.guest.motion {
            motion.scrolled(GuestScroll {
                delta: speed.map_or((0, 0), |(up, left)| (fixed(up), fixed(left))),
                precise: true,
                phase: ScrollPhase::Ended,
                coast: speed.is_some(),
                ..GuestScroll::default()
            });
        }
        speed.is_some()
    }

    /// A key, `usage`, went down (`down`) or up; `repeat` for the host's repeat of a held key.
    pub(crate) fn key(&mut self, usage: u16, down: bool, repeat: bool) -> Reaction {
        if !self.focused || self.is_elsewhere() {
            return Reaction::default();
        }
        if !down {
            if let Some(event) = self.guest.keys.key_up(usage) {
                self.guest.send_keys([event]);
            }
            return Reaction::default();
        }
        // The guest is not told this Enter is down, so its repeats and its up send nothing.
        if !repeat && grab::full_screen_chord(usage, self.guest.keys.held_modifiers()) {
            return Reaction {
                full_screen: true,
                ..Reaction::default()
            };
        }
        if let Some(event) = self.guest.keys.key_down(usage, repeat) {
            if usage == USAGE_CAPS_LOCK {
                CAPS_LOCK.pressed();
            }
            self.end_glide();
            self.guest.send_keys([event]);
        }
        if self.grab.release_chord(
            self.guest.keys.held_modifiers(),
            HOST_OS,
            self.guest.game.is_on(),
        ) {
            let held = self.guest.keys.held().to_vec();
            let reaction = self.release();
            if reaction.held_changed {
                self.chord = held;
            }
            return reaction;
        }
        Reaction::default()
    }

    /// The host's Caps Lock is on, or off (`on`), seen as the window gains the keyboard, or at a key
    /// other than Caps Lock going down, ahead of it: changed while another window had the keyboard,
    /// the guest's follows ([`CAPS_LOCK`]). Not while the guest has it held, as the host's changes
    /// at its press or at its up.
    pub(crate) fn host_caps_lock(&mut self, on: bool) {
        if !self.focused || self.is_elsewhere() || self.guest.keys.is_held(USAGE_CAPS_LOCK) {
            return;
        }
        if CAPS_LOCK.follows(on) {
            let pressed = KeyEvent::caps_lock_pressed();
            self.guest.send_keys(pressed);
        }
    }

    /// The keys held as the release chord last let the keyboard grab go, in the order they went
    /// down, taken: none where no chord has let it go since they were last taken (a chord that
    /// ends a game's lock alone keeps none), for the window's line (`crate::grab::keyboard_line`).
    pub(crate) fn take_chord(&mut self) -> Vec<u16> {
        std::mem::take(&mut self.chord)
    }

    /// The window gained the keyboard: it holds the keyboard grab again after a release
    /// ([`Grab::focus_gained`]), and the title names the chord where it does.
    pub(crate) fn focus_gained(&mut self) -> Reaction {
        self.focused = true;
        #[cfg(any(target_os = "windows", test))]
        self.program_keys.clear();
        let regrab = self.grab.focus_gained();
        Reaction {
            held_changed: regrab || self.holds_keyboard(),
            ..Reaction::default()
        }
    }

    /// The window lost the keyboard: every key and button held is lifted, a game's lock and a
    /// drag gone past the edge let go, and the title names no chord. The OS lets the keyboard
    /// grab go with the keyboard.
    pub(crate) fn focus_lost(&mut self) -> Reaction {
        self.focused = false;
        self.lift_fingers();
        self.guest.let_go();
        Reaction {
            held_changed: self.holds_keyboard(),
            ..Reaction::default()
        }
    }

    /// The VM or its picture stands (`stands`), or goes on: the window holds neither the keyboard
    /// ([`Grab::stands`]) nor the host's pointer meanwhile ([`Guest::stands`]).
    pub(crate) fn stands(&mut self, stands: bool) {
        self.grab.stands(stands);
        self.guest.stands(stands);
    }

    /// The compositor took the keyboard for itself while the window keeps its focus (on X11 a
    /// grab of another client's, `FocusOut` in `NotifyGrab` mode, which SDL passes over): every
    /// key and button held is lifted at once, as their ups never reach the window. The keys
    /// pressed after it come as ever, once the window has the keyboard back.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn keyboard_taken(&mut self) {
        if !self.focused {
            return;
        }
        self.guest.lift();
    }

    /// A modal loop of the host's started over the window (on Windows: moving or sizing it, its
    /// system menu, `super::super::windows`): every key and button held is lifted at once, the
    /// keyboard and its grab kept. SDL lifts the keys it holds there too, but their ups reach the
    /// window only once the loop ends, and then send nothing, as the keys are no longer held.
    #[cfg(any(target_os = "windows", test))]
    pub(crate) fn modal_loop_started(&mut self) {
        self.lift_fingers();
        self.guest.lift();
    }

    /// A key came that a program made this way (on Windows, `super::super::windows`): whether the
    /// window's line of it is due, once each way since the window gained the keyboard. The key
    /// itself goes to the guest as any other.
    #[cfg(any(target_os = "windows", test))]
    pub(crate) fn program_key(&mut self, key: ProgramKey) -> bool {
        let due = self.focused && !self.program_keys.contains(&key);
        if due {
            self.program_keys.push(key);
        }
        due
    }

    /// The release chord: every key held is lifted, the compositor has its shortcuts until the
    /// window next gains the keyboard ([`Grab::release`]), and a game's lock and a drag gone past
    /// the edge let the pointer go where it was held; the rest of a hide the pointer drove the
    /// guest's mouse in is the tablet's ([`crate::game::Game::released`]).
    pub(crate) fn release(&mut self) -> Reaction {
        self.guest.release();
        Reaction {
            held_changed: self.grab.release(),
            ..Reaction::default()
        }
    }

    /// The window is closing: every key and button held is lifted.
    pub(crate) fn closing(&mut self) {
        self.lift_fingers();
        self.rests(false);
        self.end_swipe(None);
        self.guest.let_go();
    }

    /// A close's question opened over the window: every key and button held is lifted, a lock
    /// lets go, and nothing reaches the guest until it is answered ([`Self::question_answered`], the
    /// module doc).
    pub(crate) fn question_opened(&mut self) {
        self.closing();
        self.question = true;
    }

    /// The question was answered: the input goes on. Nothing is held in the guest: what went down
    /// while the question was open never reached it, so its ups go nowhere either.
    pub(crate) fn question_answered(&mut self) {
        self.question = false;
    }

    /// The guest showed or hid its cursor: driving the guest's mouse, the pointer is the
    /// window's again once the guest shows it, the host's pointer let go over it.
    pub(crate) fn cursor_changed(&mut self, at: &At) {
        self.guest.cursor_changed(at);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::SETTLE_NS;
    use crate::game::tests::Mouse;
    use crate::geometry::Rect;
    use crate::input::PointerAt;
    use crate::input::tests::RightOfIt;

    /// A 100×50 image at the window's origin, a 200×100 guest mode, the pointer at `point`.
    fn at(point: (f64, f64)) -> At {
        At {
            point: Some(point),
            image: Rect {
                x: 0.0,
                y: 0.0,
                width: 100.0,
                height: 50.0,
            },
            guest: Some((200, 100)),
            cursor: None,
        }
    }

    /// An input whose window has the keyboard.
    fn focused() -> Input {
        let mut input = Input::new();
        input.focus_gained();
        input
    }

    /// The pointer event at guest pixel `(x, y)` with `buttons`.
    fn pointer(x: u16, y: u16, buttons: u32) -> ToHost {
        ToHost::Pointer(PointerAt {
            at: (x, y),
            mode: (200, 100),
            buttons,
        })
    }

    /// The wheel's event with `notches` and its `smooth` distance.
    fn turned(notches: (i32, i32), smooth: (i32, i32)) -> ToHost {
        ToHost::Scroll(ScrollEvent {
            dy: smooth.0,
            dx: smooth.1,
            notches,
            ..ScrollEvent::default()
        })
    }

    /// The click that focuses the window is sent, down and up, as any other: no click is spent on
    /// anything else; a click in a window that never had the keyboard is sent too
    #[test]
    fn the_click_that_focuses_the_window_is_sent() {
        let mut input = Input::new();
        input.focus_gained();
        input.button_down(BUTTON_LEFT, &at((10.0, 10.0)));
        input.button_up(BUTTON_LEFT, &at((10.0, 10.0)));
        assert_eq!(
            input.take(),
            vec![pointer(20, 20, BUTTON_LEFT), pointer(20, 20, 0)]
        );
        let mut unfocused = Input::new();
        unfocused.button_down(BUTTON_LEFT, &at((10.0, 10.0)));
        assert_eq!(unfocused.take(), vec![pointer(20, 20, BUTTON_LEFT)]);
    }

    /// A click in the image is sent; one outside it starts nothing
    #[test]
    fn a_click_in_the_image_is_sent_and_one_outside_starts_nothing() {
        let mut input = focused();
        input.button_down(BUTTON_RIGHT, &at((120.0, 10.0)));
        assert_eq!(input.take(), vec![]);
        input.button_down(BUTTON_RIGHT, &at((50.0, 25.0)));
        assert_eq!(input.take(), vec![pointer(100, 50, BUTTON_RIGHT)]);
    }

    /// A drag ends in the guest wherever the button comes up, held at the nearest edge
    #[test]
    fn a_drag_ends_in_the_guest_outside_the_window() {
        let mut input = focused();
        input.button_down(BUTTON_LEFT, &at((10.0, 10.0)));
        input.moved(&at((150.0, 10.0)));
        input.button_up(BUTTON_LEFT, &at((150.0, 10.0)));
        assert_eq!(
            input.take(),
            vec![
                pointer(20, 20, BUTTON_LEFT),
                pointer(199, 20, BUTTON_LEFT),
                pointer(199, 20, 0),
            ]
        );
    }

    /// Host repeats are dropped; each key is one down and one up
    #[test]
    fn host_repeats_are_dropped() {
        let mut input = focused();
        input.key(0x04, true, false);
        input.key(0x04, true, true);
        input.key(0x04, false, false);
        assert_eq!(
            input.take(),
            vec![
                ToHost::Key(KeyEvent::down(0x04)),
                ToHost::Key(KeyEvent::up(0x04))
            ]
        );
    }

    /// Caps Lock pressed in another of the host's windows reaches the guest as the window gains the
    /// keyboard, or before its next key; one pressed in the window goes as it is pressed, and once
    #[test]
    fn caps_lock_pressed_elsewhere_reaches_the_guest_with_the_keyboard() {
        let caps_lock = KeyEvent::caps_lock_pressed().map(ToHost::Key);
        let mut input = Input::new();
        input.host_caps_lock(true);
        assert_eq!(input.take(), vec![], "without the keyboard");
        input.focus_gained();
        input.host_caps_lock(true);
        assert_eq!(input.take(), caps_lock);
        input.host_caps_lock(true);
        assert_eq!(input.take(), vec![]);
        // Pressed in the window: another key while it is held says nothing of it.
        input.key(USAGE_CAPS_LOCK, true, false);
        input.host_caps_lock(true);
        input.key(USAGE_CAPS_LOCK, false, false);
        input.host_caps_lock(false);
        assert_eq!(input.take(), caps_lock);
        // On in another window.
        input.focus_lost();
        input.focus_gained();
        input.host_caps_lock(true);
        assert_eq!(input.take(), caps_lock);
    }

    /// The window holds the keyboard grab with no click, and the title names the release chord
    /// while it has the keyboard; Ctrl+Alt+Super (Ctrl+Alt+Win on Windows: SDL's GUI key) lifts
    /// every key and gives the compositor its shortcuts back until the window next gains the
    /// keyboard, where it holds the grab again; meanwhile the chord's keys are the guest's
    #[test]
    fn the_release_chord_gives_the_keyboard_back_until_the_window_next_gains_it() {
        let mut input = Input::new();
        assert!(input.holds_keyboard());
        assert_eq!(input.title_suffix(), "", "no keyboard yet");
        assert!(input.focus_gained().held_changed);
        assert_eq!(
            input.title_suffix(),
            grab::held_suffix(HOST_OS, true, false)
        );
        input.key(0xE0, true, false);
        input.key(0xE2, true, false);
        let r = input.key(0xE3, true, false);
        assert!(r.held_changed && !input.holds_keyboard());
        assert_eq!(
            input.take(),
            vec![
                ToHost::Key(KeyEvent::down(0xE0)),
                ToHost::Key(KeyEvent::down(0xE2)),
                ToHost::Key(KeyEvent::down(0xE3)),
                ToHost::Key(KeyEvent::up(0xE3)),
                ToHost::Key(KeyEvent::up(0xE2)),
                ToHost::Key(KeyEvent::up(0xE0)),
            ]
        );
        assert_eq!(input.title_suffix(), "");
        // Released, the chord is the guest's keys.
        input.key(0xE0, true, false);
        input.key(0xE2, true, false);
        assert!(!input.key(0xE3, true, false).held_changed);
        assert_eq!(input.take().len(), 3);
        assert!(!input.focus_lost().held_changed);
        input.take();
        assert!(input.focus_gained().held_changed);
        assert!(input.holds_keyboard());
        assert_eq!(
            input.title_suffix(),
            grab::held_suffix(HOST_OS, true, false)
        );
    }

    /// The release chord that lets the keyboard grab go keeps the keys held then, in the order
    /// they went down, which the window's line of the letting go takes once; the chord again,
    /// with the grab already let go, keeps none
    #[test]
    fn the_release_chord_records_its_keys_once() {
        let mut input = focused();
        assert_eq!(input.take_chord(), Vec::<u16>::new());
        input.key(0x04, true, false);
        input.key(0xE2, true, false);
        input.key(0xE0, true, false);
        assert!(input.key(0xE3, true, false).held_changed);
        assert_eq!(input.take_chord(), vec![0x04, 0xE2, 0xE0, 0xE3]);
        assert_eq!(input.take_chord(), Vec::<u16>::new());
        input.key(0xE3, true, false);
        input.key(0xE0, true, false);
        assert!(!input.key(0xE2, true, false).held_changed);
        assert_eq!(input.take_chord(), Vec::<u16>::new());
    }

    /// Ctrl+Alt+Enter, from either hand and either Enter, asks for full screen once at each press,
    /// whatever the host repeats, and the grab stays; the guest gets Ctrl and Alt, down and up,
    /// and no Enter. The window losing the keyboard as it changes lifts them, and their own ups
    /// then send nothing
    #[test]
    fn the_full_screen_chord_leaves_nothing_of_its_enter_in_the_guest() {
        for (ctrl, alt, enter) in [(0xE0, 0xE2, 0x28), (0xE4, 0xE6, 0x58)] {
            let mut input = focused();
            input.key(ctrl, true, false);
            input.key(alt, true, false);
            input.take();
            let toggles = |input: &mut Input| {
                let first = input.key(enter, true, false);
                let repeat = input.key(enter, true, true);
                let up = input.key(enter, false, false);
                assert!(!first.held_changed && input.holds_keyboard());
                assert_eq!((repeat, up), (Reaction::default(), Reaction::default()));
                first.full_screen
            };
            assert!(toggles(&mut input) && toggles(&mut input));
            assert_eq!(input.take(), vec![], "no Enter");
            input.key(alt, false, false);
            input.key(ctrl, false, false);
            let ups = [alt, ctrl].map(|usage| ToHost::Key(KeyEvent::up(usage)));
            assert_eq!(input.take(), ups);

            input.key(ctrl, true, false);
            input.key(alt, true, false);
            assert!(input.key(enter, true, false).full_screen);
            input.take();
            input.focus_lost();
            assert_eq!(input.take(), ups);
            input.focus_gained();
            for usage in [enter, alt, ctrl] {
                input.key(usage, false, false);
            }
            assert_eq!(input.take(), vec![]);
        }
    }

    /// Enter without Ctrl and Alt, or with Shift or Super too, is the guest's, as is one held
    /// since before them; a window without the keyboard, or with a question open, asks for no
    /// full screen
    #[test]
    fn any_other_enter_is_the_guest_s() {
        let enter = ToHost::Key(KeyEvent::down(0x28));
        for held in [
            &[][..],
            &[0xE0],
            &[0xE2],
            &[0xE0, 0xE3],
            &[0xE0, 0xE2, 0xE1],
        ] {
            let mut input = focused();
            for &usage in held {
                input.key(usage, true, false);
            }
            input.take();
            assert!(!input.key(0x28, true, false).full_screen, "{held:X?}");
            assert_eq!(input.take(), vec![enter], "{held:X?}");
        }
        let mut input = focused();
        for usage in [0x28, 0xE0, 0xE2] {
            input.key(usage, true, false);
        }
        assert!(!input.key(0x28, true, true).full_screen);
        input.question_opened();
        assert!(!input.key(0x28, true, false).full_screen);
        let mut unfocused = Input::new();
        for usage in [0xE0, 0xE2] {
            unfocused.key(usage, true, false);
        }
        assert!(!unfocused.key(0x28, true, false).full_screen);
    }

    /// Nothing holds the pointer: it is sent over the image alone, and outside it only in a drag,
    /// held at the image's edge, which ends there
    #[test]
    fn outside_the_image_the_pointer_is_sent_only_in_a_drag() {
        let mut input = focused();
        input.moved(&at((10.0, 10.0)));
        input.moved(&at((120.0, 10.0)));
        assert_eq!(
            input.take(),
            vec![pointer(20, 20, 0)],
            "none outside the image"
        );
        input.button_down(BUTTON_LEFT, &at((10.0, 10.0)));
        input.moved(&at((120.0, 10.0)));
        input.button_up(BUTTON_LEFT, &at((120.0, 10.0)));
        input.moved(&at((130.0, 10.0)));
        assert_eq!(
            input.take(),
            vec![
                pointer(20, 20, BUTTON_LEFT),
                pointer(199, 20, BUTTON_LEFT),
                pointer(199, 20, 0),
            ]
        );
        assert_eq!(input.take_hold(), None);
    }

    /// Losing the keyboard lifts every key and button, and the title names no chord
    #[test]
    fn losing_the_keyboard_leaves_nothing_stuck() {
        let mut input = focused();
        input.button_down(BUTTON_LEFT, &at((10.0, 10.0)));
        input.key(0x04, true, false);
        input.take();
        let r = input.focus_lost();
        assert!(r.held_changed);
        assert_eq!(input.title_suffix(), "");
        assert_eq!(
            input.take(),
            vec![ToHost::Key(KeyEvent::up(0x04)), pointer(20, 20, 0)]
        );
        input.key(0x05, true, false);
        assert_eq!(input.take(), vec![], "no keys without the keyboard");
    }

    /// A key a program made is told once each way while the window has the keyboard, and again
    /// after the window next gains it; a window without the keyboard tells none
    #[test]
    fn a_program_s_keys_are_told_once_each_time_the_window_gains_the_keyboard() {
        let mut input = Input::new();
        assert!(!input.program_key(ProgramKey::Posted), "no keyboard yet");
        for _ in 0..2 {
            input.focus_gained();
            assert!(input.program_key(ProgramKey::Made));
            assert!(!input.program_key(ProgramKey::Made));
            assert!(input.program_key(ProgramKey::Posted));
            assert!(!input.program_key(ProgramKey::Posted));
            input.focus_lost();
            assert!(!input.program_key(ProgramKey::Made), "the keyboard lost");
        }
    }

    /// A modal loop's start (on Windows: moving or sizing the window, its system menu) lifts every
    /// key and button held at once, the keyboard's grab kept; SDL's own ups of them, which reach
    /// the window only once the loop ends, send nothing then, and the input goes on
    #[test]
    fn a_modal_loop_s_start_leaves_nothing_stuck() {
        let mut input = focused();
        input.button_down(BUTTON_LEFT, &at((10.0, 10.0)));
        input.key(0x04, true, false);
        input.take();
        input.modal_loop_started();
        assert!(input.holds_keyboard());
        assert_eq!(
            input.take(),
            vec![ToHost::Key(KeyEvent::up(0x04)), pointer(20, 20, 0)]
        );
        input.key(0x04, false, false);
        input.button_up(BUTTON_LEFT, &at((10.0, 10.0)));
        assert_eq!(input.take(), vec![], "SDL's ups once the loop ends");
        input.key(0x05, true, false);
        assert_eq!(input.take(), vec![ToHost::Key(KeyEvent::down(0x05))]);
    }

    /// The compositor taking the keyboard while the window keeps its focus (another X client's
    /// keyboard grab) lifts every key and button held at once, Super among them: their ups never
    /// reach the window. A window without the keyboard sends nothing, and the input goes on
    #[test]
    fn the_compositor_taking_the_keyboard_leaves_nothing_stuck() {
        let mut input = focused();
        input.button_down(BUTTON_LEFT, &at((10.0, 10.0)));
        input.key(0xE3, true, false);
        input.take();
        input.keyboard_taken();
        assert_eq!(
            input.take(),
            vec![ToHost::Key(KeyEvent::up(0xE3)), pointer(20, 20, 0)]
        );
        input.key(0x05, true, false);
        assert_eq!(input.take(), vec![ToHost::Key(KeyEvent::down(0x05))]);
        input.focus_lost();
        input.take();
        input.keyboard_taken();
        assert_eq!(input.take(), vec![], "no keyboard, nothing held");
    }

    /// Closing lifts every key and button
    #[test]
    fn closing_leaves_nothing_stuck() {
        let mut input = focused();
        input.button_down(BUTTON_LEFT, &at((10.0, 10.0)));
        input.key(0x04, true, false);
        input.take();
        input.closing();
        assert_eq!(
            input.take(),
            vec![ToHost::Key(KeyEvent::up(0x04)), pointer(20, 20, 0)]
        );
    }

    /// A close the person cancels at the question leaves nothing held, and the input goes on: a
    /// key reaches the guest, and a click in the image is sent
    #[test]
    fn a_cancelled_close_leaves_nothing_held_and_the_input_goes_on() {
        let mut input = focused();
        input.button_down(BUTTON_LEFT, &at((10.0, 10.0)));
        input.key(0x04, true, false);
        input.take();
        input.closing();
        assert_eq!(
            input.take(),
            vec![ToHost::Key(KeyEvent::up(0x04)), pointer(20, 20, 0)]
        );
        input.key(0x05, true, false);
        input.key(0x05, false, false);
        assert_eq!(
            input.take(),
            vec![
                ToHost::Key(KeyEvent::down(0x05)),
                ToHost::Key(KeyEvent::up(0x05))
            ]
        );
        input.button_down(BUTTON_LEFT, &at((50.0, 25.0)));
        assert_eq!(input.take(), vec![pointer(100, 50, BUTTON_LEFT)]);
    }

    /// While the host drags files out of the guest nothing the person does reaches it: the pointer
    /// stays where the drag left it, and the button goes up once, as the host's drag ended. The next
    /// press reaches it
    #[test]
    fn a_drag_out_has_the_input_until_it_ended() {
        let mut input = focused();
        input.button_down(BUTTON_LEFT, &at((10.0, 10.0)));
        input.take();
        input.drag_out_starts();
        let escape = [KeyEvent::down(0x29), KeyEvent::up(0x29)];
        assert_eq!(input.take(), escape.map(ToHost::Key));
        input.moved(&at((-30.0, 30.0)));
        input.button_up(BUTTON_LEFT, &at((-30.0, 30.0)));
        input.key(0x29, true, false);
        input.key(0x29, false, false);
        assert_eq!(input.take(), vec![]);
        input.drag_out_ended();
        assert_eq!(input.take(), vec![pointer(20, 20, 0)]);
        input.button_down(BUTTON_LEFT, &at((30.0, 30.0)));
        assert_eq!(input.take(), vec![pointer(60, 60, BUTTON_LEFT)]);
    }

    /// While a close's question is open nothing reaches the guest, and no key is held there during
    /// it or after: Alt+F4 as SDL hands it over on Windows (Alt's down, the close, then F4's
    /// down), the clicks, moves and wheel the question gets, and the ups of Alt and F4 coming
    /// while it is up or once it is answered (SDL lifts the keys it holds as a dialog takes the
    /// keyboard); after the answer the input goes on
    #[test]
    fn a_key_down_after_the_close_s_lift_never_reaches_the_guest() {
        const ALT: u16 = 0xE2;
        const F4: u16 = 0x3D;
        let mut input = focused();
        input.button_down(BUTTON_LEFT, &at((10.0, 10.0)));
        input.key(ALT, true, false);
        assert_eq!(
            input.take(),
            vec![
                pointer(20, 20, BUTTON_LEFT),
                ToHost::Key(KeyEvent::down(ALT))
            ]
        );
        input.question_opened();
        assert_eq!(
            input.take(),
            vec![ToHost::Key(KeyEvent::up(ALT)), pointer(20, 20, 0)]
        );
        input.key(F4, true, false);
        input.key(F4, true, true);
        input.key(0x28, true, false);
        input.key(0x28, false, false);
        input.moved(&at((30.0, 30.0)));
        input.button_down(BUTTON_LEFT, &at((30.0, 30.0)));
        input.button_up(BUTTON_LEFT, &at((30.0, 30.0)));
        input.wheel(
            Wheel {
                notches: (0, 1),
                lines: (0.0, 1.0),
                flipped: false,
                at: 0,
                fingers: false,
            },
            &at((30.0, 30.0)),
        );
        assert_eq!(input.take(), vec![], "nothing while the question is open");
        input.question_answered();
        input.key(ALT, false, false);
        input.key(F4, false, false);
        assert_eq!(input.take(), vec![], "no up for a key the guest never had");
        input.key(0x05, true, false);
        input.moved(&at((40.0, 20.0)));
        assert_eq!(
            input.take(),
            vec![ToHost::Key(KeyEvent::down(0x05)), pointer(80, 40, 0)]
        );
    }

    /// The wheel over the image sends notches up and left in the device's own direction, and
    /// lines as smooth scrolling at 10 points each
    #[test]
    fn the_wheel_sends_the_devices_own_direction() {
        let mut input = focused();
        let up = Wheel {
            notches: (0, 1),
            lines: (0.0, 1.0),
            flipped: false,
            at: 0,
            fingers: false,
        };
        input.wheel(up, &at((10.0, 10.0)));
        let flipped_right = Wheel {
            notches: (-2, 0),
            lines: (-2.0, 0.0),
            flipped: true,
            at: 0,
            fingers: false,
        };
        input.wheel(flipped_right, &at((10.0, 10.0)));
        input.wheel(up, &at((150.0, 10.0)));
        assert_eq!(
            input.take(),
            vec![
                pointer(20, 20, 0),
                turned((1, 0), (2560, 0)),
                turned((0, -2), (0, -5120)),
            ]
        );
    }

    /// A wheel's notches, as the guest's own devices get them.
    fn notches(delta: (i32, i32), glide: bool) -> GuestScroll {
        GuestScroll {
            delta,
            glide,
            ..GuestScroll::default()
        }
    }

    /// A touchpad's distance, as the guest's own devices get it.
    fn fine(delta: (i32, i32)) -> GuestScroll {
        GuestScroll {
            delta,
            precise: true,
            ..GuestScroll::default()
        }
    }

    /// A wheel's notch turned with a modifier key held stays whole, as apps count it (a zoom),
    /// and glides again once the key is up; each key and button that goes down ends what glides,
    /// a key's repeat and a key or a button that comes up do not
    #[test]
    fn a_modifier_keeps_a_notch_whole_and_a_press_ends_a_glide() {
        let up = Wheel {
            notches: (0, 1),
            lines: (0.0, 1.0),
            flipped: false,
            at: 0,
            fingers: false,
        };
        let over = at((10.0, 10.0));
        let mouse = Arc::new(Mouse::scrolling());
        let ended = || mouse.ended.load(std::sync::atomic::Ordering::Relaxed);
        let mut input = Input::with_links(None, Some(Arc::clone(&mouse) as Arc<dyn PointerMotion>));
        input.focus_gained();
        // Left Control, Shift, Option and Command.
        for (n, modifier) in (0xe0..=0xe3).enumerate() {
            input.key(modifier, true, false);
            assert_eq!(ended() as usize, n + 1, "a key down ends the glide");
            input.key(modifier, true, true);
            input.wheel(up, &over);
            input.key(modifier, false, false);
            input.wheel(up, &over);
            assert_eq!(ended() as usize, n + 1, "a repeat, a turn and an up do not");
        }
        assert_eq!(
            mouse.take_scrolled(),
            [notches((1, 0), false), notches((1, 0), true)].repeat(4)
        );
        input.button_down(BUTTON_LEFT, &over);
        assert_eq!(ended(), 5);
        input.button_up(BUTTON_LEFT, &over);
        assert_eq!(ended(), 5);
    }

    /// An input whose guest's own devices take scrolling, and those devices.
    fn scrolling() -> (Arc<Mouse>, Input) {
        let mouse = Arc::new(Mouse::scrolling());
        let motion = Arc::clone(&mouse) as Arc<dyn PointerMotion>;
        (mouse, Input::with_links(None, Some(motion)))
    }

    /// [`scrolling`], the guest with a trackpad too.
    fn with_a_trackpad() -> (Arc<Mouse>, Input) {
        let mouse = Arc::new(Mouse::with_a_trackpad());
        let motion = Arc::clone(&mouse) as Arc<dyn PointerMotion>;
        (mouse, Input::with_links(None, Some(motion)))
    }

    /// [`with_a_trackpad`], on a host whose touchpad the guest has heard of.
    fn with_a_touchpad() -> (Arc<Mouse>, Input) {
        let (mouse, mut input) = with_a_trackpad();
        input.touchpad = Touchpad::Told;
        (mouse, input)
    }

    /// A touchpad's fingers' scroll of `lines` up at `at_ms`.
    fn fingers(lines: f32, at_ms: u64) -> Wheel {
        Wheel {
            notches: (0, lines as i32),
            lines: (0.0, lines),
            flipped: false,
            at: at_ms * 1_000_000,
            fingers: true,
        }
    }

    /// A whole line among a touchpad's parts is its distance too; once the parts are over, a
    /// wheel's notch.
    #[test]
    fn whole_lines_among_a_touchpad_s_parts_are_its_distance() {
        let up = |lines: f32, at_ms: u64| Wheel {
            notches: (0, lines as i32),
            lines: (0.0, lines),
            flipped: false,
            at: at_ms * 1_000_000,
            fingers: false,
        };
        let mouse = Arc::new(Mouse::scrolling());
        let mut input = Input::with_links(None, Some(Arc::clone(&mouse) as Arc<dyn PointerMotion>));
        for wheel in [
            up(1.0, 0),
            up(0.5, 5000),
            up(2.0, 5010),
            up(1.0, 5105),
            up(1.0, 5205),
        ] {
            input.wheel(wheel, &at((10.0, 10.0)));
        }
        assert_eq!(
            mouse.take_scrolled(),
            vec![
                notches((1, 0), true),
                fine((1280, 0)),
                fine((5120, 0)),
                fine((2560, 0)),
                notches((1, 0), true),
            ]
        );
    }

    /// A touchpad's fingers scroll the guest as one gesture: its beginning, its middle, whole lines
    /// among it too, and its end as they lift, from whose speed the guest coasts on
    #[test]
    fn a_touchpad_s_gesture_begins_goes_on_and_ends_with_its_speed() {
        let (mouse, mut input) = scrolling();
        let over = at((10.0, 10.0));
        for n in 0..10 {
            input.wheel(fingers(1.0, n * 10), &over);
        }
        assert_eq!(input.swipe_wait(95_000_000), Some(10));
        input.fingers_lifted(95_000_000);
        assert_eq!(input.swipe_wait(95_000_000), None);
        let sent = mouse.take_scrolled();
        let step = |phase| GuestScroll {
            phase,
            ..fine((2560, 0))
        };
        assert_eq!(sent[0], step(ScrollPhase::Began));
        assert_eq!(sent[1..10], [step(ScrollPhase::Changed); 9]);
        // 10 points every 10 ms.
        let end = GuestScroll {
            phase: ScrollPhase::Ended,
            coast: true,
            ..fine((256_000, 0))
        };
        assert_eq!(sent[10..], [end]);
        // Nothing is under way: a second lift says nothing, and the next scroll begins another.
        input.fingers_lifted(100_000_000);
        input.wheel(fingers(1.0, 200), &over);
        assert_eq!(mouse.take_scrolled(), [step(ScrollPhase::Began)]);
    }

    /// The pointer leaving the window mid-gesture ends the guest's, with no coast: the lift is not
    /// this window's to see. The next scroll begins another
    #[test]
    fn a_pointer_that_leaves_ends_the_gesture() {
        let (mouse, mut input) = scrolling();
        let over = at((10.0, 10.0));
        input.wheel(fingers(1.0, 0), &over);
        input.wheel(fingers(1.0, 10), &over);
        mouse.take_scrolled();
        input.pointer_left();
        let still = GuestScroll {
            phase: ScrollPhase::Ended,
            ..fine((0, 0))
        };
        assert_eq!(mouse.take_scrolled(), [still]);
        assert_eq!(input.swipe_wait(20_000_000), None);
        input.pointer_left();
        input.wheel(fingers(1.0, 500), &over);
        let phases: Vec<_> = mouse.take_scrolled().iter().map(|s| s.phase).collect();
        assert_eq!(phases, [ScrollPhase::Began]);
    }

    /// Fingers that stopped before they lifted, or that crept, end the gesture where it is; so do a
    /// wheel's notch, before it scrolls, and the window's closing
    #[test]
    fn a_gesture_that_stopped_does_not_coast() {
        let still = GuestScroll {
            phase: ScrollPhase::Ended,
            ..fine((0, 0))
        };
        let over = at((10.0, 10.0));
        let swiped = |lines: f32, every_ms: u64| {
            let (mouse, mut input) = scrolling();
            for n in 0..10 {
                input.wheel(fingers(lines, n * every_ms), &over);
            }
            mouse.take_scrolled();
            (mouse, input)
        };
        let (mouse, mut input) = swiped(1.0, 10);
        assert_eq!(input.swipe_wait(300_000_000), Some(50));
        input.fingers_lifted(300_000_000);
        assert_eq!(mouse.take_scrolled(), [still]);
        let (mouse, mut input) = swiped(0.03, 10);
        input.fingers_lifted(95_000_000);
        assert_eq!(mouse.take_scrolled(), [still]);
        let (mouse, mut input) = swiped(1.0, 10);
        let notch = Wheel {
            fingers: false,
            ..fingers(1.0, 1000)
        };
        input.wheel(notch, &over);
        assert_eq!(mouse.take_scrolled(), [still, notches((1, 0), true)]);
        let (mouse, mut input) = swiped(1.0, 10);
        input.closing();
        assert_eq!(mouse.take_scrolled(), [still]);
        input.fingers_lifted(95_000_000);
        assert_eq!(mouse.take_scrolled(), []);
    }

    /// A gesture on the host's touchpad over the image goes to the guest's trackpad, finger for
    /// finger, once the guest has the pointer there, and to nothing else: a gesture elsewhere, one
    /// while a game or a question has the input, and one for a guest with no trackpad stay with the
    /// host's wheel
    #[test]
    fn a_gesture_over_the_image_is_the_guest_s_trackpad_s() {
        let pad = (10_000, 6_000);
        let two = |y| {
            [1, 2].map(|id| touch::Finger {
                id,
                at: (3000 * id as i32, y),
            })
        };
        let (mouse, mut input) = with_a_touchpad();
        let over = at((10.0, 10.0));
        assert!(!input.gesture_begins(&at((120.0, 10.0))), "off the image");
        input.fingers(&two(3000), pad, 1);
        assert_eq!((mouse.take_touched(), input.take()), (vec![], vec![]));
        assert!(input.gesture_begins(&over));
        assert_eq!(input.take(), vec![pointer(20, 20, 0)]);
        input.fingers(&two(3000), pad, 8_000);
        input.fingers(&two(2500), pad, 16_000);
        input.fingers(&two(2500)[..1], pad, 24_000);
        input.fingers(&[], pad, 32_000);
        let told = mouse.take_touched();
        let on: Vec<_> = told.iter().map(Vec::len).collect();
        assert_eq!(on, [2, 2, 0]);
        assert_eq!(told[1][0].y - told[0][0].y, 500, "up, as far");
        assert_eq!(mouse.take_scrolled(), [], "and no scroll beside it");
        input.question_opened();
        assert!(!input.gesture_begins(&over));
        input.question_answered();
        assert!(input.gesture_begins(&over));
        let (_, mut older) = scrolling();
        older.touchpad = Touchpad::Told;
        assert!(!older.gesture_begins(&over), "no trackpad");
        let (plugged_in, mut later) = with_a_trackpad();
        assert!(!later.gesture_begins(&over), "a touchpad plugged in late");
        for _ in 0..2 {
            later.moved(&over);
        }
        assert!(later.gesture_begins(&over), "once the guest heard of it");
        assert!(plugged_in.take_touched().is_empty());
        let mut none = Input::new();
        assert!(!none.gesture_begins(&over));
    }

    /// A pinch over the image is two fingers on the guest's trackpad, as far apart as the host's have
    /// come, and lifts as it ends or the window lets go; elsewhere, and for a guest with no trackpad,
    /// it is nothing. The first scroll of a touchpad's fingers has the guest hear of the touchpad
    #[test]
    fn a_pinch_over_the_image_is_two_fingers_on_the_guest_s_trackpad() {
        let told = |mouse: &Mouse| {
            mouse
                .told_touchpad
                .load(std::sync::atomic::Ordering::Relaxed)
        };
        let (mouse, mut input) = with_a_trackpad();
        let over = at((10.0, 10.0));
        input.moved(&over);
        assert_eq!(told(&mouse), 0, "no touchpad known");
        input.wheel(fingers(1.0, 0), &over);
        input.moved(&over);
        assert_eq!(told(&mouse), 2, "asked until the device is there");
        input.pinch_begins(&at((120.0, 10.0)), 1);
        input.pinched(2.0, 0.0, 2);
        input.lift_fingers();
        assert!(mouse.take_touched().is_empty(), "off the image");
        input.pinch_begins(&over, 1);
        input.pinched(2.0, 0.0, 2);
        input.lift_fingers();
        input.lift_fingers();
        let apart: Vec<_> = mouse
            .take_touched()
            .iter()
            .map(|on| on.last().map_or(0, |f| f.x - on[0].x))
            .collect();
        assert_eq!(apart, [4000, 8000, 0]);
        input.pinch_begins(&over, 1);
        input.closing();
        assert_eq!(mouse.take_touched().last(), Some(&vec![]));
        let (older_s, mut older) = scrolling();
        older.pinch_begins(&over, 1);
        older.pinched(2.0, 0.0, 2);
        assert!(older_s.take_touched().is_empty(), "no trackpad");
    }

    /// Over a guest with a trackpad whose scrolling is the host's tablet's (an arm64 one), each of
    /// the touchpad's movements goes one way alone: a scroll to the tablet before the guest has
    /// heard of the touchpad, and to the trackpad from then on, as a pinch does
    #[test]
    fn no_movement_reaches_both_the_tablet_and_the_trackpad() {
        let (mouse, mut input) = with_a_trackpad();
        *mouse.scrolled.lock() = None;
        let over = at((10.0, 10.0));
        let scrolls = |input: &mut Input| {
            let sent = input.take();
            sent.iter()
                .filter(|s| matches!(s, ToHost::Scroll(_)))
                .count()
        };
        input.wheel(fingers(1.0, 0), &over);
        input.wheel(fingers(1.0, 10), &over);
        assert_eq!(scrolls(&mut input), 2);
        input.fingers_lifted(20_000_000);
        assert!(mouse.take_touched().is_empty(), "a scroll");
        input.moved(&over);
        input.wheel(fingers(1.0, 100), &over);
        input.wheel(fingers(1.0, 110), &over);
        input.fingers_lifted(120_000_000);
        assert_eq!(scrolls(&mut input), 0, "fingers");
        let on: Vec<_> = mouse.take_touched().iter().map(Vec::len).collect();
        assert_eq!(on, [2, 2, 2, 0]);
        input.pinch_begins(&over, 1);
        input.pinched(1.5, 0.0, 2);
        input.lift_fingers();
        assert_eq!(scrolls(&mut input), 0, "a pinch");
        assert_eq!(mouse.take_touched().last(), Some(&vec![]));
    }

    /// A touchpad's fingers' scroll of `lines` right at `at_ms`.
    fn sideways(lines: f32, at_ms: u64) -> Wheel {
        Wheel {
            notches: (lines as i32, 0),
            lines: (lines, 0.0),
            ..fingers(0.0, at_ms)
        }
    }

    /// A gesture that begins sideways over the image is two fingers on the guest's trackpad that go
    /// as far as the hand, wherever they turn, until they lift, and no scroll; the guest coasts by
    /// itself. One that begins up or down stays the scroller's, wherever it turns
    #[test]
    fn a_sideways_swipe_is_two_fingers_on_the_guest_s_trackpad_and_no_scroll() {
        let (mouse, mut input) = with_a_touchpad();
        let over = at((10.0, 10.0));
        for n in 0..10 {
            input.wheel(sideways(3.15, n * 10), &over);
        }
        input.wheel(fingers(3.15, 100), &over);
        assert_eq!(input.scrolled_at(), Some(100_000_000));
        assert_eq!(input.swipe_wait(105_000_000), Some(10));
        input.fingers_lifted(108_000_000);
        assert_eq!(input.swipe_wait(108_000_000), None);
        let told = mouse.take_touched();
        assert_eq!(told.len(), 13, "the touch, 11 distances and the lift");
        let went = |from: usize, to: usize| {
            [0, 1].map(|f| {
                (
                    told[to][f].x - told[from][f].x,
                    told[to][f].y - told[from][f].y,
                )
            })
        };
        for (right, up) in went(0, 10) {
            assert!((right - 3000).abs() < 10 && up == 0, "30 mm right: {right}");
        }
        for (right, up) in went(10, 11) {
            assert!(right == 0 && (up - 300).abs() < 5, "3 mm up: {up}");
        }
        assert!(told[12].is_empty());
        assert_eq!(mouse.take_scrolled(), [], "no scroll beside them");
        input.wheel(fingers(1.0, 200), &over);
        input.wheel(sideways(9.0, 210), &over);
        input.fingers_lifted(220_000_000);
        assert!(mouse.take_touched().is_empty());
        assert_eq!(mouse.take_scrolled().len(), 3);
    }

    /// With natural scrolling on the host the fingers go the hand's way all the same
    #[test]
    fn a_swipe_s_fingers_go_the_hand_s_way() {
        for (flipped, sign) in [(false, 1), (true, -1)] {
            let (mouse, mut input) = with_a_touchpad();
            let swipe = Wheel {
                flipped,
                ..sideways(1.0, 0)
            };
            input.wheel(swipe, &at((10.0, 10.0)));
            let told = mouse.take_touched();
            assert_eq!((told[1][0].x - told[0][0].x).signum(), sign);
        }
    }

    /// A sideways swipe scrolls as before where the guest can't have its fingers: with no trackpad,
    /// before it has heard of the touchpad, off the image, and while a game has the pointer
    #[test]
    fn a_sideways_swipe_scrolls_where_the_guest_can_t_have_its_fingers() {
        let over = at((10.0, 10.0));
        let (mouse, mut input) = scrolling();
        input.touchpad = Touchpad::Told;
        input.wheel(sideways(1.0, 0), &over);
        assert_eq!(mouse.take_scrolled().len(), 1, "no trackpad");
        let (mouse, mut input) = with_a_trackpad();
        input.wheel(sideways(1.0, 0), &over);
        input.moved(&over);
        input.wheel(sideways(1.0, 10), &over);
        assert_eq!(mouse.take_scrolled().len(), 2, "decided as it began");
        assert!(mouse.take_touched().is_empty());
        input.fingers_lifted(20_000_000);
        input.wheel(sideways(1.0, 100), &over);
        assert_eq!(mouse.take_touched().len(), 2, "the next one");
        let (mouse, mut input) = with_a_touchpad();
        input.wheel(sideways(1.0, 0), &at((120.0, 10.0)));
        assert!(mouse.take_touched().is_empty() && mouse.take_scrolled().is_empty());
    }

    /// Fingers the window lifted from the guest's trackpad before they lifted from the touchpad
    /// neither come back nor scroll: the next gesture is the guest's again. The pointer leaving the
    /// window ends the gesture, whose lift is not this window's to see
    #[test]
    fn a_swipe_the_window_ended_stays_ended_until_the_fingers_lift() {
        let over = at((10.0, 10.0));
        let ends: [fn(&mut Input); 3] = [
            |input| {
                input.question_opened();
                input.question_answered();
            },
            |input| {
                input.focus_lost();
            },
            |input| {
                input.drag_out_starts();
                input.drag_out_ended();
            },
        ];
        for end in ends {
            let (mouse, mut input) = with_a_touchpad();
            input.wheel(sideways(1.0, 0), &over);
            end(&mut input);
            assert_eq!(mouse.take_touched().last(), Some(&vec![]));
            input.wheel(sideways(1.0, 10), &over);
            input.wheel(fingers(1.0, 20), &over);
            assert_eq!(
                input.swipe_wait(20_000_000),
                Some(10),
                "the lift is to be seen"
            );
            input.fingers_lifted(30_000_000);
            assert!(mouse.take_touched().is_empty() && mouse.take_scrolled().is_empty());
            input.wheel(sideways(1.0, 500), &over);
            assert_eq!(mouse.take_touched().len(), 2, "the next gesture");
            input.pointer_left();
            assert_eq!(mouse.take_touched(), [vec![]]);
            assert_eq!(input.swipe_wait(500_000_000), None);
            input.wheel(sideways(1.0, 510), &over);
            assert_eq!(mouse.take_touched().len(), 2, "back over the window");
        }
    }

    /// Fingers that come to rest on the touchpad stop what the guest coasts from the last gesture,
    /// once: its scroller's coast ends, and on its trackpad a finger rests, until it has rested long
    /// enough or a gesture begins. Where nothing coasts they do nothing
    #[test]
    fn fingers_that_rest_stop_what_the_guest_coasts() {
        const MS: u64 = 1_000_000;
        let over = at((10.0, 10.0));
        let (mouse, mut input) = with_a_touchpad();
        let ended = |mouse: &Mouse| mouse.ended.load(std::sync::atomic::Ordering::Relaxed);
        input.fingers_rest(0);
        for n in 0..10 {
            input.wheel(fingers(1.0, n * 10), &over);
        }
        input.fingers_lifted(95 * MS);
        input.fingers_rest(200 * MS);
        input.fingers_rest(210 * MS);
        assert_eq!(ended(&mouse), 1);
        assert!(mouse.take_touched().is_empty());
        let swipe = |input: &mut Input, from: u64| {
            for n in 0..10 {
                input.wheel(sideways(3.15, from + n * 10), &over);
            }
            input.fingers_lifted((from + 98) * MS);
        };
        swipe(&mut input, 1000);
        mouse.take_touched();
        input.fingers_rest(1300 * MS);
        input.fingers_rest(1310 * MS);
        assert_eq!(input.swipe_wait(1300 * MS), Some(501));
        input.rested(1700 * MS);
        input.rested(1800 * MS);
        input.rested(1900 * MS);
        let rest = vec![touch::REST];
        assert_eq!(mouse.take_touched(), [rest.clone(), vec![]]);
        assert_eq!((input.swipe_wait(1900 * MS), ended(&mouse)), (None, 1));
        swipe(&mut input, 3000);
        mouse.take_touched();
        input.fingers_rest(3300 * MS);
        swipe(&mut input, 3400);
        let told = mouse.take_touched();
        assert_eq!(told[..2], [rest, vec![]], "it lifts as a gesture begins");
        assert_eq!(told[2].len(), 2);
        input.fingers_rest(9000 * MS);
        assert!(mouse.take_touched().is_empty(), "the coast is over");
    }

    /// A pinch that turns has the fingers on the guest's trackpad turn as far, against the clock
    #[test]
    fn a_pinch_that_turns_turns_the_guest_s_fingers() {
        let (mouse, mut input) = with_a_touchpad();
        input.pinch_begins(&at((10.0, 10.0)), 1);
        input.pinched(1.0, 90.0, 2);
        let told = mouse.take_touched();
        let places: Vec<_> = told[1].iter().map(|f| (f.x, f.y)).collect();
        assert_eq!(places, [(0, -2000), (0, 2000)]);
    }

    /// A gesture of the shell's goes to the guest's trackpad as the shell's keys go to the guest: while
    /// the window has the keyboard, until the release chord, wherever the pointer is
    #[test]
    fn the_shell_s_gestures_follow_the_shell_s_keys() {
        let (mouse, mut input) = with_a_trackpad();
        assert!(!input.shell_gesture_begins(), "no keyboard yet");
        input.focus_gained();
        assert!(input.takes_shell_gestures() && input.shell_gesture_begins());
        let three = [1, 2, 3].map(|id| touch::Finger {
            id,
            at: (2000 * id as i32, 3000),
        });
        input.fingers(&three, (10_000, 6_000), 8_000);
        input.focus_lost();
        let told = mouse.take_touched();
        let on: Vec<_> = told.iter().map(Vec::len).collect();
        assert_eq!(on, [3, 0], "lifted as the window loses the keyboard");
        assert!(!input.takes_shell_gestures());
        input.focus_gained();
        for usage in [0xE0, 0xE2, 0xE3] {
            input.key(usage, true, false);
        }
        assert!(!input.holds_keyboard() && !input.takes_shell_gestures());
        let (_, mut older) = scrolling();
        older.focus_gained();
        assert!(!older.takes_shell_gestures(), "no trackpad");
    }

    /// How many fingers each word of the guest's trackpad has.
    fn counts(told: &[Vec<crate::config::GuestTouch>]) -> Vec<usize> {
        told.iter().map(Vec::len).collect()
    }

    /// An input whose window has the keyboard, its guest a trackpad and heard of the touchpad.
    fn swipes() -> (Arc<Mouse>, Input) {
        let (mouse, mut input) = with_a_touchpad();
        input.focus_gained();
        (mouse, input)
    }

    /// A swipe of three fingers or four over the image is as many on the guest's trackpad, which go
    /// as far and lift with them; before they move there is none
    #[test]
    fn a_swipe_is_as_many_fingers_on_the_guest_s_trackpad() {
        const MS: u64 = 1_000_000;
        for count in [3, 4] {
            let (mouse, mut input) = swipes();
            input.swipe_begins(count, 100 * MS, &at((10.0, 10.0)));
            input.swiped((0.0, 0.0), 100 * MS);
            assert!(mouse.take_touched().is_empty());
            for n in 1..=10 {
                input.swiped((0.0, -21.0), (100 + n * 10) * MS);
            }
            input.swipe_ends(208 * MS);
            input.swiped((0.0, -21.0), 210 * MS);
            input.swipe_ends(212 * MS);
            let told = mouse.take_touched();
            let mut on = vec![count as usize; 11];
            on.push(0);
            assert_eq!(counts(&told), on);
            for (first, last) in told[0].iter().zip(&told[10]) {
                assert_eq!((first.finger, first.x), (last.finger, last.x));
                assert!((last.y - first.y - 2000).abs() < 5, "20 mm up");
            }
            assert!(mouse.take_scrolled().is_empty());
            assert_eq!(input.swipe_wait(212 * MS), None, "nothing coasts");
        }
    }

    /// Swipes the guest gets nothing of: of two fingers or five, off the image, without the keyboard,
    /// after the release chord, and in a guest with no trackpad
    #[test]
    fn a_swipe_that_is_not_the_guest_s_leaves_its_trackpad_alone() {
        let over = at((10.0, 10.0));
        let swipe = |mouse: &Mouse, input: &mut Input, count, at: &At| {
            input.swipe_begins(count, 1_000_000, at);
            input.swiped((10.0, 0.0), 2_000_000);
            input.swipe_ends(3_000_000);
            mouse.take_touched().len()
        };
        for (count, point, told) in [
            (3, (10.0, 10.0), 3),
            (2, (10.0, 10.0), 0),
            (5, (10.0, 10.0), 0),
            (3, (120.0, 10.0), 0),
        ] {
            let (mouse, mut input) = swipes();
            assert_eq!(swipe(&mouse, &mut input, count, &at(point)), told);
        }
        let (mouse, mut input) = with_a_touchpad();
        assert_eq!(swipe(&mouse, &mut input, 3, &over), 0, "no keyboard");
        let (mouse, mut input) = swipes();
        for usage in [0xE0, 0xE2, 0xE3] {
            input.key(usage, true, false);
        }
        assert_eq!(swipe(&mouse, &mut input, 3, &over), 0, "released");
        let (mouse, mut input) = scrolling();
        input.focus_gained();
        input.swipe_begins(3, 1_000_000, &over);
        input.swiped((10.0, 0.0), 2_000_000);
        assert!(mouse.take_scrolled().is_empty(), "no trackpad");
    }

    /// A swipe that the window ends, or whose window gives the shell's keys back, lifts from the
    /// guest's trackpad and stays off it until another begins
    #[test]
    fn a_swipe_ends_with_the_shell_s_keys() {
        let over = at((10.0, 10.0));
        let ends: [fn(&mut Input); 4] = [
            |input| {
                input.focus_lost();
                input.focus_gained();
            },
            |input| {
                for usage in [0xE0, 0xE2, 0xE3] {
                    input.key(usage, true, false);
                }
            },
            |input| {
                input.question_opened();
                input.question_answered();
            },
            Input::pointer_left,
        ];
        for end in ends {
            let (mouse, mut input) = swipes();
            input.swipe_begins(3, 1_000_000, &over);
            input.swiped((10.0, 0.0), 2_000_000);
            end(&mut input);
            input.swiped((10.0, 0.0), 3_000_000);
            input.swiped((10.0, 0.0), 4_000_000);
            input.swipe_ends(5_000_000);
            assert_eq!(counts(&mouse.take_touched()), [3, 3, 0]);
        }
    }

    /// A third finger ends what two of them did, whichever way it went in the guest, with nothing
    /// that coasts: two lift from its trackpad before three touch it, and its scroller's gesture ends.
    /// It is so where the window hears the two's lift first, and where it never does
    #[test]
    fn a_third_finger_ends_the_gesture_of_two() {
        const MS: u64 = 1_000_000;
        let over = at((10.0, 10.0));
        for lift_heard in [true, false] {
            let (mouse, mut input) = swipes();
            for n in 0..5 {
                input.wheel(sideways(3.15, n * 10), &over);
            }
            if lift_heard {
                input.fingers_lifted(45 * MS);
            }
            input.swipe_begins(3, 60 * MS, &over);
            input.swiped((0.0, -10.0), 70 * MS);
            if !lift_heard {
                input.fingers_lifted(75 * MS);
            }
            input.swiped((0.0, -10.0), 80 * MS);
            input.swipe_ends(90 * MS);
            let on = [2, 2, 2, 2, 2, 2, 0, 3, 3, 3, 0];
            assert_eq!(counts(&mouse.take_touched()), on);
            assert!(mouse.take_scrolled().is_empty());

            for n in 100..105 {
                input.wheel(fingers(3.15, n * 10), &over);
            }
            if lift_heard {
                input.fingers_lifted(1045 * MS);
            }
            input.swipe_begins(3, 1060 * MS, &over);
            input.swiped((0.0, -10.0), 1070 * MS);
            input.swipe_ends(1080 * MS);
            assert_eq!(counts(&mouse.take_touched()), [3, 3, 0]);
            let scrolled = mouse.take_scrolled();
            let last = scrolled.last().expect("the scroll");
            assert_eq!((last.phase, last.coast), (ScrollPhase::Ended, lift_heard));
            let ended = mouse.ended.load(std::sync::atomic::Ordering::Relaxed);
            assert_eq!(ended, u32::from(lift_heard), "its coast is stopped");
        }
    }

    /// A swipe whose finger lifts goes on as two that scroll: three lift from the guest's trackpad
    /// before two touch it or its scroller moves, whether the window hears the swipe's end first or
    /// the scroll, and what is still told of the swipe then does nothing
    #[test]
    fn a_finger_less_ends_the_swipe() {
        const MS: u64 = 1_000_000;
        let over = at((10.0, 10.0));
        for end_heard in [true, false] {
            for (first, on, scrolled) in [
                (
                    sideways as fn(f32, u64) -> Wheel,
                    vec![3, 3, 0, 2, 2, 2, 0],
                    0,
                ),
                (fingers, vec![3, 3, 0], 3),
            ] {
                let (mouse, mut input) = swipes();
                input.swipe_begins(3, 10 * MS, &over);
                input.swiped((-10.0, 0.0), 20 * MS);
                if end_heard {
                    input.swipe_ends(30 * MS);
                }
                input.wheel(first(1.0, 40), &over);
                if !end_heard {
                    input.swiped((-10.0, 0.0), 25 * MS);
                    input.swipe_ends(30 * MS);
                }
                input.wheel(first(1.0, 50), &over);
                input.fingers_lifted(200 * MS);
                assert_eq!(counts(&mouse.take_touched()), on);
                assert_eq!(mouse.take_scrolled().len(), scrolled);
            }
        }
        // The whole swipe told after the scroll that followed it.
        let (mouse, mut input) = swipes();
        input.wheel(sideways(1.0, 40), &over);
        input.swipe_begins(3, 10 * MS, &over);
        input.swiped((-10.0, 0.0), 20 * MS);
        input.swipe_ends(30 * MS);
        input.wheel(sideways(1.0, 50), &over);
        assert_eq!(counts(&mouse.take_touched()), [2, 2, 2]);
    }

    /// A host's touchpad is told to the guest's device as the pointer moves, until the device is there
    /// to hear it, and no more; a host with none says nothing
    #[test]
    fn the_guest_hears_once_of_the_host_s_touchpad() {
        for (on, told) in [(true, 2), (false, 0)] {
            let (mouse, input) = with_a_trackpad();
            let mut input = input.with_touchpad(on);
            for x in 0..5 {
                input.moved(&at((f64::from(x), 10.0)));
            }
            let calls = mouse
                .told_touchpad
                .load(std::sync::atomic::Ordering::Relaxed);
            assert_eq!(calls, told);
        }
    }

    /// A finger that touches the host's touchpad while the guest coasts rests on the guest's
    /// trackpad, once, until its time is up or a gesture begins, which lifts it first; nothing rests
    /// there beside a gesture's fingers, nor while a question has the input
    #[test]
    fn a_finger_stops_what_the_guest_coasts() {
        let pad = (10_000, 6_000);
        let two = |y| [1, 2].map(|id| touch::Finger { id, at: (3000, y) });
        let over = at((10.0, 10.0));
        let (mouse, mut input) = with_a_touchpad();
        assert!(input.gesture_begins(&over));
        for t in 0..20 {
            let at = 8000 * t as u32;
            assert_eq!(input.fingers(&two(100 * t), pad, at), None);
        }
        input.rests(true);
        assert!(input.fingers(&[], pad, 160_000).is_some_and(|ms| ms > 500));
        assert_eq!(input.fingers(&[], pad, 168_000), None, "once");
        mouse.take_touched();
        input.rests(true);
        input.rests(true);
        input.rests(false);
        input.rests(false);
        let rest = vec![touch::REST];
        assert_eq!(mouse.take_touched(), [rest.clone(), vec![]]);
        input.rests(true);
        assert!(input.gesture_begins(&over));
        assert_eq!(mouse.take_touched(), [rest, vec![]]);
        input.question_opened();
        input.rests(true);
        assert!(mouse.take_touched().is_empty());
    }

    /// The window ends a gesture it took as a close's question opens, as the window closes and as a
    /// modal loop starts: the fingers lift from the guest's trackpad at once, and what they do on the
    /// host's touchpad until they lift there reaches it no more
    #[test]
    fn no_finger_stays_on_the_guest_s_trackpad() {
        let pad = (10_000, 6_000);
        let two = [1, 2].map(|id| touch::Finger {
            id,
            at: (3000, 3000),
        });
        let ends: [fn(&mut Input); 4] = [
            Input::question_opened,
            Input::closing,
            Input::modal_loop_started,
            Input::drag_out_starts,
        ];
        for end in ends {
            let (mouse, mut input) = with_a_touchpad();
            assert!(input.gesture_begins(&at((10.0, 10.0))));
            input.fingers(&two, pad, 8_000);
            mouse.take_touched();
            end(&mut input);
            assert_eq!(mouse.take_touched(), [vec![]]);
            input.fingers(&two, pad, 16_000);
            input.fingers(&[], pad, 24_000);
            assert!(mouse.take_touched().is_empty());
        }
    }

    /// A key or a button that goes down as the fingers lift at speed leaves nothing to coast,
    /// whichever the window sees first: the press first cancels the gesture, and the lift says
    /// nothing more; the lift first, the press ends the coast it began. Fingers that scroll on after
    /// a press begin another gesture.
    #[test]
    fn a_press_as_the_fingers_lift_leaves_nothing_to_coast() {
        let over = at((10.0, 10.0));
        let step = |phase, delta| GuestScroll {
            phase,
            ..fine(delta)
        };
        let presses: [fn(&mut Input, &At); 2] = [
            |input, _| {
                input.key(0x04, true, false);
            },
            |input, over| input.button_down(BUTTON_LEFT, over),
        ];
        let swiped = || {
            let (mouse, mut input) = scrolling();
            input.focus_gained();
            for n in 0..10 {
                input.wheel(fingers(1.0, n * 10), &over);
            }
            mouse.take_scrolled();
            (mouse, input)
        };
        for press in presses {
            let (mouse, mut input) = swiped();
            input.fingers_lifted(95_000_000);
            let ended = || mouse.ended.load(std::sync::atomic::Ordering::Relaxed);
            assert!(mouse.take_scrolled()[0].coast && ended() == 0);
            press(&mut input, &over);
            assert_eq!((mouse.take_scrolled(), ended()), (vec![], 1));
            let (mouse, mut input) = swiped();
            press(&mut input, &over);
            assert_eq!(
                mouse.take_scrolled(),
                [step(ScrollPhase::Cancelled, (0, 0))]
            );
            input.fingers_lifted(95_000_000);
            assert_eq!(mouse.take_scrolled(), []);
            input.wheel(fingers(1.0, 100), &over);
            assert_eq!(mouse.take_scrolled(), [step(ScrollPhase::Began, (2560, 0))]);
        }
    }

    /// Where the guest's own devices take scrolling, the wheel goes to them and the host hears
    /// none of it, after the pointer's position: whole lines as their notches, which glide, lines
    /// in parts (a touchpad's) as their distance, at 10 points a line, up and left in the device's
    /// own direction; a guest whose devices do not take it leaves it to the host
    #[test]
    fn the_guest_s_own_devices_take_the_wheel_where_they_scroll() {
        let wheel = |notches, lines, flipped| Wheel {
            notches,
            lines,
            flipped,
            at: 0,
            fingers: false,
        };
        let mouse = Arc::new(Mouse::scrolling());
        let mut input = Input::with_links(None, Some(Arc::clone(&mouse) as Arc<dyn PointerMotion>));
        input.focus_gained();
        input.wheel(wheel((0, 1), (0.0, 1.0), false), &at((10.0, 10.0)));
        input.wheel(wheel((-2, 0), (-2.0, 0.0), true), &at((10.0, 10.0)));
        input.wheel(wheel((0, 0), (0.25, -0.5), false), &at((10.0, 10.0)));
        input.wheel(wheel((0, 1), (0.0, 1.375), true), &at((10.0, 10.0)));
        assert_eq!(input.take(), vec![pointer(20, 20, 0)]);
        assert_eq!(
            mouse.take_scrolled(),
            vec![
                notches((1, 0), true),
                notches((0, -2), true),
                fine((-1280, -640)),
                fine((-3520, 0)),
            ]
        );
        let mouse = Arc::new(Mouse::default());
        let mut input = Input::with_links(None, Some(Arc::clone(&mouse) as Arc<dyn PointerMotion>));
        input.focus_gained();
        input.wheel(wheel((0, 0), (0.25, 0.0), false), &at((10.0, 10.0)));
        assert_eq!(
            input.take(),
            vec![pointer(20, 20, 0), turned((0, 0), (0, -640)),]
        );
    }

    /// An input whose window has the keyboard, with `desktop` beyond its image's edges.
    fn focused_beside(desktop: &Arc<RightOfIt>) -> Input {
        let beyond: Arc<dyn PointerBeyond> = desktop.clone();
        let mut input = Input::with_links(Some(beyond), None);
        input.focus_gained();
        input
    }

    /// Where no warp moves the host's pointer (Wayland), a drag's end over another display keeps
    /// the pointer there: its moves and clicks go on to the guest's desktop, the window sending
    /// no pointer of its own, not even for a place SDL reports over it, and it comes back only
    /// over the window's own display, out of reach of the edge, let go over the guest's cursor
    /// there.
    #[test]
    fn a_drop_over_another_display_stays_there_where_no_warp_moves_the_pointer() {
        let desktop = Arc::new(RightOfIt::default());
        let beyond: Arc<dyn PointerBeyond> = desktop.clone();
        let mut input = Input::with_links(Some(beyond), None).staying_away_after_drops(true);
        input.focus_gained();
        input.moved(&at((90.0, 25.0)));
        input.button_down(BUTTON_LEFT, &at((90.0, 25.0)));
        input.moved(&at((99.9, 25.0)));
        assert_eq!(input.take_hold(), Some(Hold::Lock));
        assert_eq!(
            input.take(),
            vec![pointer(180, 50, 0), pointer(180, 50, BUTTON_LEFT)]
        );
        input.moved_by((10.0, 0.0), &at((99.9, 25.0)));
        input.button_up(BUTTON_LEFT, &at((99.9, 25.0)));
        assert_eq!(input.take_hold(), None, "not let go");
        assert!(input.is_away(), "still on the guest's desktop");
        // A place SDL reports over the window while the pointer is away is the lock's own.
        input.moved(&at((60.0, 25.0)));
        input.button_down(BUTTON_LEFT, &at((99.9, 25.0)));
        input.button_up(BUTTON_LEFT, &at((99.9, 25.0)));
        input.moved_by((5.0, 0.0), &at((99.9, 25.0)));
        assert_eq!(
            desktop.told(),
            [
                "0 199,50 1",
                "1 19,50 1",
                "1 19,50 0",
                "1 19,50 1",
                "1 19,50 0",
                "1 29,50 0"
            ]
        );
        assert!(
            input.take().is_empty(),
            "the window sends no pointer of its own after the drop"
        );
        // Back over the window's own display, out of reach of the edge: let go there.
        input.moved_by((-60.0, 0.0), &at((99.9, 25.0)));
        assert_eq!(input.take_hold(), Some(Hold::Unlock((54.75, 25.25))));
        assert!(!input.is_away());
        assert_eq!(desktop.told(), ["0 109,50 0", "back"]);
        assert!(input.take().is_empty());
    }

    /// An input whose window has the keyboard, with `desktop` beyond its image's edges, where no
    /// warp moves the host's pointer, after a drag went past the edge onto display 1 and ended
    /// there, kept away ([`Guest::staying_away_after_drops`]); what it sent and the desktop was
    /// told, taken.
    fn dropped_and_kept_away(desktop: &Arc<RightOfIt>) -> Input {
        let beyond: Arc<dyn PointerBeyond> = desktop.clone();
        let mut input = Input::with_links(Some(beyond), None).staying_away_after_drops(true);
        input.focus_gained();
        input.moved(&at((90.0, 25.0)));
        input.button_down(BUTTON_LEFT, &at((90.0, 25.0)));
        input.moved(&at((99.9, 25.0)));
        assert_eq!(input.take_hold(), Some(Hold::Lock));
        input.moved_by((10.0, 0.0), &at((99.9, 25.0)));
        input.button_up(BUTTON_LEFT, &at((99.9, 25.0)));
        assert_eq!(input.take_hold(), None, "not let go");
        assert!(input.is_away());
        input.take();
        desktop.told();
        input
    }

    /// Kept away after a drop (Wayland), a second drag over the other display ends there kept
    /// away too, with no drop; a drag from there back over the window's own display, out of reach
    /// of the edge, is the window's again with its button still held, the host's pointer let go
    /// over the guest's cursor, and the window sends the rest of it, its button's up too.
    #[test]
    fn a_second_drop_stays_away_and_a_drag_back_over_the_window_s_display_is_the_window_s() {
        let desktop = Arc::new(RightOfIt::default());
        let mut input = dropped_and_kept_away(&desktop);
        input.button_down(BUTTON_LEFT, &at((99.9, 25.0)));
        input.moved_by((20.0, 0.0), &at((99.9, 25.0)));
        input.button_up(BUTTON_LEFT, &at((99.9, 25.0)));
        assert_eq!(input.take_hold(), None, "not let go");
        assert!(input.is_away());
        assert_eq!(desktop.told(), ["1 19,50 1", "1 59,50 1", "1 59,50 0"]);
        input.button_down(BUTTON_LEFT, &at((99.9, 25.0)));
        input.moved_by((-60.0, 0.0), &at((99.9, 25.0)));
        assert_eq!(input.take_hold(), None, "within reach of the edge");
        input.moved_by((-20.0, 0.0), &at((99.9, 25.0)));
        assert_eq!(input.take_hold(), Some(Hold::Unlock((49.75, 25.25))));
        assert!(!input.is_away());
        assert_eq!(
            desktop.told(),
            ["1 59,50 1", "0 139,50 1", "0 99,50 1", "back"]
        );
        assert!(input.take().is_empty());
        input.moved(&at((40.0, 25.0)));
        input.button_up(BUTTON_LEFT, &at((40.0, 25.0)));
        assert_eq!(
            input.take(),
            vec![pointer(80, 50, BUTTON_LEFT), pointer(80, 50, 0)]
        );
        assert!(desktop.told().is_empty(), "no drop");
    }

    /// Kept away after a drop (Wayland), the release chord, losing the keyboard (a click on
    /// another of the host's windows takes it) or closing gives the window the host's pointer
    /// where it was held, the desktop told it is back: nothing keeps it away for good.
    #[test]
    fn letting_go_after_a_drop_kept_away_gives_the_pointer_back_where_it_was_held() {
        let desktop = Arc::new(RightOfIt::default());
        let mut input = dropped_and_kept_away(&desktop);
        input.key(0xE0, true, false);
        input.key(0xE2, true, false);
        input.key(0xE3, true, false);
        assert!(!input.holds_keyboard() && !input.is_away());
        assert_eq!(input.take_hold(), Some(Hold::Unlock((99.9, 25.0))));
        assert_eq!(desktop.told(), ["back"]);

        let mut input = dropped_and_kept_away(&desktop);
        input.focus_lost();
        assert!(!input.is_away());
        assert_eq!(input.take_hold(), Some(Hold::Unlock((99.9, 25.0))));
        assert_eq!(desktop.told(), ["back"]);

        let mut input = dropped_and_kept_away(&desktop);
        input.closing();
        assert!(!input.is_away());
        assert_eq!(input.take_hold(), Some(Hold::Unlock((99.9, 25.0))));
        assert_eq!(desktop.told(), ["back"]);
    }

    /// While a drag is past the image's edge, keys and the wheel go on to the host, the pointer
    /// not
    #[test]
    fn keys_and_the_wheel_go_on_while_a_drag_is_past_the_edge() {
        let desktop = Arc::new(RightOfIt::default());
        let mut input = focused_beside(&desktop);
        input.button_down(BUTTON_LEFT, &at((90.0, 25.0)));
        input.moved(&at((99.9, 25.0)));
        assert!(input.is_away());
        input.take();
        input.key(0x04, true, false);
        let up = Wheel {
            notches: (0, 1),
            lines: (0.0, 1.0),
            ..Wheel::default()
        };
        input.wheel(up, &at((99.9, 25.0)));
        assert_eq!(
            input.take(),
            vec![ToHost::Key(KeyEvent::down(0x04)), turned((1, 0), (2560, 0))]
        );
    }

    /// In a game the wheel's whole notches drive the guest's mouse, the device's own direction, and
    /// the tablet hears nothing
    #[test]
    fn the_wheel_s_notches_go_to_the_guest_s_mouse_in_a_game() {
        let mouse = Arc::new(Mouse::default());
        let mut input = focused_by(Some(Arc::clone(&mouse)));
        mouse.hide_for(0);
        input.moved(&at((25.0, 10.0)));
        mouse.hide_for(SETTLE_NS);
        input.moved(&at((30.0, 10.0)));
        assert!(input.drives_the_guest_s_mouse());
        input.take();
        let down = Wheel {
            notches: (0, 2),
            lines: (0.0, 2.0),
            flipped: true,
            ..Wheel::default()
        };
        input.wheel(down, &at((30.0, 10.0)));
        assert_eq!(mouse.take(), vec![((0, 0), -2, 0)]);
        assert_eq!(input.take(), vec![]);
    }

    /// The release chord, losing the keyboard or closing while away gives the window the host's
    /// pointer where it was held, a button held lifted where the pointer is; without a desktop,
    /// a drag holds at the image's edge as ever
    #[test]
    fn letting_go_while_away_gives_the_pointer_back_where_it_was_held() {
        let desktop = Arc::new(RightOfIt::default());
        let mut input = focused_beside(&desktop);
        input.button_down(BUTTON_LEFT, &at((90.0, 10.0)));
        input.moved(&at((99.9, 10.0)));
        assert_eq!(input.take_hold(), Some(Hold::Lock));
        input.moved_by((10.0, 0.0), &at((99.9, 10.0)));
        input.key(0xE0, true, false);
        input.key(0xE2, true, false);
        input.key(0xE3, true, false);
        assert!(!input.holds_keyboard() && !input.is_away());
        assert_eq!(input.take_hold(), Some(Hold::Unlock((99.9, 10.0))));
        desktop.told();

        let mut input = focused_beside(&desktop);
        input.button_down(BUTTON_LEFT, &at((90.0, 10.0)));
        input.moved(&at((99.9, 10.0)));
        assert_eq!(input.take_hold(), Some(Hold::Lock));
        input.moved_by((10.0, 0.0), &at((99.9, 10.0)));
        desktop.told();
        input.focus_lost();
        assert_eq!(desktop.told(), ["1 19,20 0", "back"]);
        assert_eq!(input.take_hold(), Some(Hold::Unlock((99.9, 10.0))));

        let mut input = focused_beside(&desktop);
        input.button_down(BUTTON_LEFT, &at((90.0, 10.0)));
        input.moved(&at((99.9, 10.0)));
        input.closing();
        assert_eq!(input.take_hold(), Some(Hold::Unlock((99.9, 10.0))));

        let mut alone = focused();
        alone.button_down(BUTTON_LEFT, &at((10.0, 10.0)));
        alone.moved(&at((99.9, 10.0)));
        assert_eq!(alone.take_hold(), None);
        assert_eq!(
            alone.take(),
            vec![pointer(20, 20, BUTTON_LEFT), pointer(199, 20, BUTTON_LEFT)]
        );
    }

    /// An input whose window has the keyboard, driving the guest's mouse `motion` where it is
    /// given.
    fn focused_by(motion: Option<Arc<Mouse>>) -> Input {
        let mut input = Input::with_links(None, motion.map(|m| m as Arc<dyn PointerMotion>));
        input.focus_gained();
        input
    }

    /// In a game, a notch a high-resolution wheel reports in parts is one notch of the guest's mouse,
    /// and a touchpad's lines, whole ones among them, are all distance for the guest's scroller
    #[test]
    fn a_notch_in_parts_is_one_notch_in_a_game() {
        let mouse = Arc::new(Mouse::scrolling());
        let mut input = focused_by(Some(Arc::clone(&mouse)));
        let over = at((50.0, 10.0));
        mouse.hide_for(0);
        input.moved(&over);
        mouse.hide_for(SETTLE_NS);
        input.moved(&at((51.0, 10.0)));
        assert!(input.drives_the_guest_s_mouse());
        input.take();
        mouse.take();
        let part = |notch: i32, sideways: f32| Wheel {
            notches: (0, notch),
            lines: (sideways, 0.125),
            flipped: false,
            at: 0,
            fingers: false,
        };
        for n in 0..8 {
            input.wheel(part(i32::from(n == 7), 0.0), &over);
        }
        assert_eq!(mouse.take(), vec![((0, 0), 1, 0)]);
        assert_eq!(mouse.take_scrolled(), vec![]);
        // Sideways, which the guest's mouse has no wheel for, goes to the scroller alone.
        input.wheel(part(0, 0.5), &over);
        let deltas = |mouse: &Mouse| -> Vec<(i32, i32)> {
            (mouse.take_scrolled().iter()).map(|s| s.delta).collect()
        };
        assert_eq!(deltas(&mouse), [(0, -1280)]);
        for (lines, at_ms) in [(0.5, 0), (1.0, 8)] {
            input.wheel(fingers(lines, at_ms), &over);
        }
        assert_eq!(deltas(&mouse), [(1280, 0), (2560, 0)]);
        assert_eq!(mouse.take(), vec![]);
        assert_eq!(input.take(), vec![]);
    }

    /// The release chord, losing the keyboard and closing give the window back the pointer driving
    /// the guest's mouse where it was held, a button held through the mouse lifted on the
    /// keyboard's loss and the close; a lock the OS refuses gives it back too, and is not tried
    /// again until the window next gains the keyboard
    #[test]
    fn letting_go_of_a_game_gives_the_pointer_back_where_it_was_held() {
        let mouse = Arc::new(Mouse::default());
        let in_game = || {
            let mut input = focused_by(Some(Arc::clone(&mouse)));
            mouse.hide_for(0);
            input.moved(&at((25.0, 10.0)));
            mouse.hide_for(SETTLE_NS);
            input.moved(&at((30.0, 10.0)));
            assert_eq!(input.take_hold(), Some(Hold::Raw));
            assert_eq!(
                input.take(),
                vec![pointer(50, 20, 0)],
                "the hide's first move"
            );
            input
        };
        let mut input = in_game();
        for usage in [0xE0, 0xE2, 0xE3] {
            input.key(usage, true, false);
        }
        assert!(!input.holds_keyboard() && !input.is_locked());
        assert_eq!(input.take_hold(), Some(Hold::Unlock((30.0, 10.0))));

        let mut input = in_game();
        input.button_down(BUTTON_LEFT, &at((30.0, 10.0)));
        mouse.take();
        input.focus_lost();
        assert_eq!(mouse.take(), vec![((0, 0), 0, 0)]);
        assert!(!input.is_locked());
        assert_eq!(input.take_hold(), Some(Hold::Unlock((30.0, 10.0))));

        let mut input = in_game();
        input.button_down(BUTTON_MIDDLE, &at((30.0, 10.0)));
        mouse.take();
        input.closing();
        assert_eq!(mouse.take(), vec![((0, 0), 0, 0)]);
        assert_eq!(input.take_hold(), Some(Hold::Unlock((30.0, 10.0))));

        let mut input = in_game();
        input.lock_refused();
        assert_eq!(input.take_hold(), Some(Hold::Unlock((30.0, 10.0))));
        assert!(!input.is_locked());
        input.moved(&at((31.0, 10.0)));
        assert_eq!(input.take_hold(), None, "not tried again with the keyboard");
        assert_eq!(input.take(), vec![pointer(62, 20, 0)]);
        input.focus_lost();
        input.focus_gained();
        input.moved(&at((32.0, 10.0)));
        assert_eq!(
            input.take_hold(),
            None,
            "the first move with the keyboard again"
        );
        mouse.hide_for(2 * SETTLE_NS);
        input.moved(&at((33.0, 10.0)));
        assert_eq!(
            input.take_hold(),
            Some(Hold::Raw),
            "tried again with the keyboard again"
        );
        assert_eq!(mouse.take(), vec![]);
    }

    /// The release chord while the pointer drives the guest's mouse leaves the rest of that hide
    /// to the tablet, as a recorded or shared screen keeps the cursor hidden: with the keyboard
    /// grabbed again, every move is the tablet's however long the hide, until the guest shows its
    /// cursor, and the next hide is a game's again. Losing the keyboard instead leaves the hide a
    /// game's: with the keyboard again, it switches as before
    #[test]
    fn the_release_chord_leaves_the_rest_of_that_hide_to_the_tablet() {
        let mouse = Arc::new(Mouse::default());
        let in_game = || {
            let mut input = focused_by(Some(Arc::clone(&mouse)));
            mouse.hide_for(0);
            input.moved(&at((25.0, 10.0)));
            mouse.hide_for(SETTLE_NS);
            input.moved(&at((30.0, 10.0)));
            assert_eq!(input.take_hold(), Some(Hold::Raw));
            input.take();
            input
        };
        let mut input = in_game();
        for usage in [0xE0, 0xE2, 0xE3] {
            input.key(usage, true, false);
        }
        assert!(!input.holds_keyboard());
        assert_eq!(input.take_hold(), Some(Hold::Unlock((30.0, 10.0))));
        input.focus_lost();
        input.focus_gained();
        assert!(input.holds_keyboard());
        input.take();
        for (n, x) in [(3, 37.5), (20, 50.0), (200, 62.5)] {
            mouse.hide_for(n * SETTLE_NS);
            input.moved(&at((x, 10.0)));
        }
        assert_eq!(input.take_hold(), None, "the same hide, grabbed again");
        assert!(!input.drives_the_guest_s_mouse());
        assert_eq!(
            input.take(),
            vec![pointer(75, 20, 0), pointer(100, 20, 0), pointer(125, 20, 0)],
            "every move the tablet's"
        );
        mouse.show();
        input.cursor_changed(&at((62.5, 10.0)));
        mouse.hide_for(0);
        input.moved(&at((75.0, 10.0)));
        mouse.hide_for(SETTLE_NS);
        input.moved(&at((80.0, 10.0)));
        assert_eq!(input.take_hold(), Some(Hold::Raw), "the next hide");

        let mut input = in_game();
        input.focus_lost();
        assert_eq!(input.take_hold(), Some(Hold::Unlock((30.0, 10.0))));
        input.focus_gained();
        mouse.hide_for(3 * SETTLE_NS);
        input.moved(&at((37.5, 10.0)));
        assert_eq!(
            input.take_hold(),
            None,
            "the first move with the keyboard again"
        );
        mouse.hide_for(4 * SETTLE_NS);
        input.moved(&at((50.0, 10.0)));
        assert_eq!(
            input.take_hold(),
            Some(Hold::Raw),
            "the keyboard lost leaves the hide a game's"
        );
        assert_eq!(mouse.take(), vec![]);
    }

    /// SDL's buttons to the host's bits
    #[test]
    fn sdl_buttons_are_the_hosts_bits() {
        assert_eq!(button_bit(1), BUTTON_LEFT);
        assert_eq!(button_bit(2), BUTTON_MIDDLE);
        assert_eq!(button_bit(3), BUTTON_RIGHT);
        assert_eq!(button_bit(4), BUTTON_SIDE);
        assert_eq!(button_bit(5), BUTTON_EXTRA);
        assert_eq!(button_bit(6), 0);
    }
}
