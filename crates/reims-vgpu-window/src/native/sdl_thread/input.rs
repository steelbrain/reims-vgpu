//! A window's input through SDL: its pointer, wheel and key events to the host's callbacks
//! ([`crate::config::WindowCallbacks`]), on the UI thread.
//!
//! [`Input`] belongs to one window. The UI thread reads each SDL event's values and hands them
//! to it with what the window knows ([`At`]: the event's point in the window, the image's
//! rectangle, the guest's mode). It decides with the crate's pure logic ([`crate::keys`],
//! [`crate::grab`], [`crate::geometry`], [`crate::scroll`]) and queues what to send, which
//! [`send`] then hands the host's callbacks, taken from the [`crate::handle::Window`] at each
//! event: after the window's end there are none, and nothing is sent.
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
//! - **The wheel** over the image, once the guest has a mode: SDL's whole notches as wheel
//!   notches, or, where the host takes smooth scrolling, each event's distance at
//!   [`crate::scroll::POINTS_PER_LINE`] points a line, with its notches, in no gesture (SDL gives
//!   no phases). The guest gets the device's own direction: SDL's "flipped" (natural scrolling)
//!   deltas are flipped back, so the guest's own setting applies; left is above 0, as the host's
//!   callbacks take it. Where the guest's own devices take scrolling
//!   ([`crate::PointerMotion::scrolled`]), it goes to them instead: an event in whole lines as
//!   its notches, one in parts of a line (a touchpad's) as its distance, at the same
//!   [`crate::scroll::POINTS_PER_LINE`], and so one in whole lines right after it
//!   ([`PRECISE_NS`]). Its notches glide there while no modifier is held; a key or a button down
//!   ends the glide. Where the host says which scrolls are a touchpad's fingers' and when they
//!   lift (a Wayland session, `super::super::fingers_scrolled`), the guest gets them as one
//!   gesture, with its beginning and its end, and coasts on from the speed they lifted at
//!   ([`Swipe`]), which the compositor leaves to its client. A key or a button down cancels a
//!   gesture under way and ends the coast; the pointer leaving the window ends it with none.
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
//!   a modal loop of Windows' over the window ([`Input::modal_loop_started`]: moving or sizing
//!   it, its system menu), where SDL's own ups of the keys come only once the loop ends, and the
//!   compositor taking the keyboard for itself while the window keeps its focus
//!   ([`Input::keyboard_taken`]: another X client's keyboard grab), whose ups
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
//!   shows its cursor ([`Game::released`]).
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
//!   window's display (`Input::stays_away`); the release chord, losing the keyboard and closing
//!   unlock it where it was held.

use std::collections::VecDeque;
use std::sync::Arc;

use super::super::HOST_OS;
use crate::beyond::{Back, Beyond, Hold, point_of};
use crate::config::{
    BUTTON_EXTRA, BUTTON_LEFT, BUTTON_MIDDLE, BUTTON_RIGHT, BUTTON_SIDE, GuestScroll,
    PointerBeyond, PointerMotion, ScrollEvent, ScrollPhase, WindowCallbacks,
};
use crate::game::Game;
use crate::geometry::{self, Rect};
use crate::grab::{self, Grab};
use crate::keys::{CAPS_LOCK, KeyEvent, KeyState, Modifiers, USAGE_CAPS_LOCK};
use crate::scroll::POINTS_PER_LINE;

/// What the window knows when an event reaches it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct At {
    /// The event's point in the window, in points (y down), for a pointer or wheel event.
    pub(crate) point: Option<(f64, f64)>,
    /// The image's rectangle in the window, in points.
    pub(crate) image: Rect,
    /// The guest's mode, once it has set one.
    pub(crate) guest: Option<(u16, u16)>,
    /// The guest's cursor, in its mode's pixels, where it shows over the window's display.
    pub(crate) cursor: Option<(u16, u16)>,
}

/// What the window does after an event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Reaction {
    /// The keyboard grab or the window's focus changed: the grab and the title follow it.
    pub(crate) held_changed: bool,
    /// The full-screen chord: the window goes into full screen, or out of it.
    pub(crate) full_screen: bool,
}

/// What the input sends the host, in the order it is sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ToHost {
    /// `pointer(x, y, width, height, buttons)`.
    Pointer {
        /// The guest pixel.
        at: (u16, u16),
        /// The guest's mode.
        mode: (u16, u16),
        /// The `BUTTON_*` bits held.
        buttons: u32,
    },
    /// `wheel(dy, dx)` or, where the host takes it, `scroll(event)`.
    Wheel {
        /// Notches up, then left.
        notches: (i32, i32),
        /// The smooth distance up, then left, in 1/256 point.
        smooth: (i32, i32),
    },
    /// `key(usage, down)`.
    Key(KeyEvent),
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
    /// (`super::super::fingers_scrolled`, a Wayland session).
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

/// The guest's mode in `at`, where it has one with pixels: the pointer is sent only then.
fn guest_mode(at: &At) -> Option<(u16, u16)> {
    at.guest.filter(|&(width, height)| width > 0 && height > 0)
}

/// The window's point over the guest's cursor in `at`, where it shows over the window's display.
fn cursor_point(at: &At) -> Option<(f64, f64)> {
    let mode = guest_mode(at)?;
    let cursor = at.cursor?;
    let inside = (cursor.0.min(mode.0 - 1), cursor.1.min(mode.1 - 1));
    Some(point_of(inside, at.image, mode))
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

/// One window's input decisions (the module doc).
#[derive(Default)]
pub(crate) struct Input {
    /// The keys the guest was told are down.
    keys: KeyState,
    /// Whether the window holds the keyboard grab.
    grab: Grab,
    /// The keys held as the release chord last let the keyboard grab go, in the order they went
    /// down, until the window's line of the grab's letting go takes them ([`Self::take_chord`]).
    chord: Vec<u16>,
    /// The `BUTTON_*` bits of the buttons the guest was told are down.
    buttons: u32,
    /// The pointer event last sent.
    last: Option<ToHost>,
    /// Whether the window has the keyboard.
    focused: bool,
    /// What to send, in order, since [`send`] last took it.
    out: Vec<ToHost>,
    /// Where a drag goes past the image's edge, where the host gives it.
    beyond: Option<Arc<dyn PointerBeyond>>,
    /// Whether it has gone.
    away: Beyond,
    /// What the window does with the host's pointer next, since [`Self::take_hold`] last took it.
    hold: Option<Hold>,
    /// The guest's own mouse, where the host gives it.
    motion: Option<Arc<dyn PointerMotion>>,
    /// Whether the locked pointer drives it.
    game: Game,
    /// When the last wheel event in parts of a line came, in ns.
    precise_at: Option<u64>,
    /// The touchpad's gesture under way in the guest.
    swipe: Option<Swipe>,
    /// A close's question is open over the window: nothing reaches the guest (the module doc).
    question: bool,
    /// Whether a drag that went past the edge and ended over another display keeps the pointer
    /// gone there: where no warp can move the host's pointer onto that display's window (a
    /// Wayland session, `sdl::warp_moves_the_pointer`), the locked pointer goes on driving the
    /// guest's cursor over the guest's desktop, its buttons with it, until the cursor comes back
    /// over this window's display, where the host's pointer is let go over it.
    stays_away: bool,
}

impl std::fmt::Debug for Input {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Input")
            .field("grab", &self.grab)
            .field("buttons", &self.buttons)
            .field("away", &self.away)
            .field("game", &self.game)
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
            beyond,
            motion,
            ..Input::default()
        }
    }

    /// `self`, a drag's end over another display keeping the pointer gone there where `on`
    /// ([`Self::stays_away`]).
    pub(crate) fn staying_away_after_drops(mut self, on: bool) -> Input {
        self.stays_away = on;
        self
    }

    /// Whether a drag has gone past the image's edge.
    #[cfg(test)]
    pub(crate) fn is_away(&self) -> bool {
        self.away.is_away()
    }

    /// Whether the host's pointer is locked: gone past the image's edge, or driving the guest's
    /// mouse. SDL reports its moves as motion alone ([`Self::moved_by`]).
    pub(crate) fn is_locked(&self) -> bool {
        self.away.is_away() || self.game.is_on()
    }

    /// Whether the locked pointer drives the guest's own mouse.
    #[cfg(test)]
    pub(crate) fn drives_the_guest_s_mouse(&self) -> bool {
        self.game.is_on()
    }

    /// What the window does with the host's pointer next, taken: lock it as it goes past the
    /// edge, or let it go where it comes back.
    pub(crate) fn take_hold(&mut self) -> Option<Hold> {
        self.hold.take()
    }

    /// The window could not lock the host's pointer: the pointer is the window's again, where it
    /// was held.
    pub(crate) fn lock_refused(&mut self) {
        if let Some(hold) = self.game.refused() {
            self.hold = Some(hold);
            return;
        }
        let beyond = self.beyond.clone();
        if let Some(back) = self.away.let_go(beyond.as_deref()) {
            self.came_back(back);
        }
    }

    /// The pointer came back to the window at `back`: the host's pointer is let go there, and the
    /// guest pixel is the last sent.
    fn came_back(&mut self, back: Back) {
        self.hold = Some(Hold::Unlock(back.point));
        if let Some(ToHost::Pointer { mode, .. }) = self.last {
            self.last = Some(ToHost::Pointer {
                at: back.at,
                mode,
                buttons: self.buttons,
            });
        }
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
            self.game.is_on(),
        )
    }

    /// What to send, taken.
    pub(crate) fn take(&mut self) -> Vec<ToHost> {
        std::mem::take(&mut self.out)
    }

    /// Queues the pointer at `point` over `image` in `mode`, with the buttons held, where it
    /// differs from the one last sent (or `always`).
    fn pointer(&mut self, point: (f64, f64), image: Rect, mode: (u16, u16), always: bool) {
        let event = ToHost::Pointer {
            at: geometry::pointer_to_guest(point, image, mode),
            mode,
            buttons: self.buttons,
        };
        if always || self.last != Some(event) {
            self.last = Some(event);
            self.out.push(event);
        }
    }

    /// The pointer moved. Over the image while the window has the keyboard, with the guest's
    /// cursor hidden, it drives the guest's mouse ([`crate::game`]); in a drag moving toward an
    /// edge another display meets and within reach of it, it goes past it ([`crate::beyond`]).
    /// Outside the image it is sent only in a drag ([`grab::pointer_outside_image`]). A place SDL
    /// reports while the pointer is locked is SDL's own (the lock's warp): the pointer's moves are
    /// [`Self::moved_by`]'s.
    pub(crate) fn moved(&mut self, at: &At) {
        if self.is_locked() || self.question {
            return;
        }
        if let (Some(point), Some(mode)) = (at.point, guest_mode(at)) {
            if self.focused
                && geometry::contains(at.image, point)
                && let Some(motion) = self.motion.clone()
                && let Some(hold) = self.game.begin(motion.as_ref(), point)
            {
                self.hold = Some(hold);
                return;
            }
            let from = match self.last {
                Some(ToHost::Pointer { at, .. }) => Some(at),
                _ => None,
            };
            if self.buttons != 0
                && let Some(beyond) = self.beyond.clone()
                && let Some(hold) =
                    self.away
                        .reached(beyond.as_ref(), point, at.image, mode, self.buttons, from)
            {
                self.hold = Some(hold);
                return;
            }
            if !geometry::contains(at.image, point)
                && !grab::pointer_outside_image(self.buttons != 0)
            {
                return;
            }
            self.pointer(point, at.image, mode, false);
        }
    }

    /// The locked pointer moved by `by` (SDL's relative motion): driving the guest's mouse, by
    /// the device's counts, until the guest shows its cursor; gone past the edge, by the window's
    /// points, on, coming back where it lands on the window's display, away from the edge, or
    /// driving the guest's mouse from where it is once the guest hides its cursor.
    pub(crate) fn moved_by(&mut self, by: (f64, f64), at: &At) {
        if self.question {
            return;
        }
        if let Some(motion) = self.motion.clone() {
            if self.game.is_on() {
                let cursor = cursor_point(at);
                if let Some(hold) = self.game.moved(motion.as_ref(), by, cursor) {
                    self.hold = Some(hold);
                }
                return;
            }
            if self.away.is_away()
                && let Some(back) = self.away.held()
                && let Some(hold) = self.game.begin(motion.as_ref(), back)
            {
                // Away, the guest hid its cursor: the lock stays, its motion now raw.
                let beyond = self.beyond.clone();
                self.away.let_go(beyond.as_deref());
                self.hold = Some(hold);
                return;
            }
        }
        let Some(beyond) = self.beyond.clone() else {
            return;
        };
        if let Some(back) = self.away.moved(beyond.as_ref(), by, at.image, self.buttons) {
            self.came_back(back);
        }
    }

    /// The buttons changed while away: the guest's desktop sends them where the pointer is.
    fn away_buttons(&mut self) {
        if let Some(beyond) = self.beyond.clone() {
            self.away.buttons(beyond.as_ref(), self.buttons);
        }
    }

    /// The drag that took the pointer past the edge ended, its last button up there: the host's
    /// pointer is let go where it is, moved nowhere ([`Hold::Free`]), and the guest's cursor stays
    /// where the drag left it, so the window's next move over the image is sent wherever it is.
    fn drag_ended_away(&mut self) {
        let beyond = self.beyond.clone();
        if self.away.dropped(beyond.as_deref()) {
            self.hold = Some(Hold::Free);
            self.last = None;
        }
    }

    /// Lets go of the pointer gone past the edge, where it is: it is the window's again, where it
    /// was held.
    fn let_go_away(&mut self) {
        let beyond = self.beyond.clone();
        if let Some(back) = self.away.let_go(beyond.as_deref()) {
            self.came_back(back);
        }
    }

    /// Button `bit` went down: sent over the image, the click that focuses the window too; one
    /// outside the image starts nothing.
    pub(crate) fn button_down(&mut self, bit: u32, at: &At) {
        if self.question {
            return;
        }
        self.end_glide();
        if self.game.press(self.motion.as_deref(), bit) {
            return;
        }
        if self.away.is_away() {
            // A drag gone past the edge: the button goes where the pointer is.
            if bit != 0 {
                self.buttons |= bit;
                self.away_buttons();
            }
            return;
        }
        let (Some(point), Some(mode)) = (at.point, guest_mode(at)) else {
            return;
        };
        if bit == 0 || !geometry::contains(at.image, point) {
            return;
        }
        self.buttons |= bit;
        self.pointer(point, at.image, mode, true);
    }

    /// Button `bit` went up: sent where the guest was told it is down, wherever the pointer is,
    /// by the route it went down by (the guest's mouse, or the tablet).
    pub(crate) fn button_up(&mut self, bit: u32, at: &At) {
        if self.question {
            return;
        }
        if self.game.release(self.motion.as_deref(), bit) {
            return;
        }
        if self.buttons & bit == 0 {
            return;
        }
        self.buttons &= !bit;
        if self.away.is_away() {
            self.away_buttons();
            if self.buttons == 0 {
                if self.stays_away {
                    log::debug!(
                        target: "reims_vgpu_window",
                        "the drag ended past the image's edge: the pointer stays on the guest's desktop until it comes back over this display"
                    );
                } else {
                    self.drag_ended_away();
                }
            }
            return;
        }
        if self.game.is_on() {
            // The tablet's button, pressed before the guest's mouse was driven: up where the
            // tablet is.
            self.resend_buttons();
            return;
        }
        if let (Some(point), Some(mode)) = (at.point, guest_mode(at)) {
            self.pointer(point, at.image, mode, true);
        }
    }

    /// A key or a button went down: what the guest glides of the wheel's notches ends, and so does
    /// a gesture under way, cancelled, as its fingers may have lifted already, unseen: it would
    /// coast on past the press. Fingers that scroll on begin another.
    fn end_glide(&mut self) {
        let swiped = self.swipe.take().is_some();
        if let Some(motion) = &self.motion {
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
        if self.question {
            return;
        }
        let (Some(point), Some(_)) = (at.point, guest_mode(at)) else {
            return;
        };
        if self.game.is_on() {
            // The guest's mouse has the wheel's notches, whole. SDL adds up the parts of one that a
            // high-resolution wheel reports, so they go nowhere themselves.
            if !wheel.fingers {
                let sign = if wheel.flipped { -1 } else { 1 };
                let up = wheel.notches.1.saturating_mul(sign);
                if up != 0 {
                    self.game.wheel(self.motion.as_deref(), up);
                    return;
                }
                wheel.lines.1 = 0.0;
            }
        } else if !self.away.is_away() {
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
        let sign = f64::from(sign);
        let smooth = (
            fixed(sign * POINTS_PER_LINE * lines.0),
            fixed(-sign * POINTS_PER_LINE * lines.1),
        );
        if notches == (0, 0) && smooth == (0, 0) {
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
            glide: !precise && self.keys.held_modifiers() == Modifiers::default(),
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
        if !self
            .motion
            .as_ref()
            .is_some_and(|motion| motion.scrolled(scroll))
        {
            self.out.push(ToHost::Wheel { notches, smooth });
        } else if wheel.fingers {
            let by = (f64::from(smooth.0) / 256.0, f64::from(smooth.1) / 256.0);
            self.swipe.get_or_insert_default().moved(wheel.at, by);
        }
    }

    /// The touchpad's fingers lifted at `at`, in ns: the guest's gesture ends, and coasts on at the
    /// speed they had, which a Wayland compositor leaves to its client.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn fingers_lifted(&mut self, at: u64) {
        self.end_swipe(Some(at));
    }

    /// The pointer left the window (another window opened under it, or a shortcut switched the
    /// workspace): the fingers' lift goes to no one here, so the guest's gesture ends where it is.
    pub(crate) fn pointer_left(&mut self) {
        self.end_swipe(None);
    }

    /// Whether a touchpad's gesture is under way in the guest, whose end is still to be seen: how
    /// long the window may wait at `now` before it looks again, in ms, short while the guest would
    /// coast on from it.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn swipe_wait(&self, now: u64) -> Option<i32> {
        let &(last, _) = self.swipe.as_ref()?.scrolls.back()?;
        Some(if now.saturating_sub(last) > STILL_NS {
            50
        } else {
            10
        })
    }

    /// Ends the guest's gesture where one is under way: coasting on where the fingers lifted at a
    /// time, `lifted`, and were moving.
    fn end_swipe(&mut self, lifted: Option<u64>) {
        let Some(swipe) = self.swipe.take() else {
            return;
        };
        let speed = lifted.and_then(|at| swipe.speed(at));
        if let Some(motion) = &self.motion {
            motion.scrolled(GuestScroll {
                delta: speed.map_or((0, 0), |(up, left)| (fixed(up), fixed(left))),
                precise: true,
                phase: ScrollPhase::Ended,
                coast: speed.is_some(),
                ..GuestScroll::default()
            });
        }
    }

    /// A key, `usage`, went down (`down`) or up; `repeat` for the host's repeat of a held key.
    pub(crate) fn key(&mut self, usage: u16, down: bool, repeat: bool) -> Reaction {
        if !self.focused || self.question {
            return Reaction::default();
        }
        if !down {
            if let Some(event) = self.keys.key_up(usage) {
                self.out.push(ToHost::Key(event));
            }
            return Reaction::default();
        }
        // The guest is not told this Enter is down, so its repeats and its up send nothing.
        if !repeat && grab::full_screen_chord(usage, self.keys.held_modifiers()) {
            return Reaction {
                full_screen: true,
                ..Reaction::default()
            };
        }
        if let Some(event) = self.keys.key_down(usage, repeat) {
            if usage == USAGE_CAPS_LOCK {
                CAPS_LOCK.pressed();
            }
            self.end_glide();
            self.out.push(ToHost::Key(event));
        }
        if self
            .grab
            .release_chord(self.keys.held_modifiers(), HOST_OS, self.game.is_on())
        {
            let held = self.keys.held().to_vec();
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
        if !self.focused || self.question || self.keys.is_held(USAGE_CAPS_LOCK) {
            return;
        }
        if CAPS_LOCK.follows(on) {
            let pressed = KeyEvent::caps_lock_pressed();
            self.out.extend(pressed.map(ToHost::Key));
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
        self.lift_keys();
        self.lift_buttons();
        self.let_go_game();
        self.let_go_away();
        Reaction {
            held_changed: self.holds_keyboard(),
            ..Reaction::default()
        }
    }

    /// The compositor took the keyboard for itself while the window keeps its focus (on X11 a
    /// grab of another client's, `FocusOut` in `NotifyGrab` mode, which SDL passes over): every
    /// key and button held is lifted at once, as their ups never reach the window. The keys
    /// pressed after it come as ever, once the window has the keyboard back.
    #[cfg_attr(
        not(any(target_os = "linux", test)),
        expect(
            dead_code,
            reason = "only X11 grabs the keyboard past a focused window"
        )
    )]
    pub(crate) fn keyboard_taken(&mut self) {
        if !self.focused {
            return;
        }
        self.lift_keys();
        self.lift_buttons();
        self.game.lift(self.motion.as_deref());
    }

    /// A modal loop of the host's started over the window (on Windows: moving or sizing it, its
    /// system menu, `super::super::windows`): every key and button held is lifted at once, the
    /// keyboard and its grab kept. SDL lifts the keys it holds there too, but their ups reach the
    /// window only once the loop ends, and then send nothing, as the keys are no longer held.
    #[cfg_attr(
        not(any(target_os = "windows", test)),
        expect(
            dead_code,
            reason = "only Windows runs a modal loop inside a window's message"
        )
    )]
    pub(crate) fn modal_loop_started(&mut self) {
        self.lift_keys();
        self.lift_buttons();
        self.game.lift(self.motion.as_deref());
    }

    /// The release chord: every key held is lifted, the compositor has its shortcuts until the
    /// window next gains the keyboard ([`Grab::release`]), and a game's lock and a drag gone past
    /// the edge let the pointer go where it was held; the rest of a hide the pointer drove the
    /// guest's mouse in is the tablet's ([`Game::released`]).
    pub(crate) fn release(&mut self) -> Reaction {
        self.lift_keys();
        if let Some(hold) = self.game.released(self.motion.as_deref()) {
            self.hold = Some(hold);
        }
        self.let_go_away();
        Reaction {
            held_changed: self.grab.release(),
            ..Reaction::default()
        }
    }

    /// The window is closing: every key and button held is lifted.
    pub(crate) fn closing(&mut self) {
        self.end_swipe(None);
        self.lift_keys();
        self.lift_buttons();
        self.let_go_game();
        self.let_go_away();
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

    /// Ups for every key held.
    fn lift_keys(&mut self) {
        let ups = self.keys.release_all();
        self.out.extend(ups.into_iter().map(ToHost::Key));
    }

    /// The guest showed or hid its cursor: driving the guest's mouse, the pointer is the
    /// window's again once the guest shows it, the host's pointer let go over it.
    pub(crate) fn cursor_changed(&mut self, at: &At) {
        if let Some(motion) = self.motion.clone()
            && let Some(hold) = self.game.shown(motion.as_ref(), cursor_point(at))
        {
            self.hold = Some(hold);
        }
    }

    /// Lifts the buttons held through the guest's mouse, and lets go of the pointer driving it
    /// where it was held.
    fn let_go_game(&mut self) {
        self.game.lift(self.motion.as_deref());
        self.end_game();
    }

    /// The pointer driving the guest's mouse is the window's again, where it was held; a refused
    /// lock may be tried again.
    fn end_game(&mut self) {
        if let Some(hold) = self.game.end() {
            self.hold = Some(hold);
        }
    }

    /// The tablet's buttons changed while the pointer drives the guest's mouse: the last
    /// pointer's pixel with them.
    fn resend_buttons(&mut self) {
        if let Some(ToHost::Pointer { at, mode, .. }) = self.last {
            let event = ToHost::Pointer {
                at,
                mode,
                buttons: self.buttons,
            };
            self.last = Some(event);
            self.out.push(event);
        }
    }

    /// A pointer event with no button, where one is held, at the last pointer's pixel.
    fn lift_buttons(&mut self) {
        if self.buttons == 0 {
            return;
        }
        self.buttons = 0;
        if self.away.is_away() {
            self.away_buttons();
            return;
        }
        if let Some(ToHost::Pointer { at, mode, .. }) = self.last {
            let event = ToHost::Pointer {
                at,
                mode,
                buttons: 0,
            };
            self.last = Some(event);
            self.out.push(event);
        }
    }
}

/// Hands `event` to the host's `callbacks`. Smooth scrolling goes to `scroll` where the host
/// gives it, else notches to `wheel`.
pub(crate) fn send(callbacks: &WindowCallbacks, event: ToHost) {
    match event {
        ToHost::Pointer { at, mode, buttons } => {
            if let Some(f) = &callbacks.pointer {
                f(at.0, at.1, mode.0, mode.1, buttons);
            }
        }
        ToHost::Wheel { notches, smooth } => {
            if let Some(f) = &callbacks.scroll {
                f(ScrollEvent {
                    dy: smooth.0,
                    dx: smooth.1,
                    notches,
                    ..ScrollEvent::default()
                });
            } else if let Some(f) = &callbacks.wheel
                && notches != (0, 0)
            {
                f(notches.0, notches.1);
            }
        }
        ToHost::Key(KeyEvent { usage, down }) => {
            if let Some(f) = &callbacks.key {
                f(usage, down);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use reims_vgpu_vulkan::core::sync::Mutex;

    use super::*;
    use crate::game::SETTLE_NS;
    use crate::game::tests::Mouse;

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
        ToHost::Pointer {
            at: (x, y),
            mode: (200, 100),
            buttons,
        }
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

    /// Before the guest has a mode, the pointer sends nothing
    #[test]
    fn before_the_guest_has_a_mode_the_pointer_sends_nothing() {
        let mut input = focused();
        let no_mode = At {
            guest: None,
            ..at((10.0, 10.0))
        };
        input.moved(&no_mode);
        input.button_down(BUTTON_LEFT, &no_mode);
        assert_eq!(input.take(), vec![]);
    }

    /// Moves are sent where the guest pixel changes
    #[test]
    fn moves_are_sent_where_the_guest_pixel_changes() {
        let mut input = focused();
        input.moved(&at((10.0, 10.0)));
        input.moved(&at((10.2, 10.2)));
        input.moved(&at((11.0, 10.0)));
        assert_eq!(input.take(), vec![pointer(20, 20, 0), pointer(22, 20, 0)]);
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
                ToHost::Wheel {
                    notches: (1, 0),
                    smooth: (2560, 0)
                },
                ToHost::Wheel {
                    notches: (0, -2),
                    smooth: (0, -5120)
                },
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
            vec![
                pointer(20, 20, 0),
                ToHost::Wheel {
                    notches: (0, 0),
                    smooth: (0, -640)
                },
            ]
        );
    }

    /// A guest desktop of display 0 (the window's, 200 x 100) and display 1 right of it, in the
    /// same mode, recording what it is told.
    #[derive(Default)]
    struct RightOfIt {
        /// The pointer's column across both, and its row, while away.
        at: Mutex<Option<(f64, f64)>>,
        /// What it was told.
        told: Mutex<Vec<String>>,
    }

    impl RightOfIt {
        fn told(&self) -> Vec<String> {
            std::mem::take(&mut *self.told.lock())
        }
    }

    impl PointerBeyond for RightOfIt {
        fn adjoins(&self, _at: (u16, u16), _mode: (u16, u16), outward: (i8, i8)) -> bool {
            outward == (1, 0)
        }

        fn leave(&self, at: (u16, u16), _mode: (u16, u16)) -> bool {
            *self.at.lock() = Some((f64::from(at.0) + 0.5, f64::from(at.1) + 0.5));
            true
        }

        fn moved(&self, by: (f64, f64), buttons: u32) -> crate::config::Landed {
            let mut at = self.at.lock();
            let Some(point) = at.as_mut() else {
                return crate::config::Landed::Lost;
            };
            *point = (point.0 + by.0, point.1 + by.1);
            let (x, y) = (point.0.floor() as u16, point.1.floor() as u16);
            if x < 200 {
                self.told.lock().push(format!("0 {x},{y} {buttons}"));
                crate::config::Landed::Here {
                    at: (x, y),
                    mode: (200, 100),
                }
            } else {
                self.told
                    .lock()
                    .push(format!("1 {},{y} {buttons}", x - 200));
                crate::config::Landed::Elsewhere
            }
        }

        fn come_back(&self) {
            self.told.lock().push("back".into());
        }

        fn dropped(&self) {
            self.told.lock().push("dropped".into());
        }
    }

    /// An input whose window has the keyboard, with `desktop` beyond its image's edges.
    fn focused_beside(desktop: &Arc<RightOfIt>) -> Input {
        let beyond: Arc<dyn PointerBeyond> = desktop.clone();
        let mut input = Input::with_links(Some(beyond), None);
        input.focus_gained();
        input
    }

    /// A drag toward the image's edge where the guest's desktop puts another display, within
    /// reach of it, goes on past it, the host's pointer locked: its motion and its button go to the
    /// desktop, keys and the wheel to the host as ever. A move with no button held stays the
    /// window's. Back over the window's display, out of reach of the edge, the drag is the
    /// window's again, the host's pointer let go there; its last button up while away lets the
    /// host's pointer go where it is ([`Hold::Free`]) and tells the desktop the drag dropped,
    /// which has the window under the guest's cursor put the host's pointer over it (where the
    /// window system lets it: not on Wayland), and the guest's cursor stays where the drag left
    /// it, so the window's next move is sent
    #[test]
    fn a_drag_at_a_shared_edge_goes_on_past_it_and_its_end_drops_there() {
        let desktop = Arc::new(RightOfIt::default());
        let mut input = focused_beside(&desktop);
        input.moved(&at((99.9, 25.0)));
        assert_eq!(input.take_hold(), None, "no button held: the window's");
        assert!(!input.is_away());
        input.moved(&at((60.0, 25.0)));
        assert_eq!(input.take_hold(), None, "out of reach of the edge");
        assert_eq!(input.take(), vec![pointer(199, 50, 0), pointer(120, 50, 0)]);
        input.button_down(BUTTON_LEFT, &at((60.0, 25.0)));
        input.moved(&at((75.0, 25.0)));
        assert_eq!(input.take_hold(), Some(Hold::Lock));
        assert!(input.is_away());
        assert_eq!(input.take(), vec![pointer(120, 50, BUTTON_LEFT)]);
        assert_eq!(desktop.told(), ["0 150,50 1"]);
        // SDL's motion, in points: two pixels each. A place SDL reports itself is ignored.
        input.moved_by((30.0, 1.0), &at((75.0, 25.0)));
        input.moved(&at((50.0, 25.0)));
        input.key(0x04, true, false);
        input.wheel(
            Wheel {
                notches: (0, 1),
                lines: (0.0, 1.0),
                flipped: false,
                at: 0,
                fingers: false,
            },
            &at((99.9, 25.0)),
        );
        assert_eq!(desktop.told(), ["1 10,52 1"]);
        assert_eq!(
            input.take(),
            vec![
                ToHost::Key(KeyEvent::down(0x04)),
                ToHost::Wheel {
                    notches: (1, 0),
                    smooth: (2560, 0)
                },
            ]
        );
        assert_eq!(input.take_hold(), None);
        // Back across the edge, then in, the button held: the host's pointer goes where the
        // guest's cursor is, and the drag is the window's.
        input.moved_by((-10.0, 0.0), &at((75.0, 25.0)));
        assert_eq!(input.take_hold(), None, "within reach of the edge");
        input.moved_by((-30.0, 0.0), &at((75.0, 25.0)));
        assert_eq!(desktop.told(), ["0 190,52 1", "0 130,52 1", "back"]);
        assert_eq!(input.take_hold(), Some(Hold::Unlock((65.25, 26.25))));
        assert!(!input.is_away());
        input.button_up(BUTTON_LEFT, &at((65.25, 26.25)));
        assert_eq!(input.take(), vec![pointer(130, 52, 0)]);
        // Away again, the button comes up there: let go where it is, moved nowhere.
        input.button_down(BUTTON_LEFT, &at((90.0, 25.0)));
        input.moved(&at((99.9, 25.0)));
        assert_eq!(input.take_hold(), Some(Hold::Lock));
        input.moved_by((10.0, 0.0), &at((99.9, 25.0)));
        input.button_up(BUTTON_LEFT, &at((99.9, 25.0)));
        assert_eq!(
            desktop.told(),
            ["0 199,50 1", "1 19,50 1", "1 19,50 0", "dropped"]
        );
        assert_eq!(input.take_hold(), Some(Hold::Free));
        assert!(!input.is_away());
        assert_eq!(input.take(), vec![pointer(180, 50, BUTTON_LEFT)]);
        input.moved(&at((65.25, 26.25)));
        assert_eq!(
            input.take(),
            vec![pointer(130, 52, 0)],
            "the guest's cursor is elsewhere: sent"
        );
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
    /// there, kept away (`Input::stays_away`); what it sent and the desktop was told, taken.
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

    /// Moves, a drag past the image's edge and the wheel, as the tablet hears them.
    fn desk_work(input: &mut Input) -> Vec<ToHost> {
        input.moved(&at((20.0, 10.0)));
        input.moved(&at((40.0, 20.0)));
        input.button_down(BUTTON_RIGHT, &at((40.0, 20.0)));
        input.moved(&at((150.0, 10.0)));
        input.button_up(BUTTON_RIGHT, &at((150.0, 10.0)));
        input.moved(&at((60.0, 30.0)));
        input.wheel(
            Wheel {
                notches: (0, 1),
                lines: (0.0, 1.0),
                flipped: false,
                at: 0,
                fingers: false,
            },
            &at((60.0, 30.0)),
        );
        input.take()
    }

    /// Outside a game the tablet hears exactly what it hears with no guest's mouse, and the
    /// guest's mouse nothing: with the keyboard while the guest shows its cursor, or hides it for
    /// less than the settle past the hide's first move, however long the hide, and without the
    /// keyboard however long it hides it
    #[test]
    fn the_tablet_s_events_are_unchanged_outside_a_game() {
        let plain = desk_work(&mut focused_by(None));
        assert!(!plain.is_empty());
        for hidden in [None, Some(SETTLE_NS - 1), Some(20 * SETTLE_NS)] {
            let mouse = Arc::new(Mouse::default());
            *mouse.hidden.lock() = hidden;
            let mut input = focused_by(Some(Arc::clone(&mouse)));
            assert_eq!(desk_work(&mut input), plain, "hidden for {hidden:?}");
            assert_eq!(input.take_hold(), None);
            assert_eq!(mouse.take(), vec![]);
        }
        // Without the keyboard: moves alone, as a click gives the window the keyboard; the hide
        // outlives its first move by the settle and more.
        let mouse = Arc::new(Mouse::default());
        let mut input = Input::with_links(None, Some(Arc::clone(&mouse) as Arc<dyn PointerMotion>));
        for (n, x) in [(0, 20.0), (2, 150.0), (40, 60.0)] {
            mouse.hide_for(n * SETTLE_NS);
            input.moved(&at((x, 10.0)));
        }
        assert_eq!(input.take(), vec![pointer(40, 20, 0), pointer(120, 20, 0)]);
        assert_eq!(input.take_hold(), None);
        assert_eq!(mouse.take(), vec![]);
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

    /// With the keyboard, once the guest's hide of its cursor has outlived the hide's first move, which
    /// the tablet takes, by the settle, the host's pointer is locked where it is, and its motion,
    /// by whole counts, and the wheel's notches drive the guest's mouse, however far: the tablet
    /// hears nothing. Once the guest shows its cursor the pointer is the window's again, let go
    /// over the guest's cursor on the window's display, else where it was held
    #[test]
    fn a_hidden_cursor_s_motion_drives_the_guest_s_mouse_until_it_shows() {
        let mouse = Arc::new(Mouse::default());
        let mut input = focused_by(Some(Arc::clone(&mouse)));
        mouse.hide_for(0);
        input.moved(&at((98.0, 10.0)));
        assert_eq!(input.take_hold(), None, "the hide's first move");
        assert_eq!(input.take(), vec![pointer(196, 20, 0)], "the tablet's");
        mouse.hide_for(SETTLE_NS);
        input.moved(&at((99.0, 10.0)));
        assert_eq!(input.take_hold(), Some(Hold::Raw));
        assert!(input.is_locked() && input.drives_the_guest_s_mouse());
        input.moved_by((500.0, 0.0), &at((99.0, 10.0)));
        input.moved_by((300.5, -2.0), &at((99.0, 10.0)));
        input.moved_by((0.5, 0.0), &at((99.0, 10.0)));
        input.moved(&at((10.0, 10.0)));
        input.wheel(
            Wheel {
                notches: (0, 2),
                lines: (0.0, 2.0),
                flipped: true,
                at: 0,
                fingers: false,
            },
            &at((99.0, 10.0)),
        );
        assert_eq!(
            mouse.take(),
            vec![
                ((500, 0), 0, 0),
                ((300, -2), 0, 0),
                ((1, 0), 0, 0),
                ((0, 0), -2, 0)
            ]
        );
        assert_eq!(input.take(), vec![], "the tablet hears nothing");
        // The guest shows its cursor at pixel (50, 40) of the window's display.
        mouse.show();
        input.cursor_changed(&At {
            cursor: Some((50, 40)),
            ..at((99.0, 10.0))
        });
        assert_eq!(input.take_hold(), Some(Hold::Unlock((25.25, 20.25))));
        assert!(!input.is_locked());
        input.moved(&at((25.25, 20.25)));
        input.moved(&at((30.0, 20.25)));
        assert_eq!(input.take(), vec![pointer(50, 40, 0), pointer(60, 40, 0)]);
        // Hidden again, then shown on another display, seen at the next motion.
        mouse.hide_for(0);
        input.moved(&at((30.0, 21.0)));
        assert_eq!(
            input.take(),
            vec![pointer(60, 42, 0)],
            "the hide's first move"
        );
        mouse.hide_for(SETTLE_NS);
        input.moved(&at((30.0, 20.0)));
        assert_eq!(input.take_hold(), Some(Hold::Raw));
        mouse.show();
        input.moved_by((3.0, 0.0), &at((30.0, 20.0)));
        assert_eq!(mouse.take(), vec![((3, 0), 0, 0)]);
        assert_eq!(input.take_hold(), Some(Hold::Unlock((30.0, 20.0))));
        assert!(!input.drives_the_guest_s_mouse());
    }

    /// A button comes up by the route it went down by, held across either switch: one pressed on
    /// the tablet before the guest's mouse is driven comes up on the tablet where it last was; one
    /// pressed through the guest's mouse comes up through it after the guest shows its cursor
    #[test]
    fn a_button_held_across_the_switch_comes_up_by_its_own_route() {
        let mouse = Arc::new(Mouse::default());
        let mut input = focused_by(Some(Arc::clone(&mouse)));
        input.button_down(BUTTON_RIGHT, &at((20.0, 10.0)));
        assert_eq!(input.take(), vec![pointer(40, 20, BUTTON_RIGHT)]);
        mouse.hide_for(0);
        input.moved(&at((21.0, 10.0)));
        assert_eq!(
            input.take(),
            vec![pointer(42, 20, BUTTON_RIGHT)],
            "the hide's first move, the tablet's drag"
        );
        mouse.hide_for(SETTLE_NS);
        input.moved(&at((21.0, 10.0)));
        assert_eq!(input.take_hold(), Some(Hold::Raw));
        input.moved_by((4.0, 0.0), &at((21.0, 10.0)));
        input.button_down(BUTTON_LEFT, &at((21.0, 10.0)));
        input.moved_by((1.0, 1.0), &at((21.0, 10.0)));
        input.button_up(BUTTON_RIGHT, &at((21.0, 10.0)));
        assert_eq!(
            mouse.take(),
            vec![
                ((4, 0), 0, 0),
                ((0, 0), 0, BUTTON_LEFT),
                ((1, 1), 0, BUTTON_LEFT)
            ]
        );
        assert_eq!(
            input.take(),
            vec![pointer(42, 20, 0)],
            "the tablet's comes up there"
        );
        mouse.show();
        input.cursor_changed(&at((21.0, 10.0)));
        assert_eq!(input.take_hold(), Some(Hold::Unlock((21.0, 10.0))));
        input.button_up(BUTTON_LEFT, &at((21.0, 10.0)));
        assert_eq!(
            mouse.take(),
            vec![((0, 0), 0, 0)],
            "the mouse's comes up there"
        );
        assert_eq!(input.take(), vec![]);
        input.button_down(BUTTON_LEFT, &at((21.0, 10.0)));
        assert_eq!(input.take(), vec![pointer(42, 20, BUTTON_LEFT)]);
        assert_eq!(mouse.take(), vec![]);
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

    /// A cursor hidden until the mouse moves, as macOS hides it while text is typed, shows at the
    /// hide's first move, which the tablet takes: the guest's mouse is never driven and the
    /// tablet hears every move, however long each hide
    #[test]
    fn a_cursor_hidden_until_the_mouse_moves_drives_nothing() {
        let mouse = Arc::new(Mouse::default());
        let mut input = focused_by(Some(Arc::clone(&mouse)));
        for (typed, x, pixel) in [(2, 20.0, 40), (9, 40.0, 80)] {
            mouse.hide_for(typed * 1_000_000_000);
            input.moved(&at((x, 10.0)));
            // The guest shows its cursor at that move.
            mouse.show();
            input.cursor_changed(&at((x, 10.0)));
            input.moved(&at((x + 1.0, 10.0)));
            assert_eq!(input.take_hold(), None, "typed for {typed} s");
            assert!(!input.is_locked() && !input.drives_the_guest_s_mouse());
            assert_eq!(
                input.take(),
                vec![pointer(pixel, 20, 0), pointer(pixel + 2, 20, 0)],
                "every move the tablet's"
            );
        }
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
