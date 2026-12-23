//! A window's input: AppKit's events, as the window's view and the application see them, to the
//! host's callbacks ([`crate::config::WindowCallbacks`]).
//!
//! An [`InputState`] belongs to one window and lives on the main thread. The view calls it for
//! each event it receives, and the application calls [`InputState::app_send_event`] for the key
//! window's events before AppKit dispatches them. It reads each event's values (every send
//! through the message layer, `reims_vgpu_vulkan::os::msg`), decides with the crate's pure logic
//! ([`crate::keys`], [`crate::grab`], [`crate::scroll`], [`crate::geometry`],
//! [`crate::keymap`]) in an [`InputLogic`] that takes plain values, and calls the host's
//! callbacks, taken from the [`Window`] at each event: after the window's end there are none,
//! and nothing is sent.
//!
//! What the guest gets:
//! - **The pointer** once the guest has a mode, at the guest pixel under the host's pointer, over
//!   the image alone; outside it only in a drag, held at the image's nearest edge
//!   ([`grab::pointer_outside_image`]), so a drag that leaves the image ends in the guest; AppKit
//!   keeps sending the drag's moves to the view meanwhile. A click in the image is sent, the one
//!   that makes the window key too (the view takes the first mouse). A click outside the image,
//!   and one of a button past the guest tablet's five, is not sent and starts nothing. A
//!   button's release is sent wherever it happens. Nothing holds the host's pointer but a game's
//!   lock and a drag gone on onto another display, below: it goes where the person moves it, and
//!   the window can always be resized.
//! - **A drag onto another display**, where the host gives the guest's desktop
//!   ([`crate::PointerBeyond`]): a drag moving toward an edge of the image where the guest placed
//!   another display, within reach of it, goes on past it ([`crate::beyond`], as on Linux and
//!   Windows): the window holds the host's pointer still
//!   (`CGAssociateMouseAndMouseCursorPosition(false)`, which the view applies) and hides its
//!   cursor, and the drag events' deltas (the window's points, as the host accelerates them) and
//!   its buttons go to the desktop, which moves the guest's cursor over whichever display they
//!   reach, through that display's window. Back over the window's display, out of reach of the
//!   edge, the pointer is the window's again, let go over the guest's cursor
//!   (`CGWarpMouseCursorPosition`). The drag's last button up while away lets the pointer go, and
//!   the window of the display the guest's cursor is on puts it over the cursor
//!   ([`put_pointer`]). The release chord, ⌃⌥⌘, losing the keyboard and closing let it go where
//!   it was held. Neither call asks the person for a permission.
//! - **The wheel** over the image, once the guest has a mode, after the pointer's position where
//!   it moved: a window that is not key gets no moves, and the guest scrolls where the host's
//!   pointer is. Where the host takes smooth scrolling, each event goes with its phases, and a
//!   gesture that began over the image goes to its end, momentum included ([`crate::scroll`]);
//!   else the guest gets wheel notches. Where the guest's own devices take scrolling
//!   ([`crate::PointerMotion::scrolled`]), each event goes to them instead, a precise device's
//!   (a trackpad's, momentum included) with its distance in points.
//! - **Keys** by position ([`crate::keymap`]), one down and one up each: the host's repeats are
//!   dropped, since the guest repeats a held key itself. A key, or a click sent to the guest,
//!   that AppKit reports with a modifier the window did not see change (one pressed before the
//!   window was key) brings the guest's modifiers into line first. Every key is the guest's while
//!   the window is key, ⌘ shortcuts included: the application takes a ⌘ key from AppKit before
//!   its menu sees it, and a key-up under ⌘, which AppKit never hands a view, there too. The
//!   menu stays in the pointer's reach. The system's own shortcuts (⌘Tab, ⌘Space, Mission Control,
//!   the screenshot keys) stay the host's: only an undocumented call turns them off
//!   (`crate::grab`).
//! - **No stuck keys**: losing the keyboard, the release chord and closing send an up for every
//!   key held; losing the keyboard and closing lift the buttons held too.
//! - **For games**, where the guest has its own mouse ([`crate::PointerMotion`]): while the window
//!   is key and the pointer is over the image, once the guest's hide of its cursor on every
//!   display has outlived the hide's first move, which the tablet takes, by the settle
//!   ([`crate::game::SETTLE_NS`]), the window holds the host's pointer still
//!   (`CGAssociateMouseAndMouseCursorPosition(false)`, which the view applies) and hands its
//!   unaccelerated motion (the events' `kCGEventUnacceleratedPointerMovementX` and `Y`, else their
//!   deltas), its buttons pressed meanwhile and a mouse wheel's notches to the guest's mouse
//!   ([`crate::game`]), until the guest shows its cursor again, where the host's pointer is let go
//!   over it; a button comes up by the route it went down by. The title names the release chord,
//!   ⌃⌥⌘, while the lock holds ([`grab::held_suffix`]): pressing it lifts every key held, lets the
//!   pointer go where it was held, and leaves the rest of that hide to the tablet until the guest
//!   shows its cursor ([`Game::released`]). Losing the keyboard and closing let the pointer go
//!   where it was held too.

use std::sync::Arc;

use objc2_app_kit::{NSCursor, NSEvent, NSEventPhase, NSEventType};
use objc2_core_foundation::CGPoint;
use objc2_core_graphics::{CGError, CGEvent, CGEventField, CGWarpMouseCursorPosition};
use reims_vgpu_vulkan::os::msg;

use crate::beyond::{Back, Beyond, Hold, point_of};
use crate::config::{
    GuestScroll, MomentumPhase, PointerBeyond, PointerMotion, ScrollEvent, ScrollPhase,
    WindowCallbacks,
};
use crate::game::Game;
use crate::geometry::{self, Rect};
use crate::grab::{self, Grab, HostOs};
use crate::handle::Window;
use crate::keymap;
use crate::keys::{
    CAPS_LOCK, FLAG_CAPS_LOCK, FLAG_COMMAND, FLAG_CONTROL, FLAG_OPTION, FLAG_SHIFT, KVK_CAPS_LOCK,
    KeyEvent, KeyState, Modifiers,
};
use crate::scroll::{self, Gesture, Scroll, ScrollInput};

// CoreGraphics' own, which objc2-core-graphics binds only with its `libc` feature.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C-unwind" {
    fn CGAssociateMouseAndMouseCursorPosition(connected: libc::boolean_t) -> CGError;
}

/// Joins the host's pointer to the mouse again (`true`), or holds it still while the mouse's
/// events go on reporting its motion: whether CoreGraphics did.
fn associate_mouse(connected: bool) -> bool {
    // SAFETY: CoreGraphics' function takes a boolean and returns its error, on any thread.
    let error = unsafe { CGAssociateMouseAndMouseCursorPosition(libc::boolean_t::from(connected)) };
    error == CGError::Success
}

/// What the view knows when an event reaches it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ViewContext {
    /// The event's location in the view, in flipped points (y down), for a mouse or scroll
    /// event.
    pub(crate) point: Option<(f64, f64)>,
    /// The image's rectangle in the view, in flipped points.
    pub(crate) image: Rect,
    /// The guest's mode, once it has set one.
    pub(crate) guest: Option<(u16, u16)>,
    /// Whether the window was key when the event arrived.
    pub(crate) window_is_key: bool,
    /// The guest's cursor, in its mode's pixels, where it shows over the window's display.
    pub(crate) cursor: Option<(u16, u16)>,
}

/// What the input sends the host, in the order it is sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToHost {
    /// `pointer(x, y, width, height, buttons)`.
    Pointer(PointerAt),
    /// `wheel(dy, dx)`.
    Wheel {
        /// Notches up.
        dy: i32,
        /// Notches left.
        dx: i32,
    },
    /// `scroll(event)`.
    Scroll(ScrollEvent),
    /// `key(usage, down)`.
    Key(KeyEvent),
}

/// A pointer event: where, in which mode, with which buttons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PointerAt {
    /// The guest pixel, `x` then `y`.
    at: (u16, u16),
    /// The guest's mode, width then height, neither 0.
    mode: (u16, u16),
    /// The `BUTTON_*` bits held.
    buttons: u32,
}

/// A key event's values, read from its `NSEvent`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct KeyInput {
    /// `keyCode`.
    keycode: u16,
    /// `modifierFlags`, device-dependent bits included.
    flags: u64,
    /// `isARepeat`; false for `flagsChanged:`, which has none.
    repeat: bool,
}

/// The view's point over the guest's cursor in `cx`, where it shows over the window's display.
fn cursor_point(cx: &ViewContext) -> Option<(f64, f64)> {
    let mode = guest_mode(cx)?;
    let cursor = cx.cursor?;
    let inside = (cursor.0.min(mode.0 - 1), cursor.1.min(mode.1 - 1));
    Some(point_of(inside, cx.image, mode))
}

/// The guest's mode in `cx`, where it has one with pixels: the pointer is sent only then, since
/// the host scales it by the mode.
fn guest_mode(cx: &ViewContext) -> Option<(u16, u16)> {
    cx.guest.filter(|&(width, height)| width > 0 && height > 0)
}

/// Whether the application takes a key event from AppKit (with `flags` its `modifierFlags`) for
/// the guest, before AppKit dispatches it: one with ⌘ held, a key-down that would otherwise go
/// to the menu, or a key-up, which AppKit never hands the view.
fn app_takes(flags: u64) -> bool {
    flags & FLAG_COMMAND != 0
}

/// Whether `event`, a `keyDown:`, is ⌃⌘F, the one shortcut that is the window's: the menu's Enter
/// Full Screen, which a window in full screen has no title bar to leave by. By the letter, as the
/// menu matches it: the layout's own, or the one it types under ⌘ and ⌃, for a layout with no
/// Latin letters. AppKit hands the view the key should its menu not take it.
pub(crate) fn toggles_full_screen(event: &NSEvent) -> bool {
    let held = modifier_flags(event) & (FLAG_COMMAND | FLAG_CONTROL | FLAG_OPTION | FLAG_SHIFT);
    if held != FLAG_COMMAND | FLAG_CONTROL {
        return false;
    }
    let own = msg::get("charactersIgnoringModifiers", || {
        event.charactersIgnoringModifiers()
    });
    let typed = msg::get("characters", || event.characters());
    [own, typed]
        .into_iter()
        .flatten()
        .any(|text| matches!(text.to_string().as_str(), "f" | "F" | "\u{6}"))
}

/// A scroll event's `phase`. Stationary (fingers held still) is Changed.
fn scroll_phase(phase: NSEventPhase) -> ScrollPhase {
    [
        (NSEventPhase::MayBegin, ScrollPhase::MayBegin),
        (NSEventPhase::Began, ScrollPhase::Began),
        (NSEventPhase::Ended, ScrollPhase::Ended),
        (NSEventPhase::Cancelled, ScrollPhase::Cancelled),
        (NSEventPhase::Changed, ScrollPhase::Changed),
        (NSEventPhase::Stationary, ScrollPhase::Changed),
    ]
    .into_iter()
    .find_map(|(bit, ours)| phase.contains(bit).then_some(ours))
    .unwrap_or(ScrollPhase::None)
}

/// A scroll event's `momentumPhase`. Cancelled is Ended, and Stationary is Changed.
fn momentum_phase(phase: NSEventPhase) -> MomentumPhase {
    [
        (NSEventPhase::Began, MomentumPhase::Began),
        (NSEventPhase::Ended, MomentumPhase::Ended),
        (NSEventPhase::Cancelled, MomentumPhase::Ended),
        (NSEventPhase::Changed, MomentumPhase::Changed),
        (NSEventPhase::Stationary, MomentumPhase::Changed),
    ]
    .into_iter()
    .find_map(|(bit, ours)| phase.contains(bit).then_some(ours))
    .unwrap_or(MomentumPhase::None)
}

/// One window's input decisions, from plain values: what each event sends the host
/// ([`InputLogic::out`]) and what the view does after it.
#[derive(Debug, Default)]
struct InputLogic {
    /// Whether the keyboard in use is ISO ([`crate::native::is_iso_keyboard`]), asked again at
    /// each key event.
    iso: bool,
    /// The keys the guest was told are down.
    keys: KeyState,
    /// The usage each key the guest was told is down went down as, by its `keyCode`: its up
    /// names the same usage though `iso` changed between them (another keyboard typed on), so
    /// the guest is never left holding the down.
    downs: Vec<(u16, u16)>,
    /// Precise scrolling's points not yet a notch.
    scroll: Scroll,
    /// Which smooth scrolling events go to the guest.
    gesture: Gesture,
    /// The `BUTTON_*` bits of the buttons the guest was told are down.
    buttons: u32,
    /// The pointer event last sent.
    last: Option<PointerAt>,
    /// What to send, in order, since the host's callbacks last took it.
    out: Vec<ToHost>,
    /// The guest's own mouse, where the host gives it.
    motion: Option<Arc<dyn PointerMotion>>,
    /// Whether the host's pointer drives it.
    game: Game,
    /// What the view does with the host's pointer next, since it last took it.
    hold: Option<Hold>,
    /// The guest's desktop past the image's edges, where the host gives it
    /// ([`crate::PointerBeyond`]).
    beyond: Option<Arc<dyn PointerBeyond>>,
    /// Whether a drag has gone past the image's edge ([`crate::beyond`]).
    away: Beyond,
}

impl InputLogic {
    /// Nothing held, on an ISO keyboard (`iso`) or not.
    fn new(iso: bool) -> InputLogic {
        InputLogic {
            iso,
            ..InputLogic::default()
        }
    }

    /// Sends the pointer at the guest pixel under `point`, with the buttons held.
    fn send_pointer(&mut self, point: (f64, f64), image: Rect, mode: (u16, u16)) {
        let at = geometry::pointer_to_guest(point, image, mode);
        self.send_pointer_at(at, mode);
    }

    /// Sends the pointer at `at` in `mode`, with the buttons held.
    fn send_pointer_at(&mut self, at: (u16, u16), mode: (u16, u16)) {
        let event = PointerAt {
            at,
            mode,
            buttons: self.buttons,
        };
        self.last = Some(event);
        self.out.push(ToHost::Pointer(event));
    }

    /// Sends the pointer at the guest pixel under `point` unless it is there already, with the
    /// same buttons.
    fn move_pointer(&mut self, point: (f64, f64), image: Rect, mode: (u16, u16)) {
        let at = geometry::pointer_to_guest(point, image, mode);
        let event = PointerAt {
            at,
            mode,
            buttons: self.buttons,
        };
        if self.last != Some(event) {
            self.send_pointer_at(at, mode);
        }
    }

    /// Sends `events`, keys down and up.
    fn send_keys(&mut self, events: Vec<KeyEvent>) {
        self.out.extend(events.into_iter().map(ToHost::Key));
    }

    /// Brings the modifiers the guest holds into line with an event's `flags`.
    fn sync_modifiers(&mut self, flags: u64) {
        let events = self.keys.sync_modifiers(flags);
        self.send_keys(events);
    }

    /// Ups for every key held.
    fn lift_keys(&mut self) {
        let events = self.keys.release_all();
        self.downs.clear();
        self.send_keys(events);
    }

    /// Lifts every button held, where the pointer was last sent; gone past the edge, where the
    /// guest's desktop has it.
    fn lift_buttons(&mut self) {
        if self.buttons == 0 {
            return;
        }
        self.buttons = 0;
        if self.away.is_away() {
            self.away_buttons();
            return;
        }
        if let Some(last) = self.last {
            self.send_pointer_at(last.at, last.mode);
        }
    }

    /// The buttons changed while away: the guest's desktop sends them where the pointer is.
    fn away_buttons(&mut self) {
        if let Some(beyond) = self.beyond.clone() {
            self.away.buttons(beyond.as_ref(), self.buttons);
        }
    }

    /// The pointer came back to the window at `back`: the host's pointer is let go there, and
    /// the guest pixel is the last sent.
    fn came_back(&mut self, back: Back) {
        self.hold = Some(Hold::Unlock(back.point));
        if let Some(last) = self.last {
            self.last = Some(PointerAt {
                at: back.at,
                mode: last.mode,
                buttons: self.buttons,
            });
        }
    }

    /// Lets go of a drag gone past the edge, the host's pointer where it was held.
    fn let_go_away(&mut self) {
        let beyond = self.beyond.clone();
        if let Some(back) = self.away.let_go(beyond.as_deref()) {
            self.came_back(back);
        }
    }

    /// A button went down: `bit` its `BUTTON_*` bit, 0 for one past the guest tablet's five,
    /// `flags` the event's `modifierFlags`. Sent over the image, the click that makes the window
    /// key too; driving the guest's mouse, it goes down there.
    fn button_down(&mut self, bit: u32, flags: u64, cx: &ViewContext) {
        self.end_glide();
        if self.game.press(self.motion.as_deref(), bit) {
            return;
        }
        if self.away.is_away() {
            // A drag gone past the edge: the button goes where the pointer is.
            if bit != 0 {
                self.sync_modifiers(flags);
                self.buttons |= bit;
                self.away_buttons();
            }
            return;
        }
        let (Some(mode), Some(point)) = (guest_mode(cx), cx.point) else {
            return;
        };
        if bit == 0 || !geometry::contains(cx.image, point) {
            return;
        }
        self.sync_modifiers(flags);
        self.buttons |= bit;
        self.send_pointer(point, cx.image, mode);
    }

    /// A button went up: `bit` its `BUTTON_*` bit. Sent only for a button the guest was told
    /// is down, wherever the pointer is, by the route it went down by (the guest's mouse, or the
    /// tablet, where it last was while the pointer drives the mouse).
    fn button_up(&mut self, bit: u32, cx: &ViewContext) {
        if self.game.release(self.motion.as_deref(), bit) {
            return;
        }
        if bit == 0 || self.buttons & bit == 0 {
            return;
        }
        self.buttons &= !bit;
        if self.away.is_away() {
            // Gone past the edge: up where the guest's desktop has the pointer; the last button
            // up ends the drag there ([`Beyond::dropped`]).
            self.away_buttons();
            if self.buttons == 0 {
                let beyond = self.beyond.clone();
                if self.away.dropped(beyond.as_deref()) {
                    self.hold = Some(Hold::Free);
                    self.last = None;
                }
            }
            return;
        }
        match (guest_mode(cx), cx.point) {
            (Some(mode), Some(point)) if !self.game.is_on() => {
                self.send_pointer(point, cx.image, mode);
            }
            _ => {
                if let Some(last) = self.last {
                    self.send_pointer_at(last.at, last.mode);
                }
            }
        }
    }

    /// The pointer moved, or dragged, by `by`, its device's unaccelerated counts. With the window
    /// key and the pointer over the image, the guest's cursor hidden, it drives the guest's mouse
    /// ([`crate::game`]); else the tablet goes where it is, outside the image only in a drag
    /// ([`grab::pointer_outside_image`]).
    fn moved(&mut self, by: (f64, f64), cx: &ViewContext) {
        if let Some(motion) = self.motion.clone() {
            if self.game.is_on() {
                let cursor = cursor_point(cx);
                if let Some(hold) = self.game.moved(motion.as_ref(), by, cursor) {
                    self.hold = Some(hold);
                }
                return;
            }
            if cx.window_is_key
                && guest_mode(cx).is_some()
                && let Some(point) = cx.point
                && geometry::contains(cx.image, point)
                && let Some(hold) = self.game.begin(motion.as_ref(), point)
            {
                self.hold = Some(hold);
                return;
            }
        }
        if let (Some(mode), Some(point)) = (guest_mode(cx), cx.point)
            && (geometry::contains(cx.image, point)
                || grab::pointer_outside_image(self.buttons != 0))
        {
            if self.buttons != 0
                && let Some(beyond) = self.beyond.clone()
                && let Some(hold) = self.away.reached(
                    beyond.as_ref(),
                    point,
                    cx.image,
                    mode,
                    self.buttons,
                    self.last.map(|last| last.at),
                )
            {
                self.hold = Some(hold);
                return;
            }
            self.move_pointer(point, cx.image, mode);
        }
    }

    /// The pointer gone past the image's edge moved by `by`, the event's deltas: the window's
    /// points as the host moves its pointer (accelerated), y down. The guest's desktop takes it
    /// on, until it lands back over the window's display, away from the edge
    /// ([`Beyond::moved`]).
    fn moved_away(&mut self, by: (f64, f64), cx: &ViewContext) {
        let Some(beyond) = self.beyond.clone() else {
            return;
        };
        if let Some(back) = self.away.moved(beyond.as_ref(), by, cx.image, self.buttons) {
            self.came_back(back);
        }
    }

    /// The guest showed or hid its cursor: driving the guest's mouse, the pointer is the
    /// window's again once the guest shows it, the host's pointer let go over it.
    fn cursor_changed(&mut self, cx: &ViewContext) {
        if let Some(motion) = self.motion.clone()
            && let Some(hold) = self.game.shown(motion.as_ref(), cursor_point(cx))
        {
            self.hold = Some(hold);
        }
    }

    /// The OS would not hold the host's pointer still: the pointer is the window's again, where
    /// it was held.
    fn lock_refused(&mut self) {
        if let Some(hold) = self.game.refused() {
            self.hold = Some(hold);
            return;
        }
        self.let_go_away();
    }

    /// The keyboard lost, or the window's end: the pointer driving the guest's mouse is the
    /// window's again, where it was held.
    fn end_game(&mut self) {
        if let Some(hold) = self.game.end() {
            self.hold = Some(hold);
        }
    }

    /// The person pressed the release chord: as [`Self::end_game`], and the rest of a hide the
    /// pointer drove the guest's mouse in is the tablet's ([`Game::released`]).
    fn release_game(&mut self) {
        if let Some(hold) = self.game.released(self.motion.as_deref()) {
            self.hold = Some(hold);
        }
    }

    /// The wheel or a trackpad scrolled: as smooth scrolling when `smooth` (the host takes
    /// it), else as notches.
    fn scrolled(&mut self, input: ScrollInput, smooth: bool, cx: &ViewContext) {
        if self.game.is_on() && !input.precise {
            // A mouse's wheel, while the pointer drives the guest's mouse: its notches go there.
            let (dy, _dx) = self.scroll.feed(input);
            if dy != 0 {
                self.game.wheel(self.motion.as_deref(), dy);
                return;
            }
        }
        let over = match (guest_mode(cx), cx.point) {
            (Some(mode), Some(point)) if geometry::contains(cx.image, point) => Some((point, mode)),
            _ => None,
        };
        if smooth {
            self.scrolled_smoothly(input, cx.point, over, cx.image);
            return;
        }
        let Some((point, mode)) = over else {
            return;
        };
        let (dy, dx) = self.scroll.feed(input);
        // Gone past the edge, the guest's cursor is where the desktop has it: the pointer stays.
        let away = self.away.is_away();
        if self.guest_scrolls((dy, dx), input) {
            if !away {
                self.move_pointer(point, cx.image, mode);
            }
        } else if dy != 0 || dx != 0 {
            if !away {
                self.move_pointer(point, cx.image, mode);
            }
            self.out.push(ToHost::Wheel { dy, dx });
        }
    }

    /// Whether the guest's own devices took the event ([`PointerMotion::scrolled`]): a precise
    /// device's distance, else its `notches`.
    fn guest_scrolls(&self, notches: (i32, i32), input: ScrollInput) -> bool {
        // With a modifier held a notch may mean something else than scrolling (a zoom), so it
        // stays whole.
        let scroll = GuestScroll {
            delta: if input.precise {
                scroll::smooth(input)
            } else {
                notches
            },
            precise: input.precise,
            glide: !input.precise && self.keys.held_modifiers() == Modifiers::default(),
            phase: input.phase,
            momentum: input.momentum,
            coast: false,
        };
        self.motion
            .as_ref()
            .is_some_and(|motion| motion.scrolled(scroll))
    }

    /// A key or a button went down: what the guest glides of the wheel's notches ends.
    fn end_glide(&self) {
        if let Some(motion) = &self.motion {
            motion.end_glide();
        }
    }

    /// Smooth scrolling: the event goes where [`Gesture::route`] sends it, the pointer at `at`,
    /// after the pointer's position where the pointer is over the image (`over`: where, in which
    /// mode), with its notches. An event of no phase, no distance and no notch is not sent.
    fn scrolled_smoothly(
        &mut self,
        input: ScrollInput,
        at: Option<(f64, f64)>,
        over: Option<((f64, f64), (u16, u16))>,
        image: Rect,
    ) {
        if !self
            .gesture
            .route(input.phase, input.momentum, at, over.is_some())
        {
            return;
        }
        let (dy, dx) = scroll::smooth(input);
        let event = ScrollEvent {
            dy,
            dx,
            phase: input.phase,
            momentum: input.momentum,
            notches: self.scroll.feed(input),
        };
        if event == ScrollEvent::default() {
            return;
        }
        if let Some((point, mode)) = over
            && !self.away.is_away()
        {
            self.move_pointer(point, image, mode);
        }
        if !self.guest_scrolls(event.notches, input) {
            self.out.push(ToHost::Scroll(event));
        }
    }

    /// The host's Caps Lock is as `flags`, an event's or the window's gain of the keyboard, has it:
    /// changed while another window had the keyboard, the guest's follows ([`CAPS_LOCK`]).
    fn host_caps_lock(&mut self, flags: u64) {
        if CAPS_LOCK.follows(flags & FLAG_CAPS_LOCK != 0) {
            self.send_keys(KeyEvent::caps_lock_pressed().to_vec());
        }
    }

    /// A key went down (`keyDown:`).
    fn key_down(&mut self, key: KeyInput) {
        if key.repeat {
            return;
        }
        self.host_caps_lock(key.flags);
        self.sync_modifiers(key.flags);
        if let Some(usage) = keymap::usb_usage(key.keycode, self.iso) {
            let event = self.keys.key_down(usage, false);
            if event.is_some() {
                self.end_glide();
                self.downs.retain(|&(keycode, _)| keycode != key.keycode);
                self.downs.push((key.keycode, usage));
            }
            self.out.extend(event.map(ToHost::Key));
        }
    }

    /// A key went up (`keyUp:`): sent for a key the guest was told is down, as the usage it went
    /// down as ([`Self::downs`]).
    fn key_up(&mut self, key: KeyInput) {
        self.sync_modifiers(key.flags);
        let went_down = (self.downs.iter())
            .position(|&(keycode, _)| keycode == key.keycode)
            .map(|at| self.downs.remove(at).1);
        if let Some(usage) = went_down.or_else(|| keymap::usb_usage(key.keycode, self.iso)) {
            let event = self.keys.key_up(usage);
            self.out.extend(event.map(ToHost::Key));
        }
    }

    /// A modifier changed (`flagsChanged:`); ⌃⌥⌘ all held while a game's lock holds, or while a
    /// drag has gone past the image's edge, is the release chord: every key held is lifted, the
    /// lock ends ([`Self::release_game`]) and the drag is let go where the host's pointer was held
    /// ([`Self::let_go_away`]). macOS's window holds no keyboard grab, so the chord lets go
    /// of nothing else ([`Grab::release_chord`]).
    fn flags_changed(&mut self, key: KeyInput) {
        if key.keycode == KVK_CAPS_LOCK {
            CAPS_LOCK.pressed();
        }
        self.host_caps_lock(key.flags);
        let events = self.keys.flags_changed(key.keycode, key.flags);
        self.send_keys(events);
        let held = self.game.is_on() || self.away.is_away();
        let chord = Grab::new().release_chord(self.keys.held_modifiers(), HostOs::MacOs, held);
        if chord {
            self.lift_keys();
            self.release_game();
            self.let_go_away();
        }
    }

    /// The application saw a key event before AppKit dispatches it: true when the input takes
    /// it ([`app_takes`]).
    fn app_key(&mut self, down: bool, key: KeyInput) -> bool {
        if !app_takes(key.flags) {
            return false;
        }
        if down {
            self.key_down(key);
        } else {
            self.key_up(key);
        }
        true
    }

    /// The window stopped being key.
    fn focus_lost(&mut self) {
        self.lift_keys();
        self.lift_buttons();
        self.game.lift(self.motion.as_deref());
        self.end_game();
        self.let_go_away();
    }

    /// The window is closing.
    fn window_closing(&mut self) {
        self.lift_keys();
        self.lift_buttons();
        self.game.lift(self.motion.as_deref());
        self.end_game();
        self.let_go_away();
    }
}

/// Calls the host's callback for `event`, if the host gave one.
fn call_host(callbacks: &WindowCallbacks, event: ToHost) {
    match event {
        ToHost::Pointer(p) => {
            if let Some(pointer) = &callbacks.pointer {
                pointer(p.at.0, p.at.1, p.mode.0, p.mode.1, p.buttons);
            }
        }
        ToHost::Wheel { dy, dx } => {
            if let Some(wheel) = &callbacks.wheel {
                wheel(dy, dx);
            }
        }
        ToHost::Scroll(event) => {
            if let Some(scroll) = &callbacks.scroll {
                scroll(event);
            }
        }
        ToHost::Key(key) => {
            if let Some(callback) = &callbacks.key {
                callback(key.usage, key.down);
            }
        }
    }
}

/// `event.type`.
fn event_type(event: &NSEvent) -> NSEventType {
    msg::get("type", || event.r#type())
}

/// `event.modifierFlags`, device-dependent bits included.
fn modifier_flags(event: &NSEvent) -> u64 {
    msg::get("modifierFlags", || event.modifierFlags()).0 as u64
}

/// `event.buttonNumber`'s `BUTTON_*` bit.
fn button_bit(event: &NSEvent) -> u32 {
    geometry::button_bit(msg::get("buttonNumber", || event.buttonNumber()) as i64)
}

/// A key event's values; `repeat` whether to read `isARepeat`, which only `keyDown:` and
/// `keyUp:` events answer.
fn key_input(event: &NSEvent, repeat: bool) -> KeyInput {
    KeyInput {
        keycode: msg::get("keyCode", || event.keyCode()),
        flags: modifier_flags(event),
        repeat: repeat && msg::get("isARepeat", || event.isARepeat()),
    }
}

/// A pointer event's motion, unaccelerated: its device's counts
/// (`kCGEventUnacceleratedPointerMovementX` and `Y`), else, for an event with none, its deltas.
fn unaccelerated_motion(event: &NSEvent) -> (f64, f64) {
    let cg_event = msg::get("CGEvent", || event.CGEvent());
    let field = |field: CGEventField| {
        cg_event
            .as_deref()
            .map_or(0.0, |e| CGEvent::double_value_field(Some(e), field))
    };
    let raw = (
        field(CGEventField::EventUnacceleratedPointerMovementX),
        field(CGEventField::EventUnacceleratedPointerMovementY),
    );
    if raw != (0.0, 0.0) {
        return raw;
    }
    (
        msg::get("deltaX", || event.deltaX()),
        msg::get("deltaY", || event.deltaY()),
    )
}

/// A scroll event's values ([`ScrollInput`]).
fn scroll_input(event: &NSEvent) -> ScrollInput {
    let cg_event = msg::get("CGEvent", || event.CGEvent());
    let line = |axis: CGEventField| {
        cg_event
            .as_deref()
            .map_or(0, |e| CGEvent::integer_value_field(Some(e), axis))
    };
    ScrollInput {
        precise: msg::get("hasPreciseScrollingDeltas", || {
            event.hasPreciseScrollingDeltas()
        }),
        delta: (
            msg::get("scrollingDeltaX", || event.scrollingDeltaX()),
            msg::get("scrollingDeltaY", || event.scrollingDeltaY()),
        ),
        lines: (
            line(CGEventField::ScrollWheelEventDeltaAxis2),
            line(CGEventField::ScrollWheelEventDeltaAxis1),
        ),
        inverted: msg::get("isDirectionInvertedFromDevice", || {
            event.isDirectionInvertedFromDevice()
        }),
        phase: scroll_phase(msg::get("phase", || event.phase())),
        momentum: momentum_phase(msg::get("momentumPhase", || event.momentumPhase())),
    }
}

/// Puts the host's pointer at `at`, in the displays' global coordinates, where a drag gone past
/// another window's image's edge ended over this window's display, so that the host's pointer and
/// the guest's cursor agree ([`crate::Window::pointer_dropped_from_beyond`]):
/// `CGWarpMouseCursorPosition`, then joined to the mouse, which ends the warp's pause of the
/// mouse's events. Neither asks the person for a permission.
pub(crate) fn put_pointer(at: CGPoint) {
    CGWarpMouseCursorPosition(at);
    associate_mouse(true);
}

/// One window's input state.
#[derive(Debug)]
pub(crate) struct InputState {
    /// The window whose callbacks the input goes to.
    window: Arc<Window>,
    /// The decisions.
    logic: InputLogic,
    /// Whether the host's cursor is hidden while a drag is past the image's edge (`NSCursor`'s
    /// `hide`, undone once by its `unhide`).
    hidden: bool,
}

impl InputState {
    /// The input state of `window`, made on the main thread, driving the guest's mouse where the
    /// host gives it.
    pub(crate) fn new(window: Arc<Window>) -> InputState {
        let mut logic = InputLogic::new(crate::native::is_iso_keyboard());
        let callbacks = window.callbacks();
        logic.motion = callbacks
            .as_ref()
            .and_then(|callbacks| callbacks.motion.clone());
        logic.beyond = callbacks.and_then(|callbacks| callbacks.beyond);
        InputState {
            window,
            logic,
            hidden: false,
        }
    }

    /// Asks HIToolbox whether the keyboard in use is ISO, before a key event is mapped: it
    /// follows the keyboard last typed on, so one plugged in after the window opened maps its
    /// own way.
    fn follow_keyboard(&mut self) {
        self.logic.iso = crate::native::is_iso_keyboard();
    }

    /// Sends what the event decided through the host's callbacks while the window lives
    /// ([`Window::send_each`]), each pointer event telling the window first
    /// ([`Window::pointer_sent`]).
    fn finish(&mut self) {
        let window = &self.window;
        window.send_each(std::mem::take(&mut self.logic.out), |callbacks, event| {
            if matches!(event, ToHost::Pointer(_)) {
                window.pointer_sent();
            }
            call_host(callbacks, event);
        });
    }

    /// A button went down (`mouseDown:`, `rightMouseDown:`, `otherMouseDown:`).
    pub(crate) fn mouse_down(&mut self, event: &NSEvent, cx: &ViewContext) {
        self.logic
            .button_down(button_bit(event), modifier_flags(event), cx);
        self.finish();
    }

    /// A button went up (`mouseUp:`, `rightMouseUp:`, `otherMouseUp:`).
    pub(crate) fn mouse_up(&mut self, event: &NSEvent, cx: &ViewContext) {
        self.logic.button_up(button_bit(event), cx);
        self.finish();
    }

    /// The pointer moved, with or without a button held (`mouseMoved:`, `*MouseDragged:`).
    pub(crate) fn mouse_moved(&mut self, event: &NSEvent, cx: &ViewContext) {
        if self.logic.away.is_away() {
            let by = (
                msg::get("deltaX", || event.deltaX()),
                msg::get("deltaY", || event.deltaY()),
            );
            self.logic.moved_away(by, cx);
        } else {
            self.logic.moved(unaccelerated_motion(event), cx);
        }
        self.finish();
    }

    /// The guest showed or hid its cursor (the module doc).
    pub(crate) fn cursor_changed(&mut self, cx: &ViewContext) {
        self.logic.cursor_changed(cx);
    }

    /// Holds the host's pointer still while it drives the guest's mouse, or lets it go at a
    /// point in the view's points, which `global` places in the displays' global coordinates, as
    /// the logic asks: `CGAssociateMouseAndMouseCursorPosition`, whose events go on reporting the
    /// mouse's motion with the pointer still. Letting go warps the pointer to the point and
    /// joins it to the mouse again, which also ends the warp's pause of the mouse's events. A
    /// hold the OS refuses gives the pointer back to the window, where it was held. Whether a hold
    /// was applied, so that the title follows ([`Self::title_suffix`]).
    pub(crate) fn apply_hold(&mut self, global: impl Fn((f64, f64)) -> Option<CGPoint>) -> bool {
        let mut applied = false;
        while let Some(hold) = self.logic.hold.take() {
            applied = true;
            let window = Arc::clone(&self.window);
            let title = window.title();
            match hold {
                Hold::Raw => {
                    let held = associate_mouse(false);
                    log::debug!(
                        "window {title:?}: the pointer drives the guest's mouse (held: {held})"
                    );
                    if !held {
                        log::warn!(
                            "window {title:?}: the pointer cannot be held still, so a game's \
                             mouse stops at the image's edge"
                        );
                        self.logic.lock_refused();
                    }
                }
                Hold::Lock => {
                    // A drag gone past the image's edge: the host's cursor hides, as the guest's
                    // goes on over another display's window, which draws it.
                    let held = associate_mouse(false);
                    log::debug!(
                        "window {title:?}: the pointer goes past the image's edge (held: {held})"
                    );
                    if held {
                        self.hide_cursor(true);
                    } else {
                        log::warn!(
                            "window {title:?}: the pointer cannot be held still, so it stays at \
                             the image's edge"
                        );
                        self.logic.lock_refused();
                    }
                }
                Hold::Unlock(point) => {
                    if let Some(at) = global(point) {
                        CGWarpMouseCursorPosition(at);
                    }
                    associate_mouse(true);
                    self.hide_cursor(false);
                    log::debug!("window {title:?}: the pointer is back at {point:?}");
                }
                Hold::Free => {
                    associate_mouse(true);
                    self.hide_cursor(false);
                    log::debug!("window {title:?}: the pointer is let go where it is");
                }
            }
        }
        applied
    }

    /// Hides the host's cursor (`hide`), or shows it again where this window hid it (`unhide`):
    /// `NSCursor`'s, which count, so each hide is undone once.
    fn hide_cursor(&mut self, hide: bool) {
        if hide == self.hidden {
            return;
        }
        self.hidden = hide;
        if hide {
            NSCursor::hide();
        } else {
            NSCursor::unhide();
        }
    }

    /// The wheel or a trackpad scrolled (`scrollWheel:`): smoothly where the host's callbacks
    /// take it.
    pub(crate) fn scroll_wheel(&mut self, event: &NSEvent, cx: &ViewContext) {
        let smooth = self
            .window
            .callbacks()
            .is_some_and(|callbacks| callbacks.scroll.is_some());
        self.logic.scrolled(scroll_input(event), smooth, cx);
        self.finish();
    }

    /// `keyDown:`.
    pub(crate) fn key_down(&mut self, event: &NSEvent) {
        self.follow_keyboard();
        self.logic.key_down(key_input(event, true));
        self.finish();
    }

    /// `keyUp:`.
    pub(crate) fn key_up(&mut self, event: &NSEvent) {
        self.follow_keyboard();
        self.logic.key_up(key_input(event, true));
        self.finish();
    }

    /// `flagsChanged:`.
    pub(crate) fn flags_changed(&mut self, event: &NSEvent) {
        self.follow_keyboard();
        self.logic.flags_changed(key_input(event, false));
        self.finish();
    }

    /// The application's `sendEvent:` saw `event` while this window is key, before AppKit
    /// dispatches it: true when the input took it, and AppKit must not see it (a key with ⌘
    /// held, but for ⌃⌘F, [`toggles_full_screen`]). Every other event is AppKit's to dispatch.
    pub(crate) fn app_send_event(&mut self, event: &NSEvent, _cx: &ViewContext) -> bool {
        let kind = event_type(event);
        let down = match kind {
            NSEventType::KeyDown => true,
            NSEventType::KeyUp => false,
            _ => return false,
        };
        if !app_takes(modifier_flags(event)) || (down && toggles_full_screen(event)) {
            return false;
        }
        self.follow_keyboard();
        let taken = self.logic.app_key(down, key_input(event, true));
        self.finish();
        taken
    }

    /// The window became key: the guest's Caps Lock follows the host's, as it is now
    /// (`+[NSEvent modifierFlags]`).
    pub(crate) fn focus_gained(&mut self) {
        let flags = msg::get("modifierFlags", NSEvent::modifierFlags_class);
        self.logic.host_caps_lock(flags.0 as u64);
        self.finish();
    }

    /// The window stopped being key: every key and button held goes up, and a game's lock lets
    /// the pointer go.
    pub(crate) fn focus_lost(&mut self) {
        self.logic.focus_lost();
        self.finish();
    }

    /// The window is closing: every key and button held goes up, and a game's lock lets the
    /// pointer go.
    pub(crate) fn window_closing(&mut self) {
        self.logic.window_closing();
        self.finish();
    }

    /// What the window's title ends with: ⌃⌥⌘ while a game's lock holds the pointer
    /// ([`grab::held_suffix`]), nothing otherwise.
    pub(crate) fn title_suffix(&self) -> &'static str {
        grab::held_suffix(HostOs::MacOs, false, self.logic.game.is_on())
    }
}

#[cfg(test)]
mod tests {
    use reims_vgpu_vulkan::core::sync::Mutex;

    use objc2_app_kit::NSEventModifierFlags;
    use objc2_foundation::{NSPoint, NSString};

    use super::*;
    use crate::config::{BUTTON_LEFT, BUTTON_MIDDLE, BUTTON_RIGHT};
    use crate::game::SETTLE_NS;
    use crate::game::tests::Mouse;
    use crate::keys::{FLAG_CONTROL, FLAG_OPTION, FLAG_SHIFT};

    /// Left Shift, Control, Option and Command as `modifierFlags` carries them.
    const L_SHIFT: u64 = FLAG_SHIFT | 0x02;
    const L_CONTROL: u64 = FLAG_CONTROL | 0x01;
    const L_OPTION: u64 = FLAG_OPTION | 0x20;
    const L_COMMAND: u64 = FLAG_COMMAND | 0x08;

    /// Key codes: A, Q, the ISO section key, Fn and the left modifiers.
    const KVK_A: u16 = 0x00;
    const KVK_Q: u16 = 0x0C;
    const KVK_ISO_SECTION: u16 = 0x0A;
    const KVK_FN: u16 = 0x3F;
    const KVK_COMMAND: u16 = 0x37;
    const KVK_CONTROL: u16 = 0x3B;
    const KVK_OPTION: u16 = 0x3A;

    /// Usages: A, Q and the left modifiers.
    const A: u16 = 0x04;
    const Q: u16 = 0x14;
    const CONTROL: u16 = 0xE0;
    const SHIFT: u16 = 0xE1;
    const OPTION: u16 = 0xE2;
    const COMMAND: u16 = 0xE3;

    const MODE: (u16, u16) = (1920, 1200);
    /// The guest shown at half a point per pixel, 100 points in and 50 down.
    const IMAGE: Rect = Rect {
        x: 100.0,
        y: 50.0,
        width: 960.0,
        height: 600.0,
    };

    /// A key window's view with the pointer at `point`.
    fn at(point: (f64, f64)) -> ViewContext {
        ViewContext {
            point: Some(point),
            image: IMAGE,
            guest: Some(MODE),
            window_is_key: true,
            cursor: None,
        }
    }

    fn key(keycode: u16, flags: u64) -> KeyInput {
        KeyInput {
            keycode,
            flags,
            repeat: false,
        }
    }

    fn pointer(x: u16, y: u16, buttons: u32) -> ToHost {
        ToHost::Pointer(PointerAt {
            at: (x, y),
            mode: MODE,
            buttons,
        })
    }

    fn down(usage: u16) -> ToHost {
        ToHost::Key(KeyEvent::down(usage))
    }

    fn up(usage: u16) -> ToHost {
        ToHost::Key(KeyEvent::up(usage))
    }

    /// What the events so far sent, taken.
    fn sent(logic: &mut InputLogic) -> Vec<ToHost> {
        std::mem::take(&mut logic.out)
    }

    /// A logic whose key window took a click in the image, with nothing sent yet.
    fn clicked() -> InputLogic {
        let mut logic = InputLogic::new(false);
        logic.button_down(BUTTON_LEFT, 0, &at((500.0, 300.0)));
        logic.button_up(BUTTON_LEFT, &at((500.0, 300.0)));
        sent(&mut logic);
        logic
    }

    /// A key goes up as the usage it went down as, though the keyboard's ISO answer changed
    /// between its down and its up (another keyboard typed on meanwhile): the guest is left
    /// holding no key
    #[test]
    fn a_key_goes_up_as_it_went_down_across_a_keyboard_change() {
        let on_iso = keymap::usb_usage(KVK_ISO_SECTION, true).unwrap();
        let on_ansi = keymap::usb_usage(KVK_ISO_SECTION, false).unwrap();
        assert_ne!(on_iso, on_ansi, "the ISO answer moves the key");
        for (at_down, at_up, usage) in [(true, false, on_iso), (false, true, on_ansi)] {
            let mut logic = clicked();
            logic.iso = at_down;
            logic.key_down(key(KVK_ISO_SECTION, 0));
            logic.iso = at_up;
            logic.key_up(key(KVK_ISO_SECTION, 0));
            assert_eq!(sent(&mut logic), vec![down(usage), up(usage)]);
            logic.lift_keys();
            assert_eq!(sent(&mut logic), vec![], "a key left held");
            // A key down and up on one keyboard maps as that keyboard does.
            logic.key_down(key(KVK_ISO_SECTION, 0));
            logic.key_up(key(KVK_ISO_SECTION, 0));
            let now = keymap::usb_usage(KVK_ISO_SECTION, at_up).unwrap();
            assert_eq!(sent(&mut logic), vec![down(now), up(now)]);
        }
    }

    /// The click that makes the window key, which the view takes, is sent with its release, as any
    /// other
    #[test]
    fn the_click_that_makes_the_window_key_is_sent() {
        let mut logic = InputLogic::new(false);
        let cx = ViewContext {
            window_is_key: false,
            ..at((500.0, 300.0))
        };
        logic.button_down(BUTTON_LEFT, 0, &cx);
        logic.button_up(BUTTON_LEFT, &at((500.0, 300.0)));
        assert_eq!(
            sent(&mut logic),
            vec![pointer(800, 500, BUTTON_LEFT), pointer(800, 500, 0)]
        );
    }

    /// A click in the image is sent with its button, and its release without; a click with
    /// another button held carries both
    #[test]
    fn a_click_in_the_image_is_sent_with_its_button() {
        let mut logic = InputLogic::new(false);
        logic.button_down(BUTTON_LEFT, 0, &at((100.0, 50.0)));
        logic.button_down(BUTTON_RIGHT, 0, &at((100.5, 50.5)));
        logic.button_up(BUTTON_LEFT, &at((101.0, 51.0)));
        logic.button_up(BUTTON_RIGHT, &at((101.0, 51.0)));
        assert_eq!(
            sent(&mut logic),
            vec![
                pointer(0, 0, BUTTON_LEFT),
                pointer(1, 1, BUTTON_LEFT | BUTTON_RIGHT),
                pointer(2, 2, BUTTON_RIGHT),
                pointer(2, 2, 0),
            ]
        );
    }

    /// A click of a button past the guest tablet's five (the host's sixth on) is not sent, as on
    /// Linux; nor is its release
    #[test]
    fn a_button_past_the_fifth_starts_nothing() {
        let mut logic = InputLogic::new(false);
        let sixth = geometry::button_bit(5);
        assert_eq!(sixth, 0);
        logic.button_down(sixth, L_COMMAND, &at((500.0, 300.0)));
        logic.button_up(sixth, &at((500.0, 300.0)));
        assert_eq!(sent(&mut logic), vec![]);
        // After a click, it sends nothing either.
        let mut logic = clicked();
        logic.button_down(sixth, 0, &at((500.0, 300.0)));
        logic.button_up(sixth, &at((500.0, 300.0)));
        assert_eq!(sent(&mut logic), vec![]);
    }

    /// A click outside the image (on the bars) is not sent, nor is its release
    #[test]
    fn a_click_outside_the_image_starts_nothing() {
        let mut logic = InputLogic::new(false);
        logic.button_down(BUTTON_LEFT, 0, &at((50.0, 300.0)));
        logic.button_up(BUTTON_LEFT, &at((50.0, 300.0)));
        assert_eq!(sent(&mut logic), vec![]);
    }

    /// Before the guest has a mode, or with a mode of no pixels, the pointer sends nothing
    #[test]
    fn before_the_guest_has_a_mode_the_pointer_sends_nothing() {
        for guest in [None, Some((0, 768)), Some((1024, 0))] {
            let mut logic = InputLogic::new(false);
            let cx = ViewContext {
                guest,
                ..at((500.0, 300.0))
            };
            logic.button_down(BUTTON_LEFT, 0, &cx);
            logic.moved((0.0, 0.0), &cx);
            for smooth in [false, true] {
                logic.scrolled(
                    ScrollInput {
                        delta: (0.0, 1.0),
                        lines: (0, 1),
                        ..ScrollInput::default()
                    },
                    smooth,
                    &cx,
                );
            }
            logic.button_up(BUTTON_LEFT, &cx);
            assert_eq!(sent(&mut logic), vec![], "{guest:?}");
        }
    }

    /// A drag keeps going outside the window, held at the image's edge, and its release there
    /// ends it in the guest
    #[test]
    fn a_drag_keeps_going_outside_the_window() {
        let mut logic = clicked();
        logic.button_down(BUTTON_LEFT, 0, &at((580.0, 350.0)));
        logic.moved((0.0, 0.0), &at((5000.0, 350.0)));
        logic.moved((0.0, 0.0), &at((5000.0, -40.0)));
        logic.button_up(BUTTON_LEFT, &at((6000.0, -80.0)));
        assert_eq!(
            sent(&mut logic),
            vec![
                pointer(960, 600, BUTTON_LEFT),
                pointer(1919, 600, BUTTON_LEFT),
                pointer(1919, 0, BUTTON_LEFT),
                pointer(1919, 0, 0),
            ]
        );
    }

    /// Moves are sent where the guest pixel changes, over the image alone: over the bars only in
    /// a drag, held at the edge
    #[test]
    fn moves_are_sent_where_the_guest_pixel_changes() {
        let mut logic = InputLogic::new(false);
        logic.moved((0.0, 0.0), &at((580.0, 350.0)));
        logic.moved((0.0, 0.0), &at((580.2, 350.2)));
        logic.moved((0.0, 0.0), &at((580.5, 350.0)));
        logic.moved((0.0, 0.0), &at((20.0, 350.0)));
        assert_eq!(
            sent(&mut logic),
            vec![pointer(960, 600, 0), pointer(961, 600, 0)]
        );
    }

    /// Scrolling over the image sends its notches after the pointer's position; outside it,
    /// nothing
    #[test]
    fn scrolling_over_the_image_sends_notches() {
        let wheel = ScrollInput {
            lines: (0, 2),
            ..ScrollInput::default()
        };
        let mut logic = InputLogic::new(false);
        logic.scrolled(wheel, false, &at((580.0, 350.0)));
        logic.scrolled(wheel, false, &at((580.0, 350.0)));
        logic.scrolled(wheel, false, &at((20.0, 350.0)));
        logic.scrolled(ScrollInput::default(), false, &at((600.0, 350.0)));
        assert_eq!(
            sent(&mut logic),
            vec![
                pointer(960, 600, 0),
                ToHost::Wheel { dy: 2, dx: 0 },
                ToHost::Wheel { dy: 2, dx: 0 },
            ]
        );
    }

    /// A gesture begins at its phase's Began or its momentum's
    #[test]
    fn a_gesture_begins_at_either_phase() {
        let input = |phase, momentum| ScrollInput {
            phase: scroll_phase(phase),
            momentum: momentum_phase(momentum),
            ..ScrollInput::default()
        };
        assert!(input(NSEventPhase::Began, NSEventPhase::None).began());
        assert!(input(NSEventPhase::None, NSEventPhase::Began).began());
        assert!(!input(NSEventPhase::Changed, NSEventPhase::None).began());
        assert!(!input(NSEventPhase::None, NSEventPhase::Changed).began());
    }

    /// AppKit's phases are the guest's: Stationary is Changed, and a cancelled momentum Ended
    #[test]
    fn appkit_phases_are_the_guests() {
        use MomentumPhase as M;
        use NSEventPhase as N;
        use ScrollPhase as P;
        let phases = [
            (N::None, P::None, M::None),
            (N::MayBegin, P::MayBegin, M::None),
            (N::Began, P::Began, M::Began),
            (N::Changed, P::Changed, M::Changed),
            (N::Stationary, P::Changed, M::Changed),
            (N::Ended, P::Ended, M::Ended),
            (N::Cancelled, P::Cancelled, M::Ended),
        ];
        for (appkit, phase, momentum) in phases {
            assert_eq!(scroll_phase(appkit), phase, "{appkit:?}");
            assert_eq!(momentum_phase(appkit), momentum, "{appkit:?}");
        }
    }

    /// A precise scroll event, `dy` points down as AppKit reports it (natural scrolling off),
    /// with its phases
    fn swipe(dy: f64, phase: ScrollPhase, momentum: MomentumPhase) -> ScrollInput {
        ScrollInput {
            precise: true,
            delta: (0.0, dy),
            phase,
            momentum,
            ..ScrollInput::default()
        }
    }

    /// Where the guest's own devices take scrolling, each event goes to them and the host hears
    /// none of it, after the pointer's position, with the host's smooth scrolling and without: a
    /// notched wheel's as its notches, which glide, a precise device's with its points and its
    /// phases, the momentum after a gesture (a Mac's coasting) included, up and left in the
    /// device's own direction
    #[test]
    fn the_guest_s_own_devices_take_scrolling_where_they_scroll() {
        use MomentumPhase as M;
        use ScrollPhase as P;
        let wheel = ScrollInput {
            lines: (-1, 2),
            ..ScrollInput::default()
        };
        for smooth in [false, true] {
            let mouse = Arc::new(Mouse::scrolling());
            let mut logic = InputLogic::new(false);
            logic.motion = Some(Arc::clone(&mouse) as Arc<dyn PointerMotion>);
            let over = at((580.0, 350.0));
            logic.scrolled(wheel, smooth, &over);
            logic.scrolled(swipe(6.0, P::Began, M::None), smooth, &over);
            logic.scrolled(swipe(0.0, P::Ended, M::None), smooth, &over);
            logic.scrolled(swipe(-2.5, P::None, M::Began), smooth, &over);
            assert_eq!(
                sent(&mut logic),
                vec![pointer(960, 600, 0)],
                "smooth {smooth}"
            );
            let fine = |up, phase, momentum| GuestScroll {
                delta: (up, 0),
                precise: true,
                glide: false,
                phase,
                momentum,
                coast: false,
            };
            let turned = GuestScroll {
                delta: (2, -1),
                glide: true,
                ..GuestScroll::default()
            };
            assert_eq!(
                mouse.take_scrolled(),
                vec![
                    turned,
                    fine(1536, P::Began, M::None),
                    fine(0, P::Ended, M::None),
                    fine(-640, P::None, M::Began),
                ],
                "smooth {smooth}"
            );
        }
    }

    /// Smooth scrolling sends each event of a gesture begun over the image with its phases,
    /// after the pointer's position, to the gesture's end wherever the pointer goes
    #[test]
    fn smooth_scrolling_sends_the_gesture_to_its_end() {
        use MomentumPhase as M;
        use ScrollPhase as P;
        let mut logic = InputLogic::new(false);
        let over = at((580.0, 350.0));
        let off = at((20.0, 350.0));
        logic.scrolled(swipe(0.0, P::MayBegin, M::None), true, &over);
        logic.scrolled(swipe(6.0, P::Began, M::None), true, &over);
        logic.scrolled(swipe(2.5, P::Changed, M::None), true, &off);
        logic.scrolled(swipe(0.0, P::Ended, M::None), true, &off);
        logic.scrolled(swipe(4.0, P::None, M::Began), true, &off);
        logic.scrolled(swipe(0.0, P::None, M::Ended), true, &over);
        let scroll = |dy, phase, momentum, notches| {
            ToHost::Scroll(ScrollEvent {
                dy,
                dx: 0,
                phase,
                momentum,
                notches: (notches, 0),
            })
        };
        assert_eq!(
            sent(&mut logic),
            vec![
                pointer(960, 600, 0),
                scroll(0, P::MayBegin, M::None, 0),
                scroll(1536, P::Began, M::None, 0),
                scroll(640, P::Changed, M::None, 0),
                scroll(0, P::Ended, M::None, 0),
                scroll(1024, P::None, M::Began, 0),
                scroll(0, P::None, M::Ended, 0),
            ]
        );
        // Its notches count as the wheel's do: one per 40 points, afresh at each Began.
        for (dy, phase) in [(30.0, P::Began), (30.0, P::Changed), (90.0, P::Changed)] {
            logic.scrolled(swipe(dy, phase, M::None), true, &over);
        }
        logic.scrolled(swipe(0.0, P::Ended, M::None), true, &over);
        assert_eq!(
            sent(&mut logic),
            vec![
                scroll(7680, P::Began, M::None, 0),
                scroll(7680, P::Changed, M::None, 1),
                scroll(23040, P::Changed, M::None, 2),
                scroll(0, P::Ended, M::None, 0),
            ]
        );
        // A gesture begun off the image is not sent, wherever it goes; a wheel's lines over the
        // image are, at 10 points each, and one of no distance is not.
        logic.scrolled(swipe(0.0, P::MayBegin, M::None), true, &off);
        logic.scrolled(swipe(6.0, P::Began, M::None), true, &off);
        logic.scrolled(swipe(2.0, P::Changed, M::None), true, &over);
        logic.scrolled(swipe(0.0, P::Ended, M::None), true, &over);
        let wheel = ScrollInput {
            delta: (0.0, 1.5),
            lines: (0, 1),
            ..ScrollInput::default()
        };
        logic.scrolled(wheel, true, &over);
        logic.scrolled(ScrollInput::default(), true, &over);
        logic.scrolled(wheel, true, &off);
        assert_eq!(sent(&mut logic), vec![scroll(3840, P::None, M::None, 1)]);
    }

    /// The host's repeats are dropped at the view: a held key is one down
    #[test]
    fn host_repeats_are_dropped_at_the_view() {
        let mut logic = InputLogic::new(false);
        logic.key_down(key(KVK_A, 0));
        for _ in 0..3 {
            logic.key_down(KeyInput {
                repeat: true,
                ..key(KVK_A, 0)
            });
        }
        logic.key_up(key(KVK_A, 0));
        assert_eq!(sent(&mut logic), vec![down(A), up(A)]);
    }

    /// Keys with no usage (Fn) are dropped
    #[test]
    fn unmapped_keys_are_dropped() {
        let mut logic = InputLogic::new(false);
        logic.key_down(key(KVK_FN, 0));
        logic.key_up(key(KVK_FN, 0));
        assert_eq!(sent(&mut logic), vec![]);
    }

    /// A modifier the window did not see go down reaches the guest before the key it came with
    #[test]
    fn a_missed_modifier_is_made_good_before_the_key() {
        let mut logic = InputLogic::new(false);
        logic.key_down(key(KVK_A, L_SHIFT));
        logic.key_up(key(KVK_A, 0));
        assert_eq!(
            sent(&mut logic),
            vec![down(SHIFT), down(A), up(SHIFT), up(A)]
        );
    }

    /// A modifier held down before the window was key reaches the guest before the click it
    /// came with, the click that makes the window key among them; a click not sent brings nothing
    #[test]
    fn a_missed_modifier_is_made_good_before_the_click() {
        let mut logic = InputLogic::new(false);
        logic.button_down(BUTTON_LEFT, L_COMMAND, &at((50.0, 50.0)));
        assert_eq!(sent(&mut logic), vec![], "on the bars");
        let cx = ViewContext {
            window_is_key: false,
            ..at((100.0, 50.0))
        };
        logic.button_down(BUTTON_LEFT, L_COMMAND, &cx);
        assert_eq!(
            sent(&mut logic),
            vec![down(COMMAND), pointer(0, 0, BUTTON_LEFT)]
        );
    }

    /// A ⌘ key-down is taken from AppKit before the menu sees it, and reaches the guest, ⌘Q among
    /// them: the menu is the pointer's
    #[test]
    fn command_keys_reach_the_guest_not_the_menu() {
        let mut logic = InputLogic::new(false);
        logic.flags_changed(key(KVK_COMMAND, L_COMMAND));
        assert!(logic.app_key(true, key(KVK_Q, L_COMMAND)));
        // Its repeats are taken too, and dropped.
        assert!(logic.app_key(
            true,
            KeyInput {
                repeat: true,
                ..key(KVK_Q, L_COMMAND)
            }
        ));
        assert!(logic.app_key(false, key(KVK_Q, L_COMMAND)));
        // A key without ⌘ is AppKit's to hand the view.
        assert!(!logic.app_key(true, key(KVK_A, 0)));
        assert!(!logic.app_key(false, key(KVK_A, 0)));
        assert_eq!(sent(&mut logic), vec![down(COMMAND), down(Q), up(Q)]);
    }

    /// ⌃⌘F goes on to AppKit, whose menu toggles full screen, in whatever layout it is typed; with
    /// another modifier, and as every other ⌘ key, it is the guest's
    #[test]
    fn control_command_f_is_the_window_s() {
        const KVK_F: u16 = 0x03;
        let event = |down: bool, flags: u64, typed: &str, own: &str| {
            let kind = if down {
                NSEventType::KeyDown
            } else {
                NSEventType::KeyUp
            };
            NSEvent::keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode(
                kind,
                NSPoint::new(0.0, 0.0),
                NSEventModifierFlags(flags as usize),
                0.0,
                0,
                None,
                &NSString::from_str(typed),
                &NSString::from_str(own),
                false,
                KVK_F,
            )
            .unwrap()
        };
        let window = Window::new(crate::config::WindowConfig::default(), 0, "keys".to_owned());
        let mut input = InputState::new(window);
        let cx = at((500.0, 300.0));
        let both = L_COMMAND | L_CONTROL;
        for (flags, typed, own) in [
            (both, "\u{6}", "f"),
            (both | FLAG_CAPS_LOCK, "\u{6}", "F"),
            (both, "\u{6}", "\u{430}"),
        ] {
            assert!(!input.app_send_event(&event(true, flags, typed, own), &cx));
        }
        // Its up is taken, and sends the guest nothing, as its down did not.
        assert!(input.app_send_event(&event(false, both, "\u{6}", "f"), &cx));
        for (flags, typed, own) in [
            (L_COMMAND, "f", "f"),
            (both | L_SHIFT, "\u{6}", "F"),
            (both | L_OPTION, "\u{6}", "f"),
            (both, "\u{11}", "q"),
        ] {
            assert!(input.app_send_event(&event(true, flags, typed, own), &cx));
        }
    }

    /// Caps Lock pressed in another of the host's windows reaches the guest as the window becomes
    /// key again, or before its next key or modifier; one pressed in the window goes as it is
    /// pressed, and once
    #[test]
    fn caps_lock_pressed_elsewhere_reaches_the_guest_with_the_keyboard() {
        let caps_lock = [down(0x39), up(0x39)];
        let mut logic = InputLogic::new(false);
        logic.host_caps_lock(FLAG_CAPS_LOCK);
        assert_eq!(sent(&mut logic), caps_lock);
        logic.host_caps_lock(FLAG_CAPS_LOCK);
        logic.key_down(key(KVK_A, FLAG_CAPS_LOCK));
        logic.key_up(key(KVK_A, FLAG_CAPS_LOCK));
        assert_eq!(sent(&mut logic), [down(A), up(A)]);
        logic.flags_changed(key(KVK_CAPS_LOCK, 0));
        assert_eq!(sent(&mut logic), caps_lock);
        logic.key_down(key(KVK_A, 0));
        assert_eq!(
            sent(&mut logic),
            [down(A)],
            "the guest's is off, as the host's"
        );
        logic.focus_lost();
        sent(&mut logic);
        // Another window's now: on, seen at the first key.
        logic.key_down(key(KVK_Q, FLAG_CAPS_LOCK));
        assert_eq!(sent(&mut logic), [caps_lock[0], caps_lock[1], down(Q)]);
    }

    /// The pointer is sent over the image alone, and outside it only in a drag; ⌃⌥⌘ with no game's
    /// lock lets go of nothing, its keys the guest's
    #[test]
    fn the_pointer_is_sent_over_the_image_alone_and_the_chord_alone_lets_go_of_nothing() {
        let mut logic = InputLogic::new(false);
        logic.moved((0.0, 0.0), &at((580.0, 350.0)));
        logic.moved((0.0, 0.0), &at((20.0, 350.0)));
        logic.button_down(BUTTON_LEFT, 0, &at((580.0, 350.0)));
        logic.moved((0.0, 0.0), &at((20.0, 350.0)));
        logic.button_up(BUTTON_LEFT, &at((20.0, 350.0)));
        logic.moved((0.0, 0.0), &at((10.0, 350.0)));
        assert_eq!(
            sent(&mut logic),
            vec![
                pointer(960, 600, 0),
                pointer(960, 600, BUTTON_LEFT),
                pointer(0, 600, BUTTON_LEFT),
                pointer(0, 600, 0),
            ]
        );
        logic.flags_changed(key(KVK_COMMAND, L_COMMAND));
        logic.flags_changed(key(KVK_CONTROL, L_COMMAND | L_CONTROL));
        logic.flags_changed(key(KVK_OPTION, L_COMMAND | L_CONTROL | L_OPTION));
        assert_eq!(
            sent(&mut logic),
            vec![down(COMMAND), down(CONTROL), down(OPTION)]
        );
        assert_eq!(logic.hold, None);
    }

    /// A key-up under ⌘, which AppKit never hands the view, is taken and reaches the guest
    #[test]
    fn key_ups_under_command_reach_the_guest() {
        assert!(app_takes(L_COMMAND));
        assert!(app_takes(L_COMMAND | L_SHIFT));
        assert!(!app_takes(L_SHIFT));
        assert!(!app_takes(0));
        let mut logic = InputLogic::new(false);
        logic.key_down(key(KVK_A, 0));
        logic.flags_changed(key(KVK_COMMAND, L_COMMAND));
        assert!(logic.app_key(false, key(KVK_A, L_COMMAND)));
        // The up of a key the menu had is taken, and sends nothing.
        assert!(logic.app_key(false, key(KVK_Q, L_COMMAND)));
        assert_eq!(sent(&mut logic), vec![down(A), down(COMMAND), up(A)]);
    }

    /// ⌃⌥⌘ while a game's lock holds lifts every key held and ends the lock; the modifiers still
    /// held are the guest's again at their next change, and with no lock the chord is only
    /// modifiers
    #[test]
    fn the_release_chord_lifts_every_key_and_ends_a_game_s_lock() {
        let mouse = Arc::new(Mouse::default());
        let mut logic = in_game(&mouse);
        logic.key_down(key(KVK_A, 0));
        logic.flags_changed(key(KVK_CONTROL, L_CONTROL));
        logic.flags_changed(key(KVK_OPTION, L_CONTROL | L_OPTION));
        assert_eq!(sent(&mut logic), vec![down(A), down(CONTROL), down(OPTION)]);
        logic.flags_changed(key(KVK_COMMAND, L_CONTROL | L_OPTION | L_COMMAND));
        assert_eq!(logic.hold.take(), Some(Hold::Unlock((600.0, 350.0))));
        assert!(!logic.game.is_on());
        assert_eq!(
            sent(&mut logic),
            vec![down(COMMAND), up(COMMAND), up(OPTION), up(CONTROL), up(A)]
        );
        logic.flags_changed(key(KVK_COMMAND, L_CONTROL | L_OPTION));
        logic.flags_changed(key(KVK_COMMAND, L_CONTROL | L_OPTION | L_COMMAND));
        assert_eq!(logic.hold.take(), None);
        assert_eq!(
            sent(&mut logic),
            vec![down(CONTROL), down(OPTION), down(COMMAND)]
        );
    }

    /// Losing the keyboard lifts every key and button held
    #[test]
    fn losing_focus_lifts_every_key_and_button() {
        let mut logic = clicked();
        logic.button_down(BUTTON_LEFT, 0, &at((100.0, 50.0)));
        logic.flags_changed(key(KVK_CONTROL, L_CONTROL));
        logic.key_down(key(KVK_A, L_CONTROL));
        sent(&mut logic);
        logic.focus_lost();
        assert_eq!(sent(&mut logic), vec![up(A), up(CONTROL), pointer(0, 0, 0)]);
        // The button's release that follows sends nothing, nor does a second loss.
        logic.button_up(BUTTON_LEFT, &at((100.0, 50.0)));
        logic.focus_lost();
        assert_eq!(sent(&mut logic), vec![]);
    }

    /// Closing lifts every key and button held
    #[test]
    fn closing_lifts_every_key() {
        let mut logic = clicked();
        logic.button_down(BUTTON_RIGHT, 0, &at((100.0, 50.0)));
        logic.key_down(key(KVK_A, 0));
        sent(&mut logic);
        logic.window_closing();
        assert_eq!(sent(&mut logic), vec![up(A), pointer(0, 0, 0)]);
    }

    /// A close the person cancels at the question leaves nothing held: the key and the button let
    /// go while the question was up send nothing more, a key reaches the guest, and a click in the
    /// image is sent
    #[test]
    fn a_cancelled_close_leaves_nothing_held_and_the_input_goes_on() {
        let mut logic = clicked();
        logic.button_down(BUTTON_RIGHT, 0, &at((100.0, 50.0)));
        logic.key_down(key(KVK_A, 0));
        sent(&mut logic);
        logic.window_closing();
        assert_eq!(sent(&mut logic), vec![up(A), pointer(0, 0, 0)]);
        logic.key_up(key(KVK_A, 0));
        logic.button_up(BUTTON_RIGHT, &at((100.0, 50.0)));
        assert_eq!(sent(&mut logic), vec![]);
        logic.key_down(key(KVK_Q, 0));
        logic.key_up(key(KVK_Q, 0));
        assert_eq!(sent(&mut logic), vec![down(Q), up(Q)]);
        logic.button_down(BUTTON_LEFT, 0, &at((500.0, 300.0)));
        assert_eq!(sent(&mut logic), vec![pointer(800, 500, BUTTON_LEFT)]);
    }

    /// A logic whose key window took a click, driving `mouse` once the guest hides its cursor.
    fn clicked_with(mouse: &Arc<Mouse>) -> InputLogic {
        let mut logic = clicked();
        logic.motion = Some(Arc::clone(mouse) as Arc<dyn PointerMotion>);
        logic
    }

    /// [`clicked_with`], the pointer held at (600, 350) driving `mouse`, nothing sent yet.
    fn in_game(mouse: &Arc<Mouse>) -> InputLogic {
        let mut logic = clicked_with(mouse);
        mouse.hide_for(0);
        logic.moved((1.0, 0.0), &at((599.0, 350.0)));
        mouse.hide_for(SETTLE_NS);
        logic.moved((1.0, 0.0), &at((600.0, 350.0)));
        assert_eq!(logic.hold.take(), Some(Hold::Raw));
        sent(&mut logic);
        logic
    }

    /// Outside a game the tablet hears exactly what it hears with no guest's mouse, and the
    /// guest's mouse nothing: in a key window while the guest shows its cursor, or hides it for
    /// less than the settle past the hide's first move, however long the hide; in a window that
    /// is not key, or over the bars, however long it hides it
    #[test]
    fn the_tablet_s_events_are_unchanged_outside_a_game() {
        let desk_work = |logic: &mut InputLogic| {
            logic.moved((3.0, 0.0), &at((580.0, 350.0)));
            logic.button_down(BUTTON_RIGHT, 0, &at((600.0, 350.0)));
            logic.moved((3.0, 0.0), &at((5000.0, 350.0)));
            logic.button_up(BUTTON_RIGHT, &at((5000.0, 350.0)));
            logic.scrolled(
                ScrollInput {
                    lines: (0, 2),
                    ..ScrollInput::default()
                },
                false,
                &at((580.0, 350.0)),
            );
            sent(logic)
        };
        let plain = desk_work(&mut clicked());
        assert!(!plain.is_empty());
        for hidden in [None, Some(SETTLE_NS - 1), Some(20 * SETTLE_NS)] {
            let mouse = Arc::new(Mouse::default());
            *mouse.hidden.lock() = hidden;
            let mut logic = clicked_with(&mouse);
            assert_eq!(desk_work(&mut logic), plain, "hidden for {hidden:?}");
            assert_eq!(logic.hold, None);
            assert_eq!(mouse.take(), vec![]);
        }
        let mouse = Arc::new(Mouse::default());
        let mut logic = clicked_with(&mouse);
        for (n, x) in [(0, 580.0), (2, 640.0), (40, 600.0)] {
            mouse.hide_for(n * SETTLE_NS);
            let not_key = ViewContext {
                window_is_key: false,
                ..at((x, 350.0))
            };
            logic.moved((1.0, 0.0), &not_key);
        }
        assert_eq!(logic.hold, None, "not key");
        assert_eq!(
            sent(&mut logic),
            vec![
                pointer(960, 600, 0),
                pointer(1080, 600, 0),
                pointer(1000, 600, 0)
            ]
        );
        for (n, x) in [(41, 50.0), (80, 40.0)] {
            mouse.hide_for(n * SETTLE_NS);
            logic.moved((1.0, 0.0), &at((x, 350.0)));
        }
        assert_eq!(logic.hold, None, "over the bars");
        assert_eq!(sent(&mut logic), vec![]);
        assert_eq!(mouse.take(), vec![]);
    }

    /// With the window key and the pointer over the image, once the guest's hide of its cursor
    /// has outlived the hide's first move, which the tablet takes, by the settle, the pointer is
    /// held still and its unaccelerated motion,
    /// by whole counts, and a mouse wheel's notches drive the guest's mouse; the tablet hears
    /// nothing. Once the guest shows its cursor, the pointer is the window's again, let go over
    /// the guest's cursor, else where it was held
    #[test]
    fn a_hidden_cursor_s_motion_drives_the_guest_s_mouse_until_it_shows() {
        let mouse = Arc::new(Mouse::default());
        let mut logic = clicked_with(&mouse);
        mouse.hide_for(0);
        logic.moved((1.0, 0.0), &at((999.0, 350.0)));
        assert_eq!(logic.hold.take(), None, "the hide's first move");
        assert_eq!(
            sent(&mut logic),
            vec![pointer(1798, 600, 0)],
            "the tablet's"
        );
        mouse.hide_for(SETTLE_NS);
        logic.moved((1.0, 0.0), &at((1000.0, 350.0)));
        assert_eq!(logic.hold.take(), Some(Hold::Raw));
        logic.moved((700.0, 0.0), &at((1000.0, 350.0)));
        logic.moved((0.5, -3.5), &at((1000.0, 350.0)));
        logic.moved((0.5, 0.5), &at((1000.0, 350.0)));
        logic.scrolled(
            ScrollInput {
                lines: (0, -1),
                ..ScrollInput::default()
            },
            false,
            &at((1000.0, 350.0)),
        );
        assert_eq!(
            mouse.take(),
            vec![
                ((700, 0), 0, 0),
                ((0, -3), 0, 0),
                ((1, 0), 0, 0),
                ((0, 0), -1, 0)
            ]
        );
        assert_eq!(sent(&mut logic), vec![], "the tablet hears nothing");
        mouse.show();
        logic.cursor_changed(&ViewContext {
            cursor: Some((100, 60)),
            ..at((1000.0, 350.0))
        });
        assert_eq!(logic.hold.take(), Some(Hold::Unlock((150.25, 80.25))));
        logic.moved((0.0, 0.0), &at((150.25, 80.25)));
        assert_eq!(sent(&mut logic), vec![pointer(100, 60, 0)]);
        mouse.hide_for(0);
        logic.moved((1.0, 0.0), &at((151.0, 80.0)));
        assert_eq!(
            sent(&mut logic),
            vec![pointer(102, 60, 0)],
            "the next hide's first move"
        );
        mouse.hide_for(SETTLE_NS);
        logic.moved((1.0, 0.0), &at((150.0, 80.0)));
        assert_eq!(logic.hold.take(), Some(Hold::Raw));
        mouse.show();
        logic.moved((2.0, 0.0), &at((150.0, 80.0)));
        assert_eq!(mouse.take(), vec![((2, 0), 0, 0)]);
        assert_eq!(logic.hold.take(), Some(Hold::Unlock((150.0, 80.0))));
    }

    /// A button comes up by the route it went down by, held across either switch
    #[test]
    fn a_button_held_across_the_switch_comes_up_by_its_own_route() {
        let mouse = Arc::new(Mouse::default());
        let mut logic = clicked_with(&mouse);
        logic.button_down(BUTTON_RIGHT, 0, &at((600.0, 350.0)));
        assert_eq!(sent(&mut logic), vec![pointer(1000, 600, BUTTON_RIGHT)]);
        mouse.hide_for(0);
        logic.moved((1.0, 0.0), &at((601.0, 350.0)));
        assert_eq!(
            sent(&mut logic),
            vec![pointer(1002, 600, BUTTON_RIGHT)],
            "the hide's first move, the tablet's drag"
        );
        mouse.hide_for(SETTLE_NS);
        logic.moved((1.0, 0.0), &at((600.0, 350.0)));
        assert_eq!(logic.hold.take(), Some(Hold::Raw));
        logic.button_down(BUTTON_LEFT, 0, &at((600.0, 350.0)));
        logic.button_up(BUTTON_RIGHT, &at((600.0, 350.0)));
        assert_eq!(mouse.take(), vec![((0, 0), 0, BUTTON_LEFT)]);
        assert_eq!(
            sent(&mut logic),
            vec![pointer(1002, 600, 0)],
            "the tablet's comes up where it last was"
        );
        mouse.show();
        logic.cursor_changed(&at((600.0, 350.0)));
        assert_eq!(logic.hold.take(), Some(Hold::Unlock((600.0, 350.0))));
        logic.button_up(BUTTON_LEFT, &at((600.0, 350.0)));
        assert_eq!(mouse.take(), vec![((0, 0), 0, 0)]);
        assert_eq!(sent(&mut logic), vec![]);
    }

    /// The release chord, losing the keyboard and closing give the window back the pointer driving
    /// the guest's mouse where it was held, a button held through the mouse lifted on the
    /// keyboard's loss and the close; a hold the OS refuses gives it back too, and is not tried
    /// again until the window has lost the keyboard
    #[test]
    fn letting_go_of_a_game_gives_the_pointer_back_where_it_was_held() {
        let mouse = Arc::new(Mouse::default());
        let in_game = || {
            let mut logic = clicked_with(&mouse);
            mouse.hide_for(0);
            logic.moved((1.0, 0.0), &at((599.0, 350.0)));
            mouse.hide_for(SETTLE_NS);
            logic.moved((1.0, 0.0), &at((600.0, 350.0)));
            assert_eq!(logic.hold.take(), Some(Hold::Raw));
            assert_eq!(
                sent(&mut logic),
                vec![pointer(998, 600, 0)],
                "the hide's first move"
            );
            logic
        };
        let mut logic = in_game();
        logic.flags_changed(key(KVK_CONTROL, L_CONTROL));
        logic.flags_changed(key(KVK_OPTION, L_CONTROL | L_OPTION));
        logic.flags_changed(key(KVK_COMMAND, L_CONTROL | L_OPTION | L_COMMAND));
        assert!(!logic.game.is_on());
        assert_eq!(logic.hold.take(), Some(Hold::Unlock((600.0, 350.0))));

        let mut logic = in_game();
        logic.button_down(BUTTON_LEFT, 0, &at((600.0, 350.0)));
        mouse.take();
        logic.focus_lost();
        assert_eq!(mouse.take(), vec![((0, 0), 0, 0)]);
        assert_eq!(logic.hold.take(), Some(Hold::Unlock((600.0, 350.0))));

        let mut logic = in_game();
        logic.button_down(BUTTON_MIDDLE, 0, &at((600.0, 350.0)));
        mouse.take();
        logic.window_closing();
        assert_eq!(mouse.take(), vec![((0, 0), 0, 0)]);
        assert_eq!(logic.hold.take(), Some(Hold::Unlock((600.0, 350.0))));

        let mut logic = in_game();
        logic.lock_refused();
        assert_eq!(logic.hold.take(), Some(Hold::Unlock((600.0, 350.0))));
        logic.moved((1.0, 0.0), &at((602.0, 350.0)));
        assert_eq!(logic.hold.take(), None, "not tried again while key");
        assert_eq!(sent(&mut logic), vec![pointer(1004, 600, 0)]);
        logic.focus_lost();
        logic.moved((1.0, 0.0), &at((604.0, 350.0)));
        assert_eq!(
            logic.hold.take(),
            None,
            "the first move with the keyboard again"
        );
        mouse.hide_for(2 * SETTLE_NS);
        logic.moved((1.0, 0.0), &at((606.0, 350.0)));
        assert_eq!(
            logic.hold.take(),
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
        let mut logic = clicked_with(&mouse);
        for (typed, x, pixel) in [(2, 600.0, 1000), (9, 700.0, 1200)] {
            mouse.hide_for(typed * 1_000_000_000);
            logic.moved((1.0, 0.0), &at((x, 350.0)));
            // The guest shows its cursor at that move.
            mouse.show();
            logic.cursor_changed(&at((x, 350.0)));
            logic.moved((1.0, 0.0), &at((x + 1.0, 350.0)));
            assert_eq!(logic.hold.take(), None, "typed for {typed} s");
            assert_eq!(
                sent(&mut logic),
                vec![pointer(pixel, 600, 0), pointer(pixel + 2, 600, 0)],
                "every move the tablet's"
            );
        }
        assert_eq!(mouse.take(), vec![]);
    }

    /// The release chord while the pointer drives the guest's mouse leaves the rest of that hide
    /// to the tablet, as a recorded or shared screen keeps the cursor hidden: with the keyboard
    /// again, every move is the tablet's however long the hide, until the guest shows its cursor,
    /// and the next hide is a game's again. Losing the keyboard instead leaves the hide a game's:
    /// with the keyboard again, it switches as before
    #[test]
    fn the_release_chord_leaves_the_rest_of_that_hide_to_the_tablet() {
        let mouse = Arc::new(Mouse::default());
        let mut logic = in_game(&mouse);
        logic.flags_changed(key(KVK_CONTROL, L_CONTROL));
        logic.flags_changed(key(KVK_OPTION, L_CONTROL | L_OPTION));
        logic.flags_changed(key(KVK_COMMAND, L_CONTROL | L_OPTION | L_COMMAND));
        assert_eq!(logic.hold.take(), Some(Hold::Unlock((600.0, 350.0))));
        logic.focus_lost();
        sent(&mut logic);
        for (n, x) in [(3, 595.0), (20, 610.0), (200, 625.0)] {
            mouse.hide_for(n * SETTLE_NS);
            logic.moved((1.0, 0.0), &at((x, 350.0)));
        }
        assert_eq!(logic.hold.take(), None, "the same hide");
        assert_eq!(
            sent(&mut logic),
            vec![
                pointer(990, 600, 0),
                pointer(1020, 600, 0),
                pointer(1050, 600, 0),
            ],
            "every move the tablet's"
        );
        mouse.show();
        logic.cursor_changed(&at((625.0, 350.0)));
        mouse.hide_for(0);
        logic.moved((1.0, 0.0), &at((640.0, 350.0)));
        mouse.hide_for(SETTLE_NS);
        logic.moved((1.0, 0.0), &at((655.0, 350.0)));
        assert_eq!(logic.hold.take(), Some(Hold::Raw), "the next hide");

        let mut logic = in_game(&mouse);
        logic.focus_lost();
        assert_eq!(logic.hold.take(), Some(Hold::Unlock((600.0, 350.0))));
        mouse.hide_for(3 * SETTLE_NS);
        logic.moved((1.0, 0.0), &at((595.0, 350.0)));
        assert_eq!(
            logic.hold.take(),
            None,
            "the first move with the keyboard again"
        );
        mouse.hide_for(4 * SETTLE_NS);
        logic.moved((1.0, 0.0), &at((610.0, 350.0)));
        assert_eq!(
            logic.hold.take(),
            Some(Hold::Raw),
            "the keyboard lost leaves the hide a game's"
        );
        assert_eq!(mouse.take(), vec![]);
    }

    /// The window's end, while the host's callback for the first key-up of a lift runs, drops
    /// the other key-ups: no callback of the host's starts after the end has returned
    #[test]
    fn no_callback_starts_after_the_window_s_end() {
        let ups = Arc::new(Mutex::new(Vec::new()));
        let this: Arc<Mutex<Option<std::sync::Weak<Window>>>> = Arc::default();
        let (seen, ends) = (Arc::clone(&ups), Arc::clone(&this));
        let config = crate::config::WindowConfig {
            callbacks: WindowCallbacks {
                key: Some(Arc::new(move |usage, down| {
                    seen.lock().push((usage, down));
                    // The display's release, on another thread, returns meanwhile.
                    if let Some(window) = ends.lock().as_ref().and_then(std::sync::Weak::upgrade) {
                        window.close();
                    }
                })),
                ..WindowCallbacks::default()
            },
            ..crate::config::WindowConfig::default()
        };
        let window = Window::new(config, 0, "input".to_owned());
        *this.lock() = Some(Arc::downgrade(&window));
        let mut input = InputState::new(Arc::clone(&window));
        input.logic.key_down(key(KVK_A, 0));
        input.logic.key_down(key(KVK_Q, 0));
        sent(&mut input.logic);
        input.focus_lost();
        assert!(window.is_closed());
        assert_eq!(*ups.lock(), [(Q, false)]);
        // After the end, nothing is sent.
        input.logic.key_down(key(KVK_A, 0));
        input.focus_lost();
        assert_eq!(*ups.lock(), [(Q, false)]);
    }

    /// Each event goes to its callback, and a callback the host did not give takes nothing
    #[test]
    fn each_event_goes_to_its_callback() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let (p, w, k) = (Arc::clone(&log), Arc::clone(&log), Arc::clone(&log));
        let s = Arc::clone(&log);
        let callbacks = WindowCallbacks {
            pointer: Some(Arc::new(move |x, y, width, height, buttons| {
                p.lock()
                    .push(format!("pointer {x} {y} {width} {height} {buttons}"));
            })),
            wheel: Some(Arc::new(move |dy, dx| {
                w.lock().push(format!("wheel {dy} {dx}"))
            })),
            key: Some(Arc::new(move |usage, down| {
                k.lock().push(format!("key {usage:#x} {down}"));
            })),
            close: None,
            scroll: Some(Arc::new(move |e: ScrollEvent| {
                s.lock().push(format!(
                    "scroll {} {} {:?} {:?} {:?}",
                    e.dy, e.dx, e.phase, e.momentum, e.notches
                ));
            })),
            beyond: None,
            motion: None,
        };
        call_host(&callbacks, pointer(3, 4, BUTTON_RIGHT));
        call_host(&callbacks, ToHost::Wheel { dy: -1, dx: 2 });
        call_host(
            &callbacks,
            ToHost::Scroll(ScrollEvent {
                dy: 256,
                dx: -3,
                phase: ScrollPhase::Changed,
                momentum: MomentumPhase::None,
                notches: (1, 0),
            }),
        );
        call_host(&callbacks, down(A));
        call_host(&WindowCallbacks::default(), up(A));
        assert_eq!(
            *log.lock(),
            vec![
                "pointer 3 4 1920 1200 2",
                "wheel -1 2",
                "scroll 256 -3 Changed None (1, 0)",
                "key 0x4 true"
            ]
        );
    }

    /// A guest desktop of two displays in `MODE`, display 1 right of the window's display 0,
    /// recording what it is told and moving a point across both in that mode's pixels.
    #[derive(Default)]
    struct RightOfIt {
        at: Mutex<Option<(f64, f64)>>,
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
            if x < MODE.0 {
                self.told.lock().push(format!("0 {x},{y} {buttons}"));
                crate::config::Landed::Here {
                    at: (x, y),
                    mode: MODE,
                }
            } else {
                let x = x - MODE.0;
                self.told.lock().push(format!("1 {x},{y} {buttons}"));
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

    /// A logic with `desktop` past its image's edges.
    fn beside(desktop: &Arc<RightOfIt>) -> InputLogic {
        let mut logic = InputLogic::new(false);
        let beyond: Arc<dyn PointerBeyond> = desktop.clone();
        logic.beyond = Some(beyond);
        logic
    }

    /// On macOS too, a drag toward the image's edge where the guest's desktop puts another
    /// display, within reach of it, goes on past it, the host's pointer held still
    /// ([`Hold::Lock`]: `CGAssociateMouseAndMouseCursorPosition`, its cursor hidden): the events'
    /// deltas, in points, and its buttons go to the desktop. A move with no button held stays the
    /// window's. The drag's last button up while away lets the host's pointer go where it is
    /// ([`Hold::Free`]) and tells the desktop the drag dropped there, which has the window under
    /// the guest's cursor put the host's pointer over it; the window's next move is sent
    #[test]
    fn a_drag_at_a_shared_edge_goes_on_past_it_and_its_end_drops_there() {
        let desktop = Arc::new(RightOfIt::default());
        let mut logic = beside(&desktop);
        logic.moved((1.0, 0.0), &at((1050.0, 350.0)));
        assert_eq!(logic.hold.take(), None, "no button held: the window's");
        assert_eq!(sent(&mut logic), vec![pointer(1900, 600, 0)]);
        logic.button_down(BUTTON_LEFT, 0, &at((1000.0, 350.0)));
        logic.moved((1.0, 0.0), &at((1040.0, 350.0)));
        assert_eq!(logic.hold.take(), Some(Hold::Lock));
        assert!(logic.away.is_away());
        assert_eq!(sent(&mut logic), vec![pointer(1800, 600, BUTTON_LEFT)]);
        assert_eq!(desktop.told(), ["0 1880,600 1"]);
        // The events' deltas, in points: two pixels each. Where AppKit says the pointer is
        // does not count.
        logic.moved_away((30.0, 1.0), &at((1040.0, 350.0)));
        assert_eq!(desktop.told(), ["1 20,602 1"]);
        logic.button_down(BUTTON_RIGHT, 0, &at((1040.0, 350.0)));
        logic.button_up(BUTTON_RIGHT, &at((1040.0, 350.0)));
        assert_eq!(desktop.told(), ["1 20,602 3", "1 20,602 1"]);
        logic.button_up(BUTTON_LEFT, &at((1040.0, 350.0)));
        assert_eq!(desktop.told(), ["1 20,602 0", "dropped"]);
        assert_eq!(logic.hold.take(), Some(Hold::Free));
        assert!(!logic.away.is_away());
        assert!(sent(&mut logic).is_empty());
        logic.moved((1.0, 0.0), &at((600.0, 350.0)));
        assert_eq!(
            sent(&mut logic),
            vec![pointer(1000, 600, 0)],
            "the guest's cursor is elsewhere: sent"
        );
    }

    /// A drag gone past the edge that comes back over the window's display, out of reach of the
    /// edge, is the window's again, the host's pointer let go over the guest's cursor; one let go
    /// gives the host's pointer back where it was held: the keyboard lost lifts its button where
    /// the desktop has the pointer, and ⌃⌥⌘ leaves it held, as on Linux, its end the window's
    #[test]
    fn a_drag_past_the_edge_comes_back_or_is_let_go_where_it_was_held() {
        let desktop = Arc::new(RightOfIt::default());
        let mut logic = beside(&desktop);
        logic.button_down(BUTTON_LEFT, 0, &at((1000.0, 350.0)));
        logic.moved((1.0, 0.0), &at((1040.0, 350.0)));
        assert_eq!(logic.hold.take(), Some(Hold::Lock));
        logic.moved_away((-60.0, 0.0), &at((1040.0, 350.0)));
        assert_eq!(desktop.told(), ["0 1880,600 1", "0 1760,600 1", "back"]);
        assert_eq!(logic.hold.take(), Some(Hold::Unlock((980.25, 350.25))));
        assert!(!logic.away.is_away());
        logic.moved((1.0, 0.0), &at((1040.0, 350.0)));
        assert_eq!(logic.hold.take(), Some(Hold::Lock));
        desktop.told();
        sent(&mut logic);
        logic.focus_lost();
        assert_eq!(desktop.told(), ["0 1880,600 0", "back"]);
        assert_eq!(logic.hold.take(), Some(Hold::Unlock((1040.0, 350.0))));
        assert!(!logic.away.is_away());
        assert!(sent(&mut logic).is_empty());

        let mut logic = beside(&desktop);
        logic.button_down(BUTTON_LEFT, 0, &at((1000.0, 350.0)));
        logic.moved((1.0, 0.0), &at((1040.0, 350.0)));
        assert_eq!(logic.hold.take(), Some(Hold::Lock));
        desktop.told();
        logic.flags_changed(key(KVK_CONTROL, L_CONTROL));
        logic.flags_changed(key(KVK_OPTION, L_CONTROL | L_OPTION));
        logic.flags_changed(key(KVK_COMMAND, L_CONTROL | L_OPTION | L_COMMAND));
        assert_eq!(desktop.told(), ["back"], "the chord");
        assert_eq!(logic.hold.take(), Some(Hold::Unlock((1040.0, 350.0))));
        assert!(!logic.away.is_away());
        logic.button_up(BUTTON_LEFT, &at((1040.0, 350.0)));
        assert!(
            desktop.told().is_empty(),
            "the button's end is the window's"
        );
    }
}
