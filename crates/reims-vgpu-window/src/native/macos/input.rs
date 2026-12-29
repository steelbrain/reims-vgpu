//! A window's input: AppKit's events, as the window's view and the application see them, to the
//! host's callbacks ([`crate::config::WindowCallbacks`]).
//!
//! An [`InputState`] belongs to one window and lives on the main thread. The view calls it for
//! each event it receives, and the application calls [`InputState::app_send_event`] for the key
//! window's events before AppKit dispatches them. It reads each event's values (every send
//! through the message layer, `reims_vgpu_vulkan::os::msg`), decides with the crate's pure logic
//! ([`crate::keys`], [`crate::grab`], [`crate::scroll`], [`crate::geometry`],
//! [`crate::keymap`]) in an [`InputLogic`] that takes plain values, the pointer and its buttons
//! with what every OS's window shares ([`crate::input`]), and calls the host's callbacks, taken
//! from the [`Window`] at each event: after the window's end there are none, and nothing is sent.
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
//!   pointer is. Each event goes with its phases and its notches, and a gesture that began over
//!   the image goes to its end, momentum included ([`crate::scroll`]). Where the guest's own
//!   devices take scrolling ([`crate::PointerMotion::scrolled`]), each event goes to them
//!   instead, a precise device's (a trackpad's, momentum included) with its distance in points.
//! - **A pinch and a twist** of the Mac's trackpad that begin over the image, where the guest has a
//!   trackpad ([`crate::PointerMotion::touched`]): two fingers there that come as far apart and
//!   turn as far ([`crate::touch`]), so macOS makes of them what the guest's settings say. AppKit
//!   tells a window of these as it does of scrolling, and tells of the two apart, so nothing goes
//!   both ways. The guest makes its trackpad once the window has seen fingers rest on the Mac's, or
//!   a pinch or a twist, which is then lost.
//! - **A sideways swipe** of two fingers that begins over the image, where the guest has a
//!   trackpad: its fingers, where they are on the Mac's (`NSTouch`), from the first event that
//!   scrolls until they lift, and none of its scrolling. By scrolling alone a browser in the guest
//!   doesn't follow the swipe back or forward: of a tablet's sideways gesture macOS takes the first
//!   step and leaves the rest (`trackSwipeEventWithOptions:`, measured in the guest, 27.3). A swipe
//!   up or down stays a scroll, which does all there that the fingers would.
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
//!   shows its cursor ([`crate::game::Game::released`]). Losing the keyboard and closing let the pointer go
//!   where it was held too.

use std::sync::Arc;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_app_kit::{NSCursor, NSEvent, NSEventPhase, NSEventType, NSTouch, NSTouchPhase, NSView};
use objc2_core_foundation::CGPoint;
use objc2_core_graphics::{CGError, CGEvent, CGEventField, CGWarpMouseCursorPosition};
use reims_vgpu_vulkan::os::msg;

use crate::beyond::Hold;
use crate::config::{GuestScroll, GuestTouch, MomentumPhase, ScrollEvent, ScrollPhase};
use crate::geometry;
use crate::grab::{self, Grab, HostOs};
use crate::handle::Window;
use crate::input::{self, At, Guest, ToHost};
use crate::keymap;
use crate::keys::{
    CAPS_LOCK, FLAG_CAPS_LOCK, FLAG_COMMAND, FLAG_CONTROL, FLAG_OPTION, FLAG_SHIFT, KVK_CAPS_LOCK,
    KeyEvent, Modifiers,
};
use crate::scroll::{self, Gesture, Scroll, ScrollInput};
use crate::touch::{self, Finger, Touchpad, Turn, Turning};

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
    /// Where the event is, in the view's flipped points (y down), over the view's image of the
    /// guest's mode.
    pub(crate) at: At,
    /// Whether the window was key when the event arrived.
    pub(crate) window_is_key: bool,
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
/// ([`Guest::out`]) and what the view does after it.
#[derive(Debug, Default)]
struct InputLogic {
    /// Whether the keyboard in use is ISO ([`crate::native::is_iso_keyboard`]), asked again at
    /// each key event.
    iso: bool,
    /// What the guest was told is down, and what it is told next (`crate::input`).
    guest: Guest,
    /// The usage each key the guest was told is down went down as, by its `keyCode`: its up
    /// names the same usage though `iso` changed between them (another keyboard typed on), so
    /// the guest is never left holding the down.
    downs: Vec<(u16, u16)>,
    /// Precise scrolling's points not yet a notch.
    scroll: Scroll,
    /// Which smooth scrolling events go to the guest.
    gesture: Gesture,
    /// What the guest knows of a trackpad of this Mac's.
    touchpad: Touchpad,
    /// The pinch and the twist whose fingers are on the guest's trackpad.
    turning: Turning,
    /// The sideways swipe whose fingers are.
    swipe: Swipe,
    /// When the event taken now happened, in microseconds ([`micros`]).
    now_us: u32,
}

/// A sideways swipe of two fingers on the Mac's trackpad, on the guest's by their places.
#[derive(Debug, Default)]
struct Swipe {
    /// The fingers on the Mac's trackpad now, and how wide and high it is, in 1/100 mm.
    fingers: Vec<Finger>,
    pad: (i32, i32),
    /// Those the guest has, while it has them.
    gesture: touch::Gesture,
    /// Whether the scrolling AppKit tells of is this swipe's, its momentum included: the guest
    /// scrolls and coasts by the fingers.
    scrolls: bool,
    /// From when, and for how many ms, the guest coasts.
    coasts: Option<(u32, u32)>,
    /// Whether the finger that stopped it is on the guest's trackpad.
    rests: bool,
}

impl InputLogic {
    /// Nothing held, on an ISO keyboard (`iso`) or not.
    fn new(iso: bool) -> InputLogic {
        InputLogic {
            iso,
            ..InputLogic::default()
        }
    }

    /// Brings the modifiers the guest holds into line with an event's `flags`.
    fn sync_modifiers(&mut self, flags: u64) {
        let events = self.guest.keys.sync_modifiers(flags);
        self.guest.send_keys(events);
    }

    /// A button went down: `bit` its `BUTTON_*` bit, 0 for one past the guest tablet's five,
    /// `flags` the event's `modifierFlags`, which the guest's modifiers are brought into line with
    /// before the click ([`Guest::button_down`]).
    fn button_down(&mut self, bit: u32, flags: u64, cx: &ViewContext) {
        self.end_glide();
        self.guest.button_down(bit, Some(flags), &cx.at);
    }

    /// A button went up: `bit` its `BUTTON_*` bit ([`Guest::button_up`]).
    fn button_up(&mut self, bit: u32, cx: &ViewContext) {
        self.guest.button_up(bit, &cx.at);
    }

    /// The pointer moved, or dragged, by `by`, its device's unaccelerated counts: driving the
    /// guest's mouse by them, else to where it is ([`Guest::moved`]).
    fn moved(&mut self, by: (f64, f64), cx: &ViewContext) {
        self.touchpad.tell(self.guest.motion.as_deref());
        if self.guest.game.is_on() {
            self.guest.drive(by, &cx.at);
        } else {
            self.guest.moved(&cx.at, cx.window_is_key);
        }
    }

    /// The wheel or a trackpad scrolled: the event goes where [`Gesture::route`] sends it, after
    /// the pointer's position where the pointer is over the image, with its notches. An event of
    /// no phase, no distance and no notch is not sent.
    fn scrolled(&mut self, input: ScrollInput, cx: &ViewContext) {
        // Fingers that rest and may yet scroll are a trackpad's.
        if input.phase == ScrollPhase::MayBegin {
            self.touchpad.found();
        }
        if self.guest.game.is_on() && !input.precise {
            // A mouse's wheel, while the pointer drives the guest's mouse: its notches go there.
            let (dy, _dx) = self.scroll.feed(input);
            if dy != 0 {
                self.guest.game.wheel(self.guest.motion.as_deref(), dy);
                return;
            }
        }
        let over = cx.at.over_image();
        let rested = matches!(self.gesture, Gesture::MayBegin { over: true, .. });
        let ours = (self.gesture).route(input.phase, input.momentum, cx.at.point, over.is_some());
        if self.swipe_takes(input, ours, rested, cx) || !ours {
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
        // Gone past the edge, the guest's cursor is where the desktop has it: the pointer stays.
        if let Some((point, mode)) = over
            && !self.guest.is_away()
        {
            self.guest.place(point, cx.at.image, mode);
        }
        if !self.guest_scrolls(event.notches, input) {
            self.guest.out.push(ToHost::Scroll(event));
        }
    }

    /// Two fingers on the Mac's trackpad moved apart, together or about each other by `by` at
    /// `time_us`: over the image, a guest with a trackpad gets two fingers there that do as much,
    /// from the gesture's beginning to its end, wherever the pointer goes. AppKit scrolls nothing
    /// by such a gesture, and the scrolling it tells of goes on as [`Self::scrolled`] has it.
    fn turned(&mut self, by: Turn, phase: ScrollPhase, time_us: u32, cx: &ViewContext) {
        self.touchpad.found();
        self.touchpad.tell(self.guest.motion.as_deref());
        if !self.turning.is_on() {
            let Some((point, mode)) = cx.at.over_image() else {
                return;
            };
            let takes = (self.guest.motion.as_ref()).is_some_and(|motion| motion.takes_touches());
            // A swipe's fingers are on the guest's trackpad themselves, pinch as they may.
            let swiping = self.swipe.gesture.is_on();
            if phase != ScrollPhase::Began || self.guest.is_locked() || !takes || swiping {
                return;
            }
            self.swipe.rests = false;
            self.guest.place(point, cx.at.image, mode);
        }
        if let (Some(fingers), Some(motion)) = (self.turning.moved(by, phase), &self.guest.motion) {
            motion.touched(&fingers, time_us);
        }
    }

    /// The fingers of a pinch, a twist or a sideways swipe under way lift from the guest's trackpad,
    /// whatever they do on the Mac's after it, and so does the finger that stopped its coasting.
    fn lift_fingers(&mut self) {
        let turned = std::mem::take(&mut self.turning).is_on();
        let swiped = self.swipe.gesture.end().is_some();
        if std::mem::take(&mut self.swipe.rests) || turned || swiped {
            self.touch(&[], 0);
        }
    }

    /// The guest's trackpad has `fingers` on it, at `time_us`.
    fn touch(&self, fingers: &[GuestTouch], time_us: u32) {
        if let Some(motion) = &self.guest.motion {
            motion.touched(fingers, time_us);
        }
    }

    /// Whether a scroll event is a sideways swipe's, whose fingers the guest's trackpad has. A
    /// gesture that begins (`ours`, the guest's) more sideways than up or down, with two fingers
    /// whose places the view knows, is one to its end, wherever they turn, and its momentum isn't
    /// the guest's, which coasts by itself. Where the fingers had rested before it (`rested`), the
    /// tablet was told of them, and is told that they left.
    fn swipe_takes(
        &mut self,
        input: ScrollInput,
        ours: bool,
        rested: bool,
        cx: &ViewContext,
    ) -> bool {
        match input.phase {
            ScrollPhase::Began => {
                self.lift_swipe();
                self.swipe.scrolls = ours && self.swipes(input);
                if self.swipe.scrolls {
                    if let Some((point, mode)) = cx.at.over_image() {
                        self.guest.place(point, cx.at.image, mode);
                    }
                    let gone = ScrollInput {
                        precise: true,
                        phase: ScrollPhase::Cancelled,
                        ..ScrollInput::default()
                    };
                    if rested && !self.guest_scrolls((0, 0), gone) {
                        self.guest.out.push(ToHost::Scroll(ScrollEvent {
                            phase: gone.phase,
                            ..ScrollEvent::default()
                        }));
                    }
                    self.swipe_goes_on();
                }
            }
            ScrollPhase::MayBegin => self.swipe.scrolls = false,
            // The fingers lifted: their places say so too, but this may come alone.
            ScrollPhase::Ended | ScrollPhase::Cancelled => self.lift_swipe(),
            ScrollPhase::Changed | ScrollPhase::None => {}
        }
        self.swipe.scrolls && input.precise
    }

    /// Whether a gesture that begins with `input` is a sideways swipe the guest's trackpad can take.
    fn swipes(&self, input: ScrollInput) -> bool {
        input.precise
            && input.delta.0.abs() > input.delta.1.abs()
            && self.swipe.fingers.len() == 2
            && !self.turning.is_on()
            && !self.guest.is_locked()
            && (self.guest.motion.as_ref()).is_some_and(|motion| motion.takes_touches())
    }

    /// The swipe's fingers are where the Mac's trackpad has them now; one more or less than two
    /// ends it.
    fn swipe_goes_on(&mut self) {
        if self.swipe.fingers.len() != 2 {
            return self.lift_swipe();
        }
        let Swipe {
            fingers,
            pad,
            gesture,
            ..
        } = &mut self.swipe;
        if let Some(on) = gesture.fingers(fingers, *pad, self.now_us) {
            self.swipe.coasts = None;
            self.swipe.rests = false;
            self.touch(&on, self.now_us);
        }
    }

    /// The swipe's fingers lift from the guest's trackpad, and the guest coasts on where they moved.
    fn lift_swipe(&mut self) {
        if let Some(none) = self.swipe.gesture.end() {
            let coast = self.swipe.gesture.coast(self.now_us);
            self.swipe.coasts = coast.map(|ms| (self.now_us, ms));
            self.touch(&none, self.now_us);
        }
    }

    /// The Mac's trackpad, `pad` wide and high in 1/100 mm, has `fingers` on it now. Whether one of
    /// them stopped what the guest coasted from a swipe: a finger then rests on its trackpad, for
    /// [`touch::REST_MS`] ([`Self::rested`]).
    fn fingers(&mut self, fingers: Vec<Finger>, pad: (i32, i32)) -> bool {
        let more = fingers.len() > self.swipe.fingers.len();
        (self.swipe.fingers, self.swipe.pad) = (fingers, pad);
        if self.swipe.gesture.is_on() {
            self.swipe_goes_on();
            return false;
        }
        let coasts = (self.swipe.coasts)
            .is_some_and(|(from, ms)| self.now_us.wrapping_sub(from) / 1000 < ms);
        if !more || !coasts || self.turning.is_on() {
            return false;
        }
        self.swipe.coasts = None;
        self.swipe.rests = true;
        self.touch(&[touch::REST], self.now_us);
        true
    }

    /// The finger that stopped the guest's coasting has rested long enough: it lifts, unless a
    /// gesture's fingers came in its place.
    fn rested(&mut self) {
        if std::mem::take(&mut self.swipe.rests) {
            self.touch(&[], 0);
        }
    }

    /// Whether the guest's own devices took the event ([`crate::PointerMotion::scrolled`]): a
    /// precise device's distance, else its `notches`.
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
            accelerated: !input.precise,
            glide: !input.precise && self.guest.keys.held_modifiers() == Modifiers::default(),
            phase: input.phase,
            momentum: input.momentum,
            coast: false,
        };
        self.guest
            .motion
            .as_ref()
            .is_some_and(|motion| motion.scrolled(scroll))
    }

    /// A key or a button went down: what the guest glides of the wheel's notches ends.
    fn end_glide(&self) {
        if let Some(motion) = &self.guest.motion {
            motion.end_glide();
        }
    }

    /// The host's Caps Lock is as `flags`, an event's or the window's gain of the keyboard, has it:
    /// changed while another window had the keyboard, the guest's follows ([`CAPS_LOCK`]).
    fn host_caps_lock(&mut self, flags: u64) {
        if CAPS_LOCK.follows(flags & FLAG_CAPS_LOCK != 0) {
            self.guest.send_keys(KeyEvent::caps_lock_pressed());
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
            let event = self.guest.keys.key_down(usage, false);
            if event.is_some() {
                self.end_glide();
                self.downs.retain(|&(keycode, _)| keycode != key.keycode);
                self.downs.push((key.keycode, usage));
            }
            self.guest.send_keys(event);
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
            let event = self.guest.keys.key_up(usage);
            self.guest.send_keys(event);
        }
    }

    /// A modifier changed (`flagsChanged:`); ⌃⌥⌘ all held while a game's lock holds, or while a
    /// drag has gone past the image's edge, is the release chord: every key held is lifted, the
    /// lock ends and the drag is let go where the host's pointer was held ([`Guest::release`]).
    /// macOS's window holds no keyboard grab, so the chord lets go of nothing else
    /// ([`Grab::release_chord`]).
    fn flags_changed(&mut self, key: KeyInput) {
        if key.keycode == KVK_CAPS_LOCK {
            CAPS_LOCK.pressed();
        }
        self.host_caps_lock(key.flags);
        let events = self.guest.keys.flags_changed(key.keycode, key.flags);
        self.guest.send_keys(events);
        let held = self.guest.is_locked();
        let chord =
            Grab::new().release_chord(self.guest.keys.held_modifiers(), HostOs::MacOs, held);
        if chord {
            self.downs.clear();
            self.guest.release();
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

    /// The window stopped being key, or is closing: every key and button held is lifted, and the
    /// host's pointer let go ([`Guest::let_go`]).
    fn let_go(&mut self) {
        self.lift_fingers();
        self.downs.clear();
        self.guest.let_go();
    }
}

/// An event's time, `seconds` since the Mac started, in microseconds, wrapping, and never 0, which
/// says none.
fn micros(seconds: f64) -> u32 {
    ((seconds * 1e6) as u64 as u32).max(1)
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

/// When `event` happened ([`micros`]).
fn time_of(event: &NSEvent) -> u32 {
    micros(msg::get("timestamp", || event.timestamp()))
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
    /// The fingers on the trackpad at the last event, by what AppKit knows each as, with the number
    /// the guest is told, and the last number given.
    touching: Vec<(Retained<AnyObject>, u32)>,
    touches: u32,
    /// Whether the host's cursor is hidden while a drag is past the image's edge (`NSCursor`'s
    /// `hide`, undone once by its `unhide`).
    hidden: bool,
}

impl InputState {
    /// The input state of `window`, made on the main thread, driving the guest's mouse where the
    /// host gives it.
    pub(crate) fn new(window: Arc<Window>) -> InputState {
        let mut logic = InputLogic::new(crate::native::is_iso_keyboard());
        if let Some(callbacks) = window.callbacks() {
            logic.guest = Guest::with_links(callbacks.beyond, callbacks.motion);
        }
        InputState {
            window,
            logic,
            touching: Vec::new(),
            touches: 0,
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
        window.send_each(
            std::mem::take(&mut self.logic.guest.out),
            |callbacks, event| {
                if matches!(event, ToHost::Pointer(_)) {
                    window.pointer_sent();
                }
                input::send(callbacks, event);
            },
        );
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
        if self.logic.guest.is_away() {
            let by = (
                msg::get("deltaX", || event.deltaX()),
                msg::get("deltaY", || event.deltaY()),
            );
            self.logic.guest.moved_away(by, &cx.at);
        } else {
            self.logic.moved(unaccelerated_motion(event), cx);
        }
        self.finish();
    }

    /// The guest showed or hid its cursor (the module doc).
    pub(crate) fn cursor_changed(&mut self, cx: &ViewContext) {
        self.logic.guest.cursor_changed(&cx.at);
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
        while let Some(hold) = self.logic.guest.take_hold() {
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
                        self.logic.guest.lock_refused();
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
                        self.logic.guest.lock_refused();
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

    /// The wheel or a trackpad scrolled (`scrollWheel:`).
    pub(crate) fn scroll_wheel(&mut self, event: &NSEvent, cx: &ViewContext) {
        self.logic.now_us = time_of(event);
        self.logic.scrolled(scroll_input(event), cx);
        self.finish();
    }

    /// Two fingers on the trackpad moved apart or together (`magnifyWithEvent:`).
    pub(crate) fn magnified(&mut self, event: &NSEvent, cx: &ViewContext) {
        let by = msg::get("magnification", || event.magnification());
        self.turned(event, Turn::Apart(by), cx);
    }

    /// Two fingers on the trackpad turned about each other (`rotateWithEvent:`).
    pub(crate) fn rotated(&mut self, event: &NSEvent, cx: &ViewContext) {
        let by = msg::get("rotation", || event.rotation());
        self.turned(event, Turn::Around(f64::from(by)), cx);
    }

    fn turned(&mut self, event: &NSEvent, by: Turn, cx: &ViewContext) {
        let phase = scroll_phase(msg::get("phase", || event.phase()));
        self.logic.turned(by, phase, time_of(event), cx);
        self.finish();
    }

    /// Fingers touched the trackpad, moved on it or lifted (`touchesBeganWithEvent:` and its like),
    /// in `view`. Whether one of them is to rest on the guest's for a time ([`Self::rested`]).
    pub(crate) fn touches(&mut self, event: &NSEvent, view: &NSView) -> bool {
        let touches = msg::get("touchesMatchingPhase:inView:", || {
            event.touchesMatchingPhase_inView(NSTouchPhase::Touching, Some(view))
        });
        let mut pad = (0, 0);
        let mut known = Vec::with_capacity(2);
        let mut fingers = Vec::with_capacity(2);
        for touch in &touches {
            let id = self.id_of(&touch);
            let at = msg::get("normalizedPosition", || touch.normalizedPosition());
            let size = msg::get("deviceSize", || touch.deviceSize());
            let place = touch::on_pad((at.x, at.y), (size.width, size.height));
            pad = place.1;
            fingers.push(Finger {
                id: id.1,
                at: place.0,
            });
            known.push(id);
        }
        self.touching = known;
        self.logic.now_us = time_of(event);
        let rests = self.logic.fingers(fingers, pad);
        self.finish();
        rests
    }

    /// The finger that rests on the guest's trackpad has done so for long enough.
    pub(crate) fn rested(&mut self) {
        self.logic.rested();
    }

    /// `touch`'s identity, which AppKit makes anew for each finger, with a number for it: the one
    /// it had at the last event, or the next.
    fn id_of(&mut self, touch: &NSTouch) -> (Retained<AnyObject>, u32) {
        let identity = msg::get("identity", || touch.identity());
        let same = |known: &AnyObject| {
            // SAFETY: an identity is an `NSObject` (`id<NSObject, NSCopying>`), and `isEqual:`
            // takes any object and answers a BOOL.
            msg::get("isEqual:", || unsafe {
                msg_send![known, isEqual: &*identity]
            })
        };
        let number = (self.touching.iter())
            .find(|(known, _)| same(known))
            .map(|&(_, number)| number);
        let number = number.unwrap_or_else(|| {
            // Never the finger that rests.
            self.touches = (self.touches + 1) % touch::REST.finger;
            self.touches
        });
        (identity, number)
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
        self.logic.let_go();
        self.finish();
    }

    /// The window is closing: every key and button held goes up, and a game's lock lets the
    /// pointer go.
    pub(crate) fn window_closing(&mut self) {
        self.logic.let_go();
        self.finish();
    }

    /// The VM or its picture stands (`stands`), or goes on: the window holds no pointer meanwhile
    /// ([`Guest::stands`]).
    pub(crate) fn stands(&mut self, stands: bool) {
        self.logic.guest.stands(stands);
        self.finish();
    }

    /// What the window's title ends with: ⌃⌥⌘ while a game's lock holds the pointer
    /// ([`grab::held_suffix`]), nothing otherwise.
    pub(crate) fn title_suffix(&self) -> &'static str {
        grab::held_suffix(HostOs::MacOs, false, self.logic.guest.game.is_on())
    }
}

#[cfg(test)]
mod tests {
    use objc2_app_kit::NSEventModifierFlags;
    use objc2_foundation::{NSPoint, NSString};
    use reims_vgpu_vulkan::core::sync::Mutex;

    use super::*;
    use crate::config::{
        BUTTON_LEFT, BUTTON_MIDDLE, BUTTON_RIGHT, PointerBeyond, PointerMotion, WindowCallbacks,
    };
    use crate::game::SETTLE_NS;
    use crate::game::tests::Mouse;
    use crate::geometry::Rect;
    use crate::input::PointerAt;
    use crate::input::tests::RightOfIt;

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
            at: At {
                point: Some(point),
                image: IMAGE,
                guest: Some(MODE),
                cursor: None,
            },
            window_is_key: true,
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

    /// A wheel's notches, up and left, of an event that gives no distance.
    fn notched(dy: i32, dx: i32) -> ToHost {
        ToHost::Scroll(ScrollEvent {
            notches: (dy, dx),
            ..ScrollEvent::default()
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
        std::mem::take(&mut logic.guest.out)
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
            logic.let_go();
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

    /// Scrolling over the image sends its notches after the pointer's position; outside it,
    /// nothing
    #[test]
    fn scrolling_over_the_image_sends_notches() {
        let wheel = ScrollInput {
            lines: (0, 2),
            ..ScrollInput::default()
        };
        let mut logic = InputLogic::new(false);
        logic.scrolled(wheel, &at((580.0, 350.0)));
        logic.scrolled(wheel, &at((580.0, 350.0)));
        logic.scrolled(wheel, &at((20.0, 350.0)));
        logic.scrolled(ScrollInput::default(), &at((600.0, 350.0)));
        assert_eq!(
            sent(&mut logic),
            vec![pointer(960, 600, 0), notched(2, 0), notched(2, 0),]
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

    /// In a game a mouse wheel's notches drive the guest's mouse, and the tablet hears nothing
    #[test]
    fn the_wheel_s_notches_go_to_the_guest_s_mouse_in_a_game() {
        let mouse = Arc::new(Mouse::default());
        let mut logic = in_game(&mouse);
        let wheel = ScrollInput {
            lines: (0, -1),
            ..ScrollInput::default()
        };
        logic.scrolled(wheel, &at((600.0, 350.0)));
        assert_eq!(mouse.take(), vec![((0, 0), -1, 0)]);
        assert_eq!(sent(&mut logic), vec![]);
    }

    /// Where the guest's own devices take scrolling, each event goes to them and the host hears
    /// none of it, after the pointer's position: a notched wheel's as its notches, which glide, a
    /// precise device's with its points and its phases, the momentum after a gesture (a Mac's
    /// coasting) included, up and left in the device's own direction
    #[test]
    fn the_guest_s_own_devices_take_scrolling_where_they_scroll() {
        use MomentumPhase as M;
        use ScrollPhase as P;
        let wheel = ScrollInput {
            lines: (-1, 2),
            ..ScrollInput::default()
        };
        let mouse = Arc::new(Mouse::scrolling());
        let mut logic = InputLogic::new(false);
        logic.guest = Guest::with_links(None, Some(Arc::clone(&mouse) as Arc<dyn PointerMotion>));
        let over = at((580.0, 350.0));
        logic.scrolled(wheel, &over);
        logic.scrolled(swipe(6.0, P::Began, M::None), &over);
        logic.scrolled(swipe(0.0, P::Ended, M::None), &over);
        logic.scrolled(swipe(-2.5, P::None, M::Began), &over);
        assert_eq!(sent(&mut logic), vec![pointer(960, 600, 0)]);
        let fine = |up, phase, momentum| GuestScroll {
            delta: (up, 0),
            precise: true,
            phase,
            momentum,
            ..GuestScroll::default()
        };
        let turned = GuestScroll {
            delta: (2, -1),
            accelerated: true,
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
            ]
        );
    }

    /// A pinch and a twist that begin over the image are two fingers on the guest's trackpad, from the
    /// first's beginning to the last's end, wherever the pointer goes; a window that loses the
    /// keyboard lifts them. None of it scrolls, and a scroll touches nothing
    #[test]
    fn a_pinch_and_a_twist_are_the_guest_s_trackpad_s() {
        use ScrollPhase as P;
        let mouse = Arc::new(Mouse::with_a_trackpad());
        *mouse.scrolled.lock() = None;
        let mut logic = InputLogic::new(false);
        logic.guest = Guest::with_links(None, Some(Arc::clone(&mouse) as Arc<dyn PointerMotion>));
        let (over, off) = (at((580.0, 350.0)), at((20.0, 350.0)));
        let places = |mouse: &Mouse| -> Vec<Vec<(i32, i32)>> {
            let touched = mouse.take_touched();
            let on = |f: &Vec<crate::GuestTouch>| f.iter().map(|f| (f.x, f.y)).collect();
            touched.iter().map(on).collect()
        };
        logic.turned(Turn::Apart(0.0), P::Began, 1, &off);
        logic.turned(Turn::Apart(1.0), P::Changed, 2, &over);
        assert_eq!(
            places(&mouse),
            Vec::<Vec<(i32, i32)>>::new(),
            "off the image"
        );
        logic.turned(Turn::Apart(0.0), P::Began, 1, &over);
        logic.turned(Turn::Apart(0.5), P::Changed, 2, &off);
        logic.turned(Turn::Around(0.0), P::Began, 3, &off);
        logic.turned(Turn::Around(90.0), P::Changed, 4, &off);
        logic.turned(Turn::Apart(0.0), P::Ended, 5, &off);
        logic.turned(Turn::Around(0.0), P::Ended, 6, &off);
        logic.turned(Turn::Around(5.0), P::Changed, 7, &off);
        let level = vec![(-3000, 0), (3000, 0)];
        let upright = vec![(0, -3000), (0, 3000)];
        assert_eq!(
            places(&mouse),
            [
                vec![(-2000, 0), (2000, 0)],
                level.clone(),
                level,
                upright.clone(),
                upright,
                vec![]
            ]
        );
        assert_eq!(sent(&mut logic), vec![pointer(960, 600, 0)], "no scroll");
        logic.turned(Turn::Around(0.0), P::Began, 8, &over);
        logic.let_go();
        assert_eq!(places(&mouse).last(), Some(&vec![]));
        logic.scrolled(swipe(6.0, P::Began, MomentumPhase::None), &over);
        assert!(places(&mouse).is_empty(), "a scroll");
        assert_eq!(sent(&mut logic).len(), 1, "to the tablet");
    }

    /// A window over an arm64 guest: it has a trackpad, and the tablet scrolls it.
    fn over_a_trackpad() -> (Arc<Mouse>, InputLogic) {
        let mouse = Arc::new(Mouse::with_a_trackpad());
        *mouse.scrolled.lock() = None;
        let mut logic = InputLogic::new(false);
        logic.guest = Guest::with_links(None, Some(Arc::clone(&mouse) as Arc<dyn PointerMotion>));
        (mouse, logic)
    }

    /// The Mac's trackpad has `count` fingers side by side, `right` of its left edge, at `ms`.
    /// Whether one is to rest on the guest's.
    fn puts(logic: &mut InputLogic, count: u32, right: i32, ms: u32) -> bool {
        let finger = |id| Finger {
            id,
            at: (right + 2000 * id.cast_signed(), 4000),
        };
        logic.now_us = ms * 1000;
        logic.fingers((1..=count).map(finger).collect(), (16_000, 11_400))
    }

    /// A scroll event of `delta` in `phase`, over the image.
    fn slides(logic: &mut InputLogic, delta: (f64, f64), phase: ScrollPhase, by: MomentumPhase) {
        let input = ScrollInput {
            delta,
            ..swipe(0.0, phase, by)
        };
        logic.scrolled(input, &at((580.0, 350.0)));
    }

    /// A swipe that begins sideways is the fingers' own on the guest's trackpad, from there until
    /// they lift, wherever they turn, and scrolls nothing: not as it goes on, nor by the Mac's
    /// momentum after it. The tablet, which was told that fingers rest, is told that they left. The
    /// next gesture, up or down, scrolls as ever
    #[test]
    fn a_sideways_swipe_is_the_guest_s_fingers_and_no_scroll() {
        use MomentumPhase as M;
        use ScrollPhase as P;
        let (mouse, mut logic) = over_a_trackpad();
        puts(&mut logic, 2, 3000, 100);
        slides(&mut logic, (0.0, 0.0), P::MayBegin, M::None);
        assert!(mouse.take_touched().is_empty());
        puts(&mut logic, 2, 3100, 110);
        slides(&mut logic, (3.0, -1.0), P::Began, M::None);
        puts(&mut logic, 2, 4100, 120);
        slides(&mut logic, (30.0, 40.0), P::Changed, M::None);
        // A pinch the Mac tells of meanwhile is these fingers' own.
        logic.turned(Turn::Apart(0.0), P::Began, 1, &at((580.0, 350.0)));
        puts(&mut logic, 1, 4100, 130);
        slides(&mut logic, (0.0, 0.0), P::Ended, M::None);
        slides(&mut logic, (30.0, 0.0), P::None, M::Began);
        slides(&mut logic, (0.0, 0.0), P::None, M::Ended);
        let touched = mouse.take_touched();
        let along = |i: usize| touched[i].iter().map(|f| f.x).collect::<Vec<_>>();
        assert_eq!(touched.len(), 3, "{touched:?}");
        assert_eq!(
            along(1),
            along(0).iter().map(|x| x + 1000).collect::<Vec<_>>()
        );
        assert!(touched[0].len() == 2 && touched[2].is_empty());
        let told = |phase, dy| {
            ToHost::Scroll(ScrollEvent {
                dy,
                phase,
                ..ScrollEvent::default()
            })
        };
        let rested = [
            pointer(960, 600, 0),
            told(P::MayBegin, 0),
            told(P::Cancelled, 0),
        ];
        assert_eq!(sent(&mut logic), rested);
        puts(&mut logic, 2, 4100, 5000);
        slides(&mut logic, (1.0, 2.0), P::Began, M::None);
        puts(&mut logic, 2, 4200, 5010);
        assert!(mouse.take_touched().is_empty(), "up and down");
        assert!(matches!(sent(&mut logic)[..], [ToHost::Scroll(_)]));
    }

    /// Where the fingers' places aren't known, more than two are down, or the guest has no trackpad, a
    /// sideways swipe scrolls as it did
    #[test]
    fn a_sideways_swipe_scrolls_where_the_guest_can_t_have_its_fingers() {
        use MomentumPhase as M;
        use ScrollPhase as P;
        for (count, trackpad) in [(0, true), (1, true), (3, true), (2, false)] {
            let (mouse, mut logic) = over_a_trackpad();
            if !trackpad {
                logic.guest = Guest::default();
            }
            puts(&mut logic, count, 3000, 100);
            slides(&mut logic, (3.0, 0.0), P::Began, M::None);
            slides(&mut logic, (3.0, 0.0), P::None, M::Began);
            assert!(mouse.take_touched().is_empty(), "{count} {trackpad}");
            assert!(matches!(sent(&mut logic)[..], [_, ToHost::Scroll(_)]));
        }
    }

    /// A third finger, the fingers' lift where only the scrolling tells of it, and a window that loses the
    /// keyboard each end a swipe: no finger stays on the guest's trackpad
    #[test]
    fn a_swipe_leaves_no_finger_on_the_guest_s_trackpad() {
        use MomentumPhase as M;
        use ScrollPhase as P;
        let ends: [fn(&mut InputLogic); 4] = [
            |logic| assert!(!puts(logic, 3, 3000, 110)),
            |logic| slides(logic, (0.0, 0.0), P::Ended, M::None),
            |logic| slides(logic, (0.0, 0.0), P::Cancelled, M::None),
            InputLogic::let_go,
        ];
        for (which, end) in ends.into_iter().enumerate() {
            let (mouse, mut logic) = over_a_trackpad();
            puts(&mut logic, 2, 3000, 100);
            slides(&mut logic, (3.0, 0.0), P::Began, M::None);
            assert_eq!(mouse.take_touched().len(), 1);
            end(&mut logic);
            puts(&mut logic, 2, 3500, 120);
            slides(&mut logic, (9.0, 0.0), P::Changed, M::None);
            assert_eq!(mouse.take_touched(), [vec![]], "{which}");
        }
    }

    /// A finger that touches the Mac's trackpad while the guest coasts from a swipe rests on the
    /// guest's, which stops it, once, until its time is over; none does once the guest has
    /// stopped, and a swipe that begins meanwhile keeps its fingers
    #[test]
    fn a_finger_stops_what_the_guest_coasts_from_a_swipe() {
        use MomentumPhase as M;
        use ScrollPhase as P;
        let swiped = |then: u32| {
            let (mouse, mut logic) = over_a_trackpad();
            puts(&mut logic, 2, 3000, 100);
            slides(&mut logic, (3.0, 0.0), P::Began, M::None);
            for n in 1..=10 {
                puts(&mut logic, 2, 3000 + 300 * n, 100 + 10 * n.cast_unsigned());
            }
            assert!(!puts(&mut logic, 0, 0, 205));
            mouse.take_touched();
            let rests = puts(&mut logic, 1, 3000, 205 + then);
            (mouse, logic, rests)
        };
        let (mouse, mut logic, rests) = swiped(300);
        assert!(rests && !puts(&mut logic, 2, 3000, 510));
        assert_eq!(mouse.take_touched(), [vec![touch::REST]]);
        logic.rested();
        logic.rested();
        assert_eq!(mouse.take_touched(), [vec![]]);
        let (mouse, _, rests) = swiped(3000);
        assert!(!rests && mouse.take_touched().is_empty());
        let (mouse, mut logic, _) = swiped(300);
        puts(&mut logic, 2, 3000, 510);
        slides(&mut logic, (3.0, 0.0), P::Began, M::None);
        mouse.take_touched();
        logic.rested();
        assert!(mouse.take_touched().is_empty(), "the swipe's fingers");
    }

    /// The guest hears of the Mac's trackpad once fingers rest on it, pinch or twist, and as the
    /// pointer moves until its device is there; a wheel and a mouse's scrolling say nothing of one
    #[test]
    fn the_guest_hears_of_a_trackpad_by_its_fingers() {
        use ScrollPhase as P;
        let told = |mouse: &Mouse| (mouse.told_touchpad).load(std::sync::atomic::Ordering::Relaxed);
        let over = at((580.0, 350.0));
        for by in [None, Some(Turn::Apart(0.0)), Some(Turn::Around(0.0))] {
            let mouse = Arc::new(Mouse::with_a_trackpad());
            let mut logic = InputLogic::new(false);
            logic.guest =
                Guest::with_links(None, Some(Arc::clone(&mouse) as Arc<dyn PointerMotion>));
            logic.scrolled(ScrollInput::default(), &over);
            logic.scrolled(swipe(6.0, P::Began, MomentumPhase::None), &over);
            logic.moved((1.0, 1.0), &over);
            assert_eq!(told(&mouse), 0);
            match by {
                Some(by) => logic.turned(by, P::Began, 1, &over),
                None => logic.scrolled(swipe(0.0, P::MayBegin, MomentumPhase::None), &over),
            }
            for _ in 0..3 {
                logic.moved((1.0, 1.0), &over);
            }
            assert_eq!(told(&mouse), 2, "until the device is there");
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
        logic.scrolled(swipe(0.0, P::MayBegin, M::None), &over);
        logic.scrolled(swipe(6.0, P::Began, M::None), &over);
        logic.scrolled(swipe(2.5, P::Changed, M::None), &off);
        logic.scrolled(swipe(0.0, P::Ended, M::None), &off);
        logic.scrolled(swipe(4.0, P::None, M::Began), &off);
        logic.scrolled(swipe(0.0, P::None, M::Ended), &over);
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
            logic.scrolled(swipe(dy, phase, M::None), &over);
        }
        logic.scrolled(swipe(0.0, P::Ended, M::None), &over);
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
        logic.scrolled(swipe(0.0, P::MayBegin, M::None), &off);
        logic.scrolled(swipe(6.0, P::Began, M::None), &off);
        logic.scrolled(swipe(2.0, P::Changed, M::None), &over);
        logic.scrolled(swipe(0.0, P::Ended, M::None), &over);
        let wheel = ScrollInput {
            delta: (0.0, 1.5),
            lines: (0, 1),
            ..ScrollInput::default()
        };
        logic.scrolled(wheel, &over);
        logic.scrolled(ScrollInput::default(), &over);
        logic.scrolled(wheel, &off);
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
        logic.let_go();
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
        assert_eq!(logic.guest.take_hold(), None);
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
        assert_eq!(logic.guest.take_hold(), Some(Hold::Unlock((600.0, 350.0))));
        assert!(!logic.guest.game.is_on());
        assert_eq!(
            sent(&mut logic),
            vec![down(COMMAND), up(COMMAND), up(OPTION), up(CONTROL), up(A)]
        );
        logic.flags_changed(key(KVK_COMMAND, L_CONTROL | L_OPTION));
        logic.flags_changed(key(KVK_COMMAND, L_CONTROL | L_OPTION | L_COMMAND));
        assert_eq!(logic.guest.take_hold(), None);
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
        logic.let_go();
        assert_eq!(sent(&mut logic), vec![up(A), up(CONTROL), pointer(0, 0, 0)]);
        // The button's release that follows sends nothing, nor does a second loss.
        logic.button_up(BUTTON_LEFT, &at((100.0, 50.0)));
        logic.let_go();
        assert_eq!(sent(&mut logic), vec![]);
    }

    /// Closing lifts every key and button held
    #[test]
    fn closing_lifts_every_key() {
        let mut logic = clicked();
        logic.button_down(BUTTON_RIGHT, 0, &at((100.0, 50.0)));
        logic.key_down(key(KVK_A, 0));
        sent(&mut logic);
        logic.let_go();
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
        logic.let_go();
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
        logic.guest = Guest::with_links(None, Some(Arc::clone(mouse) as Arc<dyn PointerMotion>));
        logic
    }

    /// [`clicked_with`], the pointer held at (600, 350) driving `mouse`, nothing sent yet.
    fn in_game(mouse: &Arc<Mouse>) -> InputLogic {
        let mut logic = clicked_with(mouse);
        mouse.hide_for(0);
        logic.moved((1.0, 0.0), &at((599.0, 350.0)));
        mouse.hide_for(SETTLE_NS);
        logic.moved((1.0, 0.0), &at((600.0, 350.0)));
        assert_eq!(logic.guest.take_hold(), Some(Hold::Raw));
        sent(&mut logic);
        logic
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
            assert_eq!(logic.guest.take_hold(), Some(Hold::Raw));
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
        assert!(!logic.guest.game.is_on());
        assert_eq!(logic.guest.take_hold(), Some(Hold::Unlock((600.0, 350.0))));

        let mut logic = in_game();
        logic.button_down(BUTTON_LEFT, 0, &at((600.0, 350.0)));
        mouse.take();
        logic.let_go();
        assert_eq!(mouse.take(), vec![((0, 0), 0, 0)]);
        assert_eq!(logic.guest.take_hold(), Some(Hold::Unlock((600.0, 350.0))));

        let mut logic = in_game();
        logic.button_down(BUTTON_MIDDLE, 0, &at((600.0, 350.0)));
        mouse.take();
        logic.let_go();
        assert_eq!(mouse.take(), vec![((0, 0), 0, 0)]);
        assert_eq!(logic.guest.take_hold(), Some(Hold::Unlock((600.0, 350.0))));

        let mut logic = in_game();
        logic.guest.lock_refused();
        assert_eq!(logic.guest.take_hold(), Some(Hold::Unlock((600.0, 350.0))));
        logic.moved((1.0, 0.0), &at((602.0, 350.0)));
        assert_eq!(logic.guest.take_hold(), None, "not tried again while key");
        assert_eq!(sent(&mut logic), vec![pointer(1004, 600, 0)]);
        logic.let_go();
        logic.moved((1.0, 0.0), &at((604.0, 350.0)));
        assert_eq!(
            logic.guest.take_hold(),
            None,
            "the first move with the keyboard again"
        );
        mouse.hide_for(2 * SETTLE_NS);
        logic.moved((1.0, 0.0), &at((606.0, 350.0)));
        assert_eq!(
            logic.guest.take_hold(),
            Some(Hold::Raw),
            "tried again with the keyboard again"
        );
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
        assert_eq!(logic.guest.take_hold(), Some(Hold::Unlock((600.0, 350.0))));
        logic.let_go();
        sent(&mut logic);
        for (n, x) in [(3, 595.0), (20, 610.0), (200, 625.0)] {
            mouse.hide_for(n * SETTLE_NS);
            logic.moved((1.0, 0.0), &at((x, 350.0)));
        }
        assert_eq!(logic.guest.take_hold(), None, "the same hide");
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
        logic.guest.cursor_changed(&at((625.0, 350.0)).at);
        mouse.hide_for(0);
        logic.moved((1.0, 0.0), &at((640.0, 350.0)));
        mouse.hide_for(SETTLE_NS);
        logic.moved((1.0, 0.0), &at((655.0, 350.0)));
        assert_eq!(logic.guest.take_hold(), Some(Hold::Raw), "the next hide");

        let mut logic = in_game(&mouse);
        logic.let_go();
        assert_eq!(logic.guest.take_hold(), Some(Hold::Unlock((600.0, 350.0))));
        mouse.hide_for(3 * SETTLE_NS);
        logic.moved((1.0, 0.0), &at((595.0, 350.0)));
        assert_eq!(
            logic.guest.take_hold(),
            None,
            "the first move with the keyboard again"
        );
        mouse.hide_for(4 * SETTLE_NS);
        logic.moved((1.0, 0.0), &at((610.0, 350.0)));
        assert_eq!(
            logic.guest.take_hold(),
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

    /// A logic with `desktop` past its image's edges.
    fn beside(desktop: &Arc<RightOfIt>) -> InputLogic {
        let mut logic = InputLogic::new(false);
        let beyond: Arc<dyn PointerBeyond> = desktop.clone();
        logic.guest = Guest::with_links(Some(beyond), None);
        logic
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
        assert_eq!(logic.guest.take_hold(), Some(Hold::Lock));
        logic
            .guest
            .moved_away((-60.0, 0.0), &at((1040.0, 350.0)).at);
        assert_eq!(desktop.told(), ["0 1880,600 1", "0 1760,600 1", "back"]);
        assert_eq!(
            logic.guest.take_hold(),
            Some(Hold::Unlock((980.25, 350.25)))
        );
        assert!(!logic.guest.is_away());
        logic.moved((1.0, 0.0), &at((1040.0, 350.0)));
        assert_eq!(logic.guest.take_hold(), Some(Hold::Lock));
        desktop.told();
        sent(&mut logic);
        logic.let_go();
        assert_eq!(desktop.told(), ["0 1880,600 0", "back"]);
        assert_eq!(logic.guest.take_hold(), Some(Hold::Unlock((1040.0, 350.0))));
        assert!(!logic.guest.is_away());
        assert!(sent(&mut logic).is_empty());

        let mut logic = beside(&desktop);
        logic.button_down(BUTTON_LEFT, 0, &at((1000.0, 350.0)));
        logic.moved((1.0, 0.0), &at((1040.0, 350.0)));
        assert_eq!(logic.guest.take_hold(), Some(Hold::Lock));
        desktop.told();
        logic.flags_changed(key(KVK_CONTROL, L_CONTROL));
        logic.flags_changed(key(KVK_OPTION, L_CONTROL | L_OPTION));
        logic.flags_changed(key(KVK_COMMAND, L_CONTROL | L_OPTION | L_COMMAND));
        assert_eq!(desktop.told(), ["back"], "the chord");
        assert_eq!(logic.guest.take_hold(), Some(Hold::Unlock((1040.0, 350.0))));
        assert!(!logic.guest.is_away());
        logic.button_up(BUTTON_LEFT, &at((1040.0, 350.0)));
        assert!(
            desktop.told().is_empty(),
            "the button's end is the window's"
        );
    }
}
