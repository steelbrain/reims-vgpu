//! What a host gives a display's window: its flags and the callbacks that carry the window's
//! input to the host.
//!
//! Every callback runs on the window's UI thread, one at a time across every window of the
//! process, in the order the events arrived. On macOS that is the process's main thread, the one
//! AppKit runs on; none may block there: the main thread is the host's too (QEMU's parks there in
//! its run loop), and a callback that waits for something the host's main thread would do never
//! returns. On Linux it is the library's own `reims-vgpu.ui`, where SDL runs: a callback that
//! blocks holds every window's events and their changes, until it returns.

use std::sync::Arc;

use crate::geometry::Shape;

/// The left button, in a [`PointerFn`]'s `buttons`.
pub const BUTTON_LEFT: u32 = 1 << 0;
/// The right button.
pub const BUTTON_RIGHT: u32 = 1 << 1;
/// The middle button (the host's third).
pub const BUTTON_MIDDLE: u32 = 1 << 2;
/// The first side button (the host's fourth, "back").
pub const BUTTON_SIDE: u32 = 1 << 3;
/// The second side button (the host's fifth, "forward").
pub const BUTTON_EXTRA: u32 = 1 << 4;

/// `(x, y, width, height, buttons)`: the pointer is at `(x, y)` in the guest's pixels, in a
/// mode `width` by `height`, with the `BUTTON_*` bits of the buttons held. `x` is below `width`
/// and `y` below `height`: a pointer outside the image holds at its nearest edge.
pub type PointerFn = Arc<dyn Fn(u16, u16, u16, u16, u32) + Send + Sync>;
/// Where a scroll event is in the gesture it belongs to, in a [`ScrollFn`]: `NSEvent.phase`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScrollPhase {
    /// In no gesture: a notched wheel, a device that reports no phases, or momentum scrolling.
    #[default]
    None,
    /// Fingers touched the trackpad, and may scroll.
    MayBegin,
    /// The gesture's first scroll.
    Began,
    /// The gesture scrolled on, or its fingers held still (`NSEventPhaseStationary`).
    Changed,
    /// The fingers lifted: momentum scrolling may follow.
    Ended,
    /// The gesture ended without scrolling on, as when fingers that may have begun lift.
    Cancelled,
}

/// Where a scroll event is in the momentum scrolling that follows a gesture, in a [`ScrollFn`]:
/// `NSEvent.momentumPhase`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MomentumPhase {
    /// Not momentum scrolling.
    #[default]
    None,
    /// The first event of momentum scrolling.
    Began,
    /// Momentum scrolling went on.
    Changed,
    /// Momentum scrolling stopped.
    Ended,
}

/// A scroll event, smoothly and as wheel notches, for a [`ScrollFn`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScrollEvent {
    /// The distance up (away from the person), in 1/256 of the host's point: the device's own
    /// direction, so the guest's scrolling setting applies. A notched wheel's event is its lines
    /// at 10 points each, and so is every event of a host that reports lines (SDL's, on Linux
    /// and Windows).
    pub dy: i32,
    /// The distance left, as `dy`.
    pub dx: i32,
    /// Where the event is in its gesture.
    pub phase: ScrollPhase,
    /// Where the event is in the momentum scrolling after its gesture.
    pub momentum: MomentumPhase,
    /// `(dy, dx)`: the event as wheel notches, for a guest that takes no smooth scrolling.
    pub notches: (i32, i32),
}

/// Smooth scrolling, as a trackpad gives it, with the phases of its gesture.
pub type ScrollFn = Arc<dyn Fn(ScrollEvent) + Send + Sync>;
/// `(usage, down)`: a key of the USB HID keyboard page (0x07) went down or up. The guest's own
/// key repeat applies: a held key is one down.
pub type KeyFn = Arc<dyn Fn(u16, bool) + Send + Sync>;
/// The person closed the window, or chose Quit, and chose Turn Off at the question the window asks
/// first (`crate::close`): the host ends the VM.
pub type CloseFn = Arc<dyn Fn() + Send + Sync>;
/// The person chose Resume where the VM waits for room on the host's disk
/// ([`vm_disk_full`](crate::vm_disk_full)): the host runs the VM again, and tells the library where
/// it stops again.
pub type ResumeFn = Arc<dyn Fn() + Send + Sync>;

/// Where a drag in a window goes past its image's edges: onto the guest's other
/// displays, as the guest arranges them, through their own windows' pointers
/// ([`WindowCallbacks::beyond`], [`crate::beyond`]). Its calls run on the window's UI thread, as
/// the callbacks do.
pub trait PointerBeyond: Send + Sync {
    /// Whether another of the guest's displays lies past the window's display's edge toward
    /// `outward` (across, then down: each -1, 0 or 1; both for a corner), at the row or column of
    /// its pixel `at` of `mode`.
    fn adjoins(&self, at: (u16, u16), mode: (u16, u16), outward: (i8, i8)) -> bool;
    /// The dragging pointer, at the window's pixel `at` of `mode`, within reach of an edge
    /// another display meets ([`crate::beyond::REACH`]), leaves the window for the guest's
    /// desktop, from that pixel: from now on its moves go to [`Self::moved`], until
    /// [`Self::come_back`]. Whether it went: where not, it stays the window's.
    fn leave(&self, at: (u16, u16), mode: (u16, u16)) -> bool;
    /// The pointer gone past the edge moved by `by`, in pixels of the mode it left the window's
    /// display in, with the `BUTTON_*` `buttons` held: it goes on to the guest, over whichever
    /// display it lands on, through that display's window ([`crate::Window::pointer_from_beyond`]).
    /// Where it landed.
    fn moved(&self, by: (f64, f64), buttons: u32) -> Landed;
    /// The pointer is the window's again.
    fn come_back(&self);
    /// The drag that took the pointer past the edge ended there, its last button up
    /// ([`crate::beyond::Beyond::dropped`]): the pointer is the window's again, and the host's
    /// pointer goes to the guest's cursor, through the window of the display the cursor is on
    /// ([`crate::Window::pointer_dropped_from_beyond`]), so that the two agree. By default only
    /// [`Self::come_back`].
    fn dropped(&self) {
        self.come_back();
    }
}

impl std::fmt::Debug for dyn PointerBeyond {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PointerBeyond")
    }
}

/// The guest's own relative pointing device, a mouse, which the host's pointer over a window drives
/// while the guest hides its cursor, as a game does that turns its camera by the mouse's motion
/// ([`WindowCallbacks::motion`], [`crate::game`]): the reims-graphics device's `POINTER_MOTION`.
/// Its calls run on the window's UI thread, as the callbacks do.
pub trait PointerMotion: Send + Sync {
    /// How long, in nanoseconds, the guest has hidden its cursor on every display it sees,
    /// where it takes motion; `None` where it shows it on one, or takes none.
    fn hidden_for(&self) -> Option<u64>;
    /// Counts, from now, the time the guest answers, until it has for `ns` nanoseconds
    /// ([`Self::settled`]) or shows its cursor. It is asked at a hide's first move.
    fn settle(&self, ns: u64);
    /// Whether the guest, its cursor hidden all the while, has answered for the time the last
    /// [`Self::settle`] asked for: a guest that stands still hides its cursor for longer than it
    /// means to.
    fn settled(&self) -> bool;
    /// The pointer drives the guest's mouse no longer: the distances of [`Self::moved`]'s the guest
    /// has yet to be sent are forgotten, and each press and release still goes, so the guest's
    /// cursor stays where the pointer puts it.
    fn end(&self);
    /// How long, in nanoseconds, the guest has taken nothing while there was motion of
    /// [`Self::moved`]'s for it to take; 0 where it takes what it is sent.
    fn unanswered_for(&self) -> u64;
    /// The host's pointing device moved by `by` of its counts, unaccelerated, right then down,
    /// turned its wheel `wheel` notches up, and holds the `BUTTON_*` `buttons` after it: the
    /// guest's mouse does the same. Whether the guest took it.
    fn moved(&self, by: (i32, i32), wheel: i32, buttons: u32) -> bool;
    /// The wheel or a trackpad scrolled, in a game or not. Where the guest's own devices take
    /// scrolling (all of it in an x86-64 guest, whose tablet has no sideways wheel, and a wheel's
    /// notches in an arm64 one: the reims-graphics device's `SCROLL` and `SCROLL_STEP`), they
    /// scroll, and the host's callbacks hear nothing of it. Whether they took it.
    fn scrolled(&self, scroll: GuestScroll) -> bool {
        let _ = scroll;
        false
    }
    /// The person pressed a key or a button: what the guest still glides of the wheel's notches
    /// ([`GuestScroll::glide`]) ends.
    fn end_glide(&self) {}
    /// The host has a touchpad whose gestures the window can tell ([`Self::touched`]): the guest
    /// makes its trackpad for them. Whether the guest's device was there to be told.
    fn has_touchpad(&self) -> bool {
        true
    }
    /// Whether the guest has a trackpad of its own to put fingers on ([`Self::touched`]).
    fn takes_touches(&self) -> bool {
        false
    }
    /// The fingers of a gesture on the host's touchpad were at `fingers` on the guest's trackpad at
    /// `time_us`, on a clock of the window's in microseconds that wraps, or 0 for now, or have lifted
    /// where there are none: the guest's macOS makes of them what it makes of any trackpad's,
    /// scrolling among it. Whether the guest took them.
    fn touched(&self, fingers: &[GuestTouch], time_us: u32) -> bool {
        let _ = (fingers, time_us);
        false
    }
}

/// A finger on the guest's trackpad ([`PointerMotion::touched`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestTouch {
    /// Which finger it is, from its touch to its lift.
    pub finger: u32,
    /// Its place right of the trackpad's middle, in 1/100 mm, at most
    /// [`TOUCH_HALF_WIDTH`](crate::TOUCH_HALF_WIDTH) either way.
    pub x: i32,
    /// Its place above the middle (away from the person), at most
    /// [`TOUCH_HALF_HEIGHT`](crate::TOUCH_HALF_HEIGHT).
    pub y: i32,
}

/// A scroll for the guest's own devices ([`PointerMotion::scrolled`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestScroll {
    /// `(up, left)`, the device's own direction: the wheel's notches, or, where `precise`, a
    /// precise device's (a trackpad's) distance in 1/256 point.
    pub delta: (i32, i32),
    /// Whether it is a precise device's.
    pub precise: bool,
    /// Whether the notches are lines the host accelerated itself, as a Mac's are: a guest whose
    /// tablet takes distances leaves them to it.
    pub accelerated: bool,
    /// Whether the notches glide, over a few of the guest's frames; else they turn the guest's
    /// wheel whole, which an app that gives a notch with a modifier key held a meaning of its own
    /// (a zoom) counts.
    pub glide: bool,
    /// Where a precise device's event is in its gesture.
    pub phase: ScrollPhase,
    /// Where it is in the momentum scrolling after it.
    pub momentum: MomentumPhase,
    /// The gesture ended and the host gives it no momentum: the guest coasts on from it. `delta` is
    /// then the speed the fingers lifted at, in 1/256 point a second, and no distance.
    pub coast: bool,
}

impl std::fmt::Debug for dyn PointerMotion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PointerMotion")
    }
}

/// Where a drag gone past the image's edge landed ([`PointerBeyond::moved`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Landed {
    /// Over the window's own display, at the pixel `at` of `mode` (the display's), sent already.
    Here {
        /// The pixel.
        at: (u16, u16),
        /// The mode it is of.
        mode: (u16, u16),
    },
    /// Over another display.
    Elsewhere,
    /// Nowhere: the guest's desktop let it go (the guest reset its device); the window takes it
    /// back.
    Lost,
}

/// A window's callbacks, each on the UI thread (the module doc). `None` is a callback the host does not give:
/// that input goes nowhere.
#[derive(Clone, Default)]
pub struct WindowCallbacks {
    /// The clipboard shared by all displays of this VM.
    pub clipboard: Option<Arc<dyn crate::clipboard::Listener>>,
    /// The pointer moved, or a button went down or up.
    pub pointer: Option<PointerFn>,
    /// A key went down or up.
    pub key: Option<KeyFn>,
    /// The window was closed.
    pub close: Option<CloseFn>,
    /// The wheel or a trackpad scrolled, smoothly and as notches. It hears nothing of what the
    /// guest's own devices take ([`PointerMotion::scrolled`]).
    pub scroll: Option<ScrollFn>,
    /// Where a drag goes past the image's edges, onto the guest's other displays. Without it, the
    /// drag is held at the image's edges. Taken by the SDL window on Linux and Windows and by the
    /// macOS window.
    pub beyond: Option<Arc<dyn PointerBeyond>>,
    /// The guest's own mouse, which the host's pointer drives while the guest hides its cursor
    /// ([`crate::game`]). Without it, the pointer stays the host's absolute one. Taken by the SDL
    /// window on Linux and Windows and by the macOS window.
    pub motion: Option<Arc<dyn PointerMotion>>,
    /// The host runs the VM again. A host that says its disk is full gives it.
    pub resume: Option<ResumeFn>,
}

impl std::fmt::Debug for WindowCallbacks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowCallbacks")
            .field("clipboard", &self.clipboard.is_some())
            .field("pointer", &self.pointer.is_some())
            .field("key", &self.key.is_some())
            .field("close", &self.close.is_some())
            .field("scroll", &self.scroll.is_some())
            .field("beyond", &self.beyond.is_some())
            .field("motion", &self.motion.is_some())
            .field("resume", &self.resume.is_some())
            .finish()
    }
}

/// A display's window.
#[derive(Clone, Debug, Default)]
pub struct WindowConfig {
    /// The mode the display offers the guest first, `None` leaving it to the display. The
    /// window does not read it: the display tells it the mode it offers
    /// ([`Window::offered_mode`](crate::Window::offered_mode)), which the window opens sized for
    /// until the guest sets one.
    pub mode: Option<(u16, u16)>,
    /// The shape the window keeps, where it keeps one (the resolution setting's `16:9`,
    /// [`Shape`]): every size the person drags it to is a whole number of the shape's steps, so
    /// the guest is offered the window's pixels whole and the image fills it, and a size the
    /// system picks shows the largest size of whole steps inside it, centred. `None`: the window
    /// resizes freely.
    pub shape: Option<Shape>,
    /// The callbacks.
    pub callbacks: WindowCallbacks,
}
