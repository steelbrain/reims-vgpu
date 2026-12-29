//! A graphics device's window, as the device's last reference ends it ([`WindowLink`]), its
//! pointer as it moves the guest's tablet ([`tell_tablet`]) and tells the guest which display it
//! is over ([`tell_pointer`]), its captured
//! pointer as it goes past the image's edge onto the guest's other displays ([`Desktop`]), and as
//! it drives the guest's own mouse while the guest hides its cursor ([`give_motion`]).

use std::sync::{Arc, OnceLock, Weak};

use reims_vgpu_graphics::wire::{
    RGFX_POINTER_BUTTON_EXTRA, RGFX_POINTER_BUTTON_LEFT, RGFX_POINTER_BUTTON_MIDDLE,
    RGFX_POINTER_BUTTON_RIGHT, RGFX_POINTER_BUTTON_SIDE, RGFX_SCROLL_PHASE_BEGAN,
    RGFX_SCROLL_PHASE_CANCELLED, RGFX_SCROLL_PHASE_CHANGED, RGFX_SCROLL_PHASE_ENDED,
    RGFX_SCROLL_PHASE_MAY_BEGIN, RGFX_SCROLL_PHASE_NONE, RGFX_TOUCH_HALF_HEIGHT,
    RGFX_TOUCH_HALF_WIDTH,
};
use reims_vgpu_graphics::{PointerLink, ScrollStep, Spot, Touch};
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_window::{
    BUTTON_EXTRA, BUTTON_LEFT, BUTTON_MIDDLE, BUTTON_RIGHT, BUTTON_SIDE, GuestScroll, GuestTouch,
    Landed, MomentumPhase, PointerBeyond, PointerMotion, ScrollPhase, TOUCH_HALF_HEIGHT,
    TOUCH_HALF_WIDTH, Window, WindowConfig,
};

use crate::entry;

// The window's buttons are `POINTER_OVER`'s, bit for bit.
const _: () = assert!(
    BUTTON_LEFT == RGFX_POINTER_BUTTON_LEFT
        && BUTTON_RIGHT == RGFX_POINTER_BUTTON_RIGHT
        && BUTTON_MIDDLE == RGFX_POINTER_BUTTON_MIDDLE
        && BUTTON_SIDE == RGFX_POINTER_BUTTON_SIDE
        && BUTTON_EXTRA == RGFX_POINTER_BUTTON_EXTRA
);

/// Has display `display`'s window, `config`'s, tell the device each time its pointer moves the
/// guest's tablet ([`PointerLink::tablet_moved`]), on a device of any number of displays, once the
/// device is made (`link`): a guest that reports where its hidden cursor goes is asked where it
/// went while it hides it, and only a hide whose hidden cursor follows the tablet counts as a
/// game's (docs/graphics-kext/design.md, "The hidden cursor's place"). Given before
/// [`tell_pointer`], so an event that one holds back from the tablet tells nothing. A window with
/// no pointer callback moves no tablet.
pub(crate) fn tell_tablet(
    config: &mut WindowConfig,
    display: u32,
    link: &Arc<OnceLock<PointerLink>>,
) {
    let Some(pointer) = config.callbacks.pointer.take() else {
        return;
    };
    let link = Arc::clone(link);
    config.callbacks.pointer = Some(Arc::new(move |x, y, width, height, buttons| {
        if let Some(link) = link.get() {
            link.tablet_moved(display);
        }
        pointer(x, y, width, height, buttons);
    }));
}

/// Has the pointer of display `display`'s window, `config`'s, tell the guest which display it is
/// over: each of its events tells the device, through `link` once the device is made, that the
/// host's pointer is over display `display` at the event's point with its buttons
/// ([`PointerLink::pointer_at`]), before the event goes to the host's callback, which moves the
/// guest's pointing device. The guest scales the one USB tablet over the display its cursor is
/// on, so a window's pointer reaches its own display once the guest has moved its cursor there
/// (docs/graphics-kext/design.md, "Multiple displays", X1): until then, for up to a second, the
/// device holds the event back from the host, but for one whose buttons changed, so the tablet
/// never puts the cursor at the event's spot of the display it is still on. A window with no
/// pointer callback has nothing to tell.
pub(crate) fn tell_pointer(
    config: &mut WindowConfig,
    display: u32,
    link: &Arc<OnceLock<PointerLink>>,
) {
    let Some(pointer) = config.callbacks.pointer.take() else {
        return;
    };
    let link = Arc::clone(link);
    config.callbacks.pointer = Some(Arc::new(move |x, y, width, height, buttons| {
        let goes_on = link
            .get()
            .is_none_or(|link| link.pointer_at(display, i32::from(x), i32::from(y), buttons));
        if goes_on {
            pointer(x, y, width, height, buttons);
        }
    }));
}

/// Has a window, `config`'s, drive the guest's own mouse with its pointer while the guest
/// hides its cursor (docs/graphics-kext/design.md, "A pointer for games"), and scroll the guest's
/// devices that scroll ("Scrolling"): through `link`, once the device is made, the device's
/// `POINTER_MOTION` and `SCROLL`, which a guest that took them hands its devices.
/// A window with no pointer callback gives the guest no pointer, and so no mouse either.
pub(crate) fn give_motion(config: &mut WindowConfig, link: &Arc<OnceLock<PointerLink>>) {
    if config.callbacks.pointer.is_none() {
        return;
    }
    config.callbacks.motion = Some(Arc::new(GuestMouse {
        link: Arc::clone(link),
    }));
}

/// The guest's own mouse, through the device's link once it is made ([`give_motion`]).
struct GuestMouse {
    /// The device's link.
    link: Arc<OnceLock<PointerLink>>,
}

impl PointerMotion for GuestMouse {
    fn hidden_for(&self) -> Option<u64> {
        self.link.get()?.cursor_hidden_for()
    }

    fn settle(&self, ns: u64) {
        if let Some(link) = self.link.get() {
            link.settle(ns);
        }
    }

    fn settled(&self) -> bool {
        self.link.get().is_some_and(PointerLink::settled)
    }

    fn end(&self) {
        if let Some(link) = self.link.get() {
            link.end_motion();
        }
    }

    fn unanswered_for(&self) -> u64 {
        self.link.get().map_or(0, PointerLink::unanswered_for)
    }

    fn moved(&self, by: (i32, i32), wheel: i32, buttons: u32) -> bool {
        self.link
            .get()
            .is_some_and(|link| link.motion(by.0, by.1, wheel, buttons))
    }

    /// The device's `SCROLL` or `SCROLL_STEP` (docs/graphics-kext/design.md, "Scrolling"), whose
    /// sideways is to the right where the window's is to the left.
    fn scrolled(&self, scroll: GuestScroll) -> bool {
        let (up, left) = scroll.delta;
        let delta = (up, left.saturating_neg());
        let (notches, fine) = if scroll.precise {
            ((0, 0), delta)
        } else {
            (delta, (0, 0))
        };
        self.link.get().is_some_and(|link| {
            link.scroll(ScrollStep {
                notches,
                fine,
                accelerated: scroll.accelerated,
                glide: scroll.glide,
                end: false,
                coast: scroll.coast,
                phase: match scroll.phase {
                    ScrollPhase::None => RGFX_SCROLL_PHASE_NONE,
                    ScrollPhase::MayBegin => RGFX_SCROLL_PHASE_MAY_BEGIN,
                    ScrollPhase::Began => RGFX_SCROLL_PHASE_BEGAN,
                    ScrollPhase::Changed => RGFX_SCROLL_PHASE_CHANGED,
                    ScrollPhase::Ended => RGFX_SCROLL_PHASE_ENDED,
                    ScrollPhase::Cancelled => RGFX_SCROLL_PHASE_CANCELLED,
                },
                momentum: match scroll.momentum {
                    MomentumPhase::None => RGFX_SCROLL_PHASE_NONE,
                    MomentumPhase::Began => RGFX_SCROLL_PHASE_BEGAN,
                    MomentumPhase::Changed => RGFX_SCROLL_PHASE_CHANGED,
                    MomentumPhase::Ended => RGFX_SCROLL_PHASE_ENDED,
                },
            })
        })
    }

    fn end_glide(&self) {
        if let Some(link) = self.link.get() {
            link.end_glide();
        }
    }

    fn has_touchpad(&self) -> bool {
        self.link.get().is_some_and(PointerLink::has_touchpad)
    }

    fn takes_touches(&self) -> bool {
        self.link.get().is_some_and(PointerLink::takes_touches)
    }

    /// The device's `TOUCHES` (docs/graphics-kext/design.md, "The guest's trackpad").
    fn touched(&self, fingers: &[GuestTouch], time_us: u32) -> bool {
        let fingers: Vec<Touch> = fingers
            .iter()
            .map(|&GuestTouch { finger, x, y }| Touch { finger, x, y })
            .collect();
        self.link
            .get()
            .is_some_and(|link| link.touches(&fingers, time_us))
    }
}

/// The window puts a finger where the device takes it: on the one trackpad.
const _: () = assert!(
    TOUCH_HALF_WIDTH == RGFX_TOUCH_HALF_WIDTH && TOUCH_HALF_HEIGHT == RGFX_TOUCH_HALF_HEIGHT
);

/// The guest's desktop, as a device of several displays' windows carry a drag's pointer across
/// it (docs/graphics-kext/design.md, "Multiple displays", "A drag across displays"): the device,
/// which knows where the guest placed each display (`DISPLAY_BOUNDS`) and where the pointer is on
/// it ([`PointerLink::leave`]), and each display's window, through whose pointer (and so through
/// [`tell_pointer`]'s `POINTER_OVER`) the pointer goes to the guest wherever it lands.
pub(crate) struct Desktop {
    /// The device's link, once it is made.
    link: Arc<OnceLock<PointerLink>>,
    /// Each display's window, by its id, once they are made: `None` for a display without one,
    /// and for one unplugged.
    windows: Mutex<Vec<Option<Weak<Window>>>>,
    /// Where the drag's pointer last landed while away, until it comes back or drops: the
    /// display whose window puts the host's pointer over it at the drag's end
    /// ([`PointerBeyond::dropped`]).
    landed: Mutex<Option<Spot>>,
    /// The drops handed to a display's window, for the tests' look at them.
    #[cfg(test)]
    pub(crate) handed: Mutex<Vec<Spot>>,
}

impl Desktop {
    /// The desktop over the device that `link` will name.
    pub(crate) fn new(link: Arc<OnceLock<PointerLink>>) -> Arc<Desktop> {
        Arc::new(Desktop {
            link,
            windows: Mutex::new(Vec::new()),
            landed: Mutex::new(None),
            #[cfg(test)]
            handed: Mutex::new(Vec::new()),
        })
    }

    /// The displays' windows, display `i`'s at `i`.
    pub(crate) fn set_windows(&self, windows: Vec<Option<Weak<Window>>>) {
        *self.windows.lock() = windows;
    }

    /// Display `display`'s window, opened at its plug, or `None` at its unplug.
    pub(crate) fn set_window(&self, display: usize, window: Option<Weak<Window>>) {
        if let Some(at) = self.windows.lock().get_mut(display) {
            *at = window;
        }
    }

    /// Display `display`'s window's side of the desktop, which `config` takes as its
    /// [`PointerBeyond`].
    pub(crate) fn give(self: &Arc<Self>, config: &mut WindowConfig, display: u32) {
        config.callbacks.beyond = Some(Arc::new(DisplayBeyond {
            desktop: Arc::clone(self),
            display,
        }));
    }

    /// Display `display`'s window, while it lives.
    fn window(&self, display: u32) -> Option<Arc<Window>> {
        let windows = self.windows.lock();
        windows.get(display as usize)?.as_ref()?.upgrade()
    }
}

/// One display's window's side of the [`Desktop`].
struct DisplayBeyond {
    /// The desktop.
    desktop: Arc<Desktop>,
    /// The display's id.
    display: u32,
}

impl PointerBeyond for DisplayBeyond {
    fn adjoins(&self, at: (u16, u16), mode: (u16, u16), outward: (i8, i8)) -> bool {
        self.desktop
            .link
            .get()
            .is_some_and(|link| link.adjoins(self.display, at, mode, outward))
    }

    fn leave(&self, at: (u16, u16), mode: (u16, u16)) -> bool {
        self.desktop
            .link
            .get()
            .is_some_and(|link| link.leave(self.display, at, mode))
    }

    fn moved(&self, by: (f64, f64), buttons: u32) -> Landed {
        let Some(spot) = self
            .desktop
            .link
            .get()
            .and_then(|link| link.away_moved(by.0, by.1))
        else {
            *self.desktop.landed.lock() = None;
            return Landed::Lost;
        };
        *self.desktop.landed.lock() = Some(spot);
        if let Some(window) = self.desktop.window(spot.display) {
            window.pointer_from_beyond(spot.x, spot.y, spot.width, spot.height, buttons);
        }
        if spot.display == self.display {
            Landed::Here {
                at: (spot.x, spot.y),
                mode: (spot.width, spot.height),
            }
        } else {
            Landed::Elsewhere
        }
    }

    fn come_back(&self) {
        *self.desktop.landed.lock() = None;
        if let Some(link) = self.desktop.link.get() {
            link.come_back();
        }
    }

    /// As [`Self::come_back`], and the window of the display where the drag last landed puts the
    /// host's pointer over the guest's cursor there.
    fn dropped(&self) {
        let landed = self.desktop.landed.lock().take();
        if let Some(link) = self.desktop.link.get() {
            link.come_back();
        }
        let Some(spot) = landed else {
            return;
        };
        #[cfg(test)]
        self.desktop.handed.lock().push(spot);
        if let Some(window) = self.desktop.window(spot.display) {
            window.pointer_dropped_from_beyond(spot.x, spot.y, spot.width, spot.height);
        }
    }
}

/// A device's window, as every reference to the device shares it: its drop, at the device's last
/// reference, is the window's end ([`Window::close`]).
pub(crate) struct WindowLink {
    window: Arc<Window>,
}

impl WindowLink {
    /// The link to `window`, which closes it when it drops.
    pub(crate) fn new(window: Arc<Window>) -> WindowLink {
        WindowLink { window }
    }

    /// The window, held weakly: the [`Desktop`]'s hold, which keeps it alive no longer.
    pub(crate) fn weak(&self) -> Weak<Window> {
        Arc::downgrade(&self.window)
    }
}

impl Drop for WindowLink {
    /// Closes the window, as an entry: it waits for nothing, and what the window lets go of here
    /// (the host's window callbacks, the sink) is released on this thread.
    fn drop(&mut self) {
        entry::run(|| self.window.close());
    }
}
