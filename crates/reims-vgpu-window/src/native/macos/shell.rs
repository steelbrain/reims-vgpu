//! A display's `NSWindow`, on the main thread: where it opens, how it looks, its delegate, and
//! its end. The windows open are kept here, by the [`Window`]'s id, for the main thread alone.
//!
//! **The screen.** A window opens on the `NSScreen` whose `deviceDescription["NSScreenNumber"]`
//! is the CoreGraphics display [`screens::screen_for_port`] picks for the display's port, else on
//! `NSScreen.mainScreen`. A borderless window tells its display the screen it fills at its
//! opening and when the screens change. A titled one's display offers the rate of the screen it
//! opens on until AppKit says the window is on another (`windowDidChangeScreen:`) or the screens
//! change, when the window tells it the screen AppKit has it on (`NSWindow.screen`), whose rate
//! the display offers from then on.
//!
//! **Windowed** (the default): titled, closable, miniaturizable and resizable, and able to go
//! full screen. Its content is the guest's mode, else the
//! first mode the display offers, else 1920×1080, at one guest pixel per host point (on a Retina
//! screen a guest pixel is two screen pixels each way, scaled on the GPU), shrunk to fit the
//! screen's visible area less the title bar ([`geometry::initial_content_size`]), centred there.
//! A display offers its modes when it is made, before its window opens, and the guest sets a
//! mode later, so a window opens at the mode offered first. A window whose top left would be
//! another windowed window's moves 24 points right and down, made smaller, its ratio kept, where
//! it would leave the visible area, but not below [`MIN_CONTENT`] ([`cascade`]).
//!
//! Until the person resizes it (an edge, tiling, zoom, full screen), a windowed window follows
//! the guest's mode: each mode change resizes its content as the window would open on its
//! current screen, keeping the frame's top left corner, then moves the frame inside the
//! screen's visible area, its top edge on it ([`geometry::resized_frame`]), and off another
//! windowed window's top left as it would open. The guest's first modes (at boot, then at login
//! under a saved setting) can differ from the one offered first, and a window that kept its size
//! would show the guest scaled. Once the person has sized it, a mode change re-fits the image
//! and the window keeps its size.
//!
//! **Borderless** (`REIMS_VGPU_WINDOW_BORDERLESS=1`): each window fills its screen's whole frame,
//! and the view fits the image inside the screen's safe area (below a camera housing). The
//! window is a titled one made to look borderless (a full-size content view, a transparent title
//! bar with no title and no buttons, not movable): on macOS 26.3 and later a window without a
//! title bar may let clicks through to what is behind it, and a titled one takes keys and clicks.
//! Its title bar's views are hidden, so a click at the screen's top edge reaches the view. The
//! window keeps its frame where AppKit would move it below the menu bar
//! (`constrainFrameRect:toScreen:`). While the application is active the Dock and the menu bar
//! hide (`presentationOptions`, which apply only while it is frontmost). When the screens change,
//! each borderless window fills its screen again, or the main screen while its own is gone.
//!
//! **The delegate.** Closing the window (its close button) lets its input go and asks the person,
//! in a sheet on the window (`super::alert`), whether to turn the VM off; Turn Off tells the host,
//! which ends the VM ([`answered`]). The window stays open either way: it closes when the display
//! is released ([`close()`]), which takes an open question's sheet off first. Losing key status
//! releases the input. Any resize the library did not make is the person's sizing, which ends
//! the following of the guest's mode: tiling, Stage Manager and window managers set the frame
//! with no other sign. A live resize's start, a zoom and entering full screen mark it before
//! their first resize. Entering full screen and leaving it, or failing to enter it, tell the view,
//! which leaves the window's style alone in between. The window's occlusion tells the render thread whether to draw, and its
//! backing scale and screen lay the view out again.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSApplicationPresentationOptions, NSBackingStoreType, NSResponder, NSScreen, NSWindow,
    NSWindowButton, NSWindowCollectionBehavior, NSWindowDelegate, NSWindowStyleMask,
    NSWindowTitleVisibility,
};
use objc2_foundation::{
    NSNotification, NSNumber, NSObject, NSObjectProtocol, NSPoint, NSRect, NSSize, ns_string,
};
use reims_vgpu_vulkan::core::rt::enter_ours;
use reims_vgpu_vulkan::os::msg;

use super::alert;
use super::main_thread::{MainOnly, responds, shared_app};
use super::view::{DisplayView, key_view};
use crate::close::{self, Answer, Step};
use crate::geometry::{self, Insets, Rect, Shape};
use crate::handle::Window;
use crate::screens;

/// The guest's mode a window is sized for before the guest sets one or the display offers one.
const DEFAULT_MODE: (u16, u16) = (1920, 1080);

/// The smallest a windowed window's content may be made, in points.
pub(crate) const MIN_CONTENT: NSSize = NSSize::new(320.0, 200.0);

/// A window's `NSWindow` state.
#[derive(Debug)]
pub(crate) struct WindowIvars {
    /// Whether the window is borderless (module doc).
    borderless: bool,
}

define_class!(
    /// A display's `NSWindow` (module doc): it can always become key and main, and a borderless
    /// one keeps the frame it is given.
    // SAFETY:
    // - NSWindow has no subclassing requirements for these overrides.
    // - The window does not implement `Drop`.
    #[unsafe(super(NSWindow, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = WindowIvars]
    pub(crate) struct DisplayWindow;

    impl DisplayWindow {
        #[unsafe(method(canBecomeKeyWindow))]
        fn can_become_key_window(&self) -> bool {
            let _env = enter_ours();
            true
        }

        #[unsafe(method(canBecomeMainWindow))]
        fn can_become_main_window(&self) -> bool {
            let _env = enter_ours();
            true
        }

        #[unsafe(method(constrainFrameRect:toScreen:))]
        fn constrain_frame_rect(&self, frame: NSRect, screen: Option<&NSScreen>) -> NSRect {
            let _env = enter_ours();
            if self.ivars().borderless {
                return frame;
            }
            // SAFETY: `constrainFrameRect:toScreen:` takes an NSRect and an optional screen and
            // returns an NSRect.
            msg::get("constrainFrameRect:toScreen:", || unsafe {
                msg_send![super(self), constrainFrameRect: frame, toScreen: screen]
            })
        }
    }

    unsafe impl NSObjectProtocol for DisplayWindow {}
);

impl DisplayWindow {
    /// A window with content at `content` (screen coordinates) of `style`, released only by its
    /// references (never by its own close).
    fn new(
        mtm: MainThreadMarker,
        content: NSRect,
        style: NSWindowStyleMask,
        borderless: bool,
    ) -> Retained<DisplayWindow> {
        // SAFETY: `initWithContentRect:styleMask:backing:defer:` is one of NSWindow's
        // designated initializers, with these argument types.
        let window: Retained<DisplayWindow> =
            msg::get("initWithContentRect:styleMask:backing:defer:", || unsafe {
                let this = DisplayWindow::alloc(mtm).set_ivars(WindowIvars { borderless });
                msg_send![
                    super(this),
                    initWithContentRect: content,
                    styleMask: style,
                    backing: NSBackingStoreType::Buffered,
                    defer: false
                ]
            });
        // SAFETY: the window is released only through its `Retained`s, never by its own close,
        // so none of them is left dangling.
        msg::get("setReleasedWhenClosed:", || unsafe {
            window.setReleasedWhenClosed(false);
        });
        window
    }
}

/// A window delegate's state.
pub(crate) struct DelegateIvars {
    /// The window's view.
    view: Retained<DisplayView>,
    /// Whether the window is borderless.
    borderless: bool,
    /// Whether the person has resized the window: from then on it keeps its size when the
    /// guest's mode changes (module doc).
    sized_by_person: Cell<bool>,
    /// The library is resizing the window ([`follow`]): the resize is not the person's.
    resizing: Cell<bool>,
    /// The shape a windowed window keeps, where it keeps one ([`shaped_content`]).
    shape: Option<Shape>,
}

define_class!(
    /// A display window's delegate (module doc).
    // SAFETY:
    // - NSObject has no subclassing requirements.
    // - The delegate does not implement `Drop`.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = DelegateIvars]
    pub(crate) struct WindowDelegate;

    unsafe impl NSObjectProtocol for WindowDelegate {}

    unsafe impl NSWindowDelegate for WindowDelegate {
        /// The window stays: the person is asked whether to turn the VM off, Turn Off has the
        /// host end it, and the display's release closes the window.
        #[unsafe(method(windowShouldClose:))]
        fn window_should_close(&self, _sender: &NSWindow) -> bool {
            let _env = enter_ours();
            self.ivars().view.close_requested();
            false
        }

        /// A borderless window keeps its screen's frame. A windowed one zooms, which is the
        /// person's sizing: the green button with ⌥, a double click on the title bar, or
        /// Window ▸ Zoom.
        #[unsafe(method(windowShouldZoom:toFrame:))]
        fn window_should_zoom(&self, _window: &NSWindow, _frame: NSRect) -> bool {
            let _env = enter_ours();
            self.person_sized("zoom");
            !self.ivars().borderless
        }

        /// The person started dragging an edge or a corner.
        #[unsafe(method(windowWillStartLiveResize:))]
        fn window_will_start_live_resize(&self, _notification: &NSNotification) {
            let _env = enter_ours();
            self.person_sized("live resize");
        }

        #[unsafe(method(windowWillEnterFullScreen:))]
        fn window_will_enter_full_screen(&self, _notification: &NSNotification) {
            let _env = enter_ours();
            self.person_sized("full screen");
        }

        #[unsafe(method(windowDidBecomeKey:))]
        fn window_did_become_key(&self, _notification: &NSNotification) {
            let _env = enter_ours();
            self.ivars().view.focus_gained();
        }

        #[unsafe(method(windowDidResignKey:))]
        fn window_did_resign_key(&self, _notification: &NSNotification) {
            let _env = enter_ours();
            self.ivars().view.focus_lost();
        }

        #[unsafe(method(windowDidChangeOcclusionState:))]
        fn window_did_change_occlusion_state(&self, _notification: &NSNotification) {
            let _env = enter_ours();
            self.ivars().view.occlusion_changed();
        }

        /// A windowed window that keeps a shape takes whole steps of it alone: the size a resize
        /// asks, by the person's drag, a zoom or a tiling, is made the largest of whole steps
        /// inside it, led by the side the drag moves ([`shaped_content`]). AppKit lays the window
        /// out at the size answered. A window in full screen keeps the screen's size.
        #[unsafe(method(windowWillResize:toSize:))]
        fn window_will_resize(&self, window: &NSWindow, frame_size: NSSize) -> NSSize {
            let _env = enter_ours();
            let ivars = self.ivars();
            match ivars.shape {
                Some(shape) if !ivars.borderless && !in_full_screen(window) => {
                    shaped_frame_size(window, frame_size, shape)
                }
                _ => frame_size,
            }
        }

        /// The window moved to a screen of another backing scale: it lays out again, and one
        /// that keeps a shape takes the largest whole steps of it inside its content, as steps
        /// at one scale need not be steps at another.
        #[unsafe(method(windowDidChangeBackingProperties:))]
        fn window_did_change_backing_properties(&self, _notification: &NSNotification) {
            let _env = enter_ours();
            let ivars = self.ivars();
            if let Some(shape) = ivars.shape.filter(|_| !ivars.borderless)
                && let Some(window) = msg::get("window", || ivars.view.window())
                && !in_full_screen(&window)
            {
                ivars.resizing.set(true);
                fit_shape(&window, shape);
                ivars.resizing.set(false);
            }
            ivars.view.relayout();
        }

        /// The window is on another screen, as AppKit says: a titled window tells the display
        /// the screen it is on now, whose rate its guest is offered ([`DisplayView::is_on`]),
        /// and it lays out again. A borderless one keeps the screen it fills until the screens
        /// change ([`screens_changed`]).
        #[unsafe(method(windowDidChangeScreen:))]
        fn window_did_change_screen(&self, _notification: &NSNotification) {
            let _env = enter_ours();
            let ivars = self.ivars();
            if !ivars.borderless
                && let Some(window) = msg::get("window", || ivars.view.window())
            {
                ivars.view.is_on(screen_of(&window));
            }
            ivars.view.relayout();
        }

        #[unsafe(method(windowDidResize:))]
        fn window_did_resize(&self, _notification: &NSNotification) {
            let _env = enter_ours();
            if !self.ivars().resizing.get() {
                self.person_sized("resize");
            }
            self.ivars().view.relayout();
        }
    }
);

impl WindowDelegate {
    /// The delegate of the window showing `view`.
    fn new(
        mtm: MainThreadMarker,
        view: Retained<DisplayView>,
        borderless: bool,
        shape: Option<Shape>,
    ) -> Retained<WindowDelegate> {
        // SAFETY: `init` is NSObject's designated initializer.
        msg::get("init", || unsafe {
            let this = WindowDelegate::alloc(mtm).set_ivars(DelegateIvars {
                view,
                borderless,
                sized_by_person: Cell::new(false),
                resizing: Cell::new(false),
                shape,
            });
            msg_send![super(this), init]
        })
    }

    /// The person sized the window, through `hook`: a windowed window keeps its size from now on.
    fn person_sized(&self, hook: &str) {
        let ivars = self.ivars();
        if !ivars.borderless && !ivars.sized_by_person.replace(true) {
            log::debug!(
                "window {:?} sized by the person ({hook}): it keeps its size",
                ivars.view.title()
            );
        }
    }

    /// Whether the window follows the guest's mode: windowed, not sized by the person, and not
    /// a window that keeps its size (`Window::keeps_its_size`).
    fn follows_guest_mode(&self) -> bool {
        let ivars = self.ivars();
        !ivars.borderless && !ivars.sized_by_person.get() && !ivars.view.keeps_its_size()
    }
}

/// An open window, as the main thread keeps it.
struct Shell {
    /// Its [`Window`]'s id.
    id: u64,
    window: Retained<DisplayWindow>,
    view: Retained<DisplayView>,
    /// Held here: a window's delegate is a weak reference.
    delegate: Retained<WindowDelegate>,
    /// Whether it is borderless.
    borderless: bool,
    /// The CoreGraphics display of the screen it opened on, which a borderless window fills
    /// again when the screens change.
    screen: Option<u32>,
}

/// The windows open, in the order opened.
static OPEN: MainOnly<RefCell<Vec<Shell>>> = MainOnly::new(RefCell::new(Vec::new()));

/// The view of the open window `id`.
fn view_of(id: u64, mtm: MainThreadMarker) -> Option<Retained<DisplayView>> {
    let open = OPEN.get(mtm).borrow();
    open.iter().find(|s| s.id == id).map(|s| s.view.clone())
}

/// The person answered the question a close asked (`super::alert`) for windows `ids`: Turn Off
/// tells each one's host, which ends the VM, or says over the first one that the VM is being saved;
/// Resume has the first one's host run the VM again; Cancel, or a question AppKit could not show,
/// tells none, and the VM runs on (`crate::close::answered`). A window closed meanwhile tells nothing.
pub(crate) fn answered(ids: &[u64], answer: Answer, mtm: MainThreadMarker) {
    match close::answered(answer) {
        Step::Nothing => {}
        Step::Ask => match ids.first().and_then(|&id| view_of(id, mtm)) {
            Some(view) => view.ask(ids.to_vec()),
            None => answered(ids, Answer::Cancel, mtm),
        },
        Step::Tell => {
            for &id in ids {
                if let Some(view) = view_of(id, mtm) {
                    view.tell_host();
                }
            }
        }
        Step::Resume => {
            if let Some(view) = ids.first().and_then(|&id| view_of(id, mtm)) {
                view.resume_vm();
            }
        }
    }
}

/// Quit: every window's input lets go, and one question, over the key window or else the first
/// opened, asks for them all (`crate::close`), where any host would hear of it; Turn Off tells
/// each window's host ([`answered`]), and once the person has chosen it, Quit tells them at once.
pub(crate) fn quit_requested(mtm: MainThreadMarker) {
    let key = key_view(mtm);
    let mut open: Vec<(u64, Retained<DisplayView>)> = OPEN
        .get(mtm)
        .borrow()
        .iter()
        .map(|s| (s.id, s.view.clone()))
        .collect();
    open.sort_by_key(|(_, view)| !key.as_deref().is_some_and(|key| std::ptr::eq(key, &**view)));
    let mut hears = false;
    for (_, view) in &open {
        view.window_closing();
        hears |= view.host_hears();
    }
    match close::request(hears) {
        Step::Nothing | Step::Resume => {}
        Step::Ask => {
            let ids: Vec<u64> = open.iter().map(|(id, _)| *id).collect();
            match open.first() {
                Some((_, view)) => view.ask(ids),
                None => answered(&ids, Answer::Cancel, mtm),
            }
        }
        Step::Tell => {
            for (_, view) in &open {
                view.tell_host();
            }
        }
    }
}

/// The frames of the open windowed windows, but window `except`'s.
fn windowed_frames(except: Option<u64>, mtm: MainThreadMarker) -> Vec<NSRect> {
    OPEN.get(mtm)
        .borrow()
        .iter()
        .filter(|s| !s.borderless && Some(s.id) != except)
        .map(|s| msg::get("frame", || s.window.frame()))
        .collect()
}

/// The CoreGraphics display `screen` is.
pub(crate) fn display_id(screen: &NSScreen) -> Option<u32> {
    let description = msg::get("deviceDescription", || screen.deviceDescription());
    let number = msg::get("objectForKey:", || {
        description.objectForKey(ns_string!("NSScreenNumber"))
    })?;
    let number = msg::get("isKindOfClass:", || number.downcast::<NSNumber>()).ok()?;
    Some(msg::get("unsignedIntValue", || number.unsignedIntValue()))
}

/// The screen that is CoreGraphics display `id`.
pub(crate) fn screen_with_id(id: u32, mtm: MainThreadMarker) -> Option<Retained<NSScreen>> {
    let screens = msg::get("screens", || NSScreen::screens(mtm).to_vec());
    screens
        .into_iter()
        .find(|screen| display_id(screen) == Some(id))
}

/// The host screen `screen` is, as CoreGraphics lists it (`crate::screens`).
fn host_screen(screen: Option<&NSScreen>) -> Option<crate::screens::HostScreen> {
    screen.and_then(display_id).and_then(super::screens::screen)
}

/// The host screen `window` is on, as AppKit places it (`NSWindow.screen`).
fn screen_of(window: &NSWindow) -> Option<crate::screens::HostScreen> {
    host_screen(msg::get("screen", || window.screen()).as_deref())
}

/// `NSScreen.mainScreen`.
pub(crate) fn main_screen(mtm: MainThreadMarker) -> Option<Retained<NSScreen>> {
    msg::get("mainScreen", || NSScreen::mainScreen(mtm))
}

/// The room `screen` keeps clear at its edges (a camera housing), in points; none before
/// macOS 12, which has no `safeAreaInsets`.
pub(crate) fn safe_area(screen: &NSScreen) -> Insets {
    if !responds(screen, sel!(safeAreaInsets)) {
        return Insets::default();
    }
    let insets = msg::get("safeAreaInsets", || screen.safeAreaInsets());
    Insets {
        top: insets.top,
        left: insets.left,
        bottom: insets.bottom,
        right: insets.right,
    }
}

/// A windowed window's style.
fn windowed_style() -> NSWindowStyleMask {
    NSWindowStyleMask::Titled
        | NSWindowStyleMask::Closable
        | NSWindowStyleMask::Miniaturizable
        | NSWindowStyleMask::Resizable
}

/// A borderless window's style: titled, so that it takes clicks (module doc).
pub(crate) fn borderless_style() -> NSWindowStyleMask {
    NSWindowStyleMask::Titled | NSWindowStyleMask::FullSizeContentView
}

/// How far a window that would open exactly over another moves, right and down, in points.
const CASCADE: f64 = 24.0;

/// How a windowed window is sized for a guest mode on a screen.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Sizing {
    /// The guest's mode, whose ratio the content keeps.
    mode: (u16, u16),
    /// The screen's backing scale.
    scale: f64,
    /// The title bar and borders: the frame less the content.
    chrome: NSSize,
    /// The shape the window keeps, where it keeps one: its content is whole steps of it.
    shape: Option<Shape>,
}

impl Sizing {
    /// The content of a frame at most `room`: one guest pixel per host point, shrunk with its
    /// ratio kept where it does not fit ([`geometry::initial_content_size`]), on whole pixels, a
    /// multiple of [`geometry::MODE_WIDTH_STEP`] wide and of [`geometry::MODE_HEIGHT_STEP`]
    /// high, so the drawable is the content exactly and the mode the guest is offered for it
    /// ([`geometry::offered_mode`]) is the whole drawable.
    fn content(&self, room: NSSize) -> NSSize {
        let (width, height) = geometry::initial_content_size(
            self.mode,
            (
                room.width - self.chrome.width,
                room.height - self.chrome.height,
            ),
        );
        if let Some(shape) = self.shape {
            // The largest whole steps inside, one at least.
            let pixels = (to_pixels(width, self.scale), to_pixels(height, self.scale));
            return of_steps(shape, shape.steps_in(pixels).max(1), self.scale);
        }
        let whole = |points: f64, step: u64| {
            let (pixels, step) = ((points * self.scale).floor(), step as f64);
            let aligned = if pixels >= step {
                pixels - pixels % step
            } else {
                pixels
            };
            (aligned / self.scale).max(1.0)
        };
        NSSize::new(
            whole(width, geometry::MODE_WIDTH_STEP),
            whole(height, geometry::MODE_HEIGHT_STEP),
        )
    }

    /// The frame around `content`.
    fn frame(&self, content: NSSize) -> NSSize {
        NSSize::new(
            content.width + self.chrome.width,
            content.height + self.chrome.height,
        )
    }
}

/// `frame`, a windowed window's in `visible` as `sizing` sizes it, moved right and down by
/// [`CASCADE`] while a frame of `taken` has its top left where it has: two windows on one screen
/// do not show one exactly over the other. Where the moved frame would leave `visible`, it is
/// made smaller from its new top left, its content keeping the guest's ratio on whole pixels;
/// where that would take the content below [`MIN_CONTENT`], the frame stays where it last was.
/// Screen coordinates, y up.
fn cascade(frame: NSRect, sizing: &Sizing, visible: NSRect, taken: &[NSRect]) -> NSRect {
    let top_left = |f: &NSRect| (f.origin.x, f.origin.y + f.size.height);
    let shares_top_left = |at: &NSRect| {
        let (x, y) = top_left(at);
        taken.iter().any(|f| {
            let (fx, fy) = top_left(f);
            (fx - x).abs() < 1.0 && (fy - y).abs() < 1.0
        })
    };
    let right = visible.origin.x + visible.size.width;
    let bottom = visible.origin.y;
    let mut at = frame;
    while shares_top_left(&at) {
        let (x, y) = top_left(&at);
        let (x, y) = (x + CASCADE, y - CASCADE);
        let room = NSSize::new(right - x, y - bottom);
        let fits = |size: NSSize| size.width <= room.width && size.height <= room.height;
        let size = if fits(frame.size) {
            frame.size
        } else {
            let content = sizing.content(room);
            let size = sizing.frame(content);
            if !fits(size)
                || content.width < MIN_CONTENT.width
                || content.height < MIN_CONTENT.height
            {
                break;
            }
            size
        };
        at = NSRect::new(NSPoint::new(x, y - size.height), size);
    }
    at
}

/// A windowed window's size on a screen for a guest mode, and the room there is for it.
struct Fit {
    /// The screen's visible frame.
    visible: NSRect,
    /// How the window is sized there.
    sizing: Sizing,
    /// The content, on whole pixels.
    content: NSSize,
    /// The frame: the content, the title bar and the borders.
    frame: NSSize,
}

/// The size of a windowed window showing a guest mode `mode` on `screen` (module doc): one guest
/// pixel per host point, shrunk to fit the screen's visible area less the title bar, on whole
/// pixels.
fn windowed_fit(
    screen: Option<&NSScreen>,
    mode: (u16, u16),
    shape: Option<Shape>,
    mtm: MainThreadMarker,
) -> Fit {
    let (visible, scale) = screen.map_or(
        (
            NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(1920.0, 1080.0)),
            1.0,
        ),
        |s| {
            (
                msg::get("visibleFrame", || s.visibleFrame()),
                msg::get("backingScaleFactor", || s.backingScaleFactor()),
            )
        },
    );
    // The title bar and borders, from a probe content rectangle.
    let probe = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(100.0, 100.0));
    let framed = msg::get("frameRectForContentRect:styleMask:", || {
        NSWindow::frameRectForContentRect_styleMask(probe, windowed_style(), mtm)
    });
    let sizing = Sizing {
        mode,
        scale,
        chrome: NSSize::new(
            framed.size.width - probe.size.width,
            framed.size.height - probe.size.height,
        ),
        shape,
    };
    let content = sizing.content(visible.size);
    Fit {
        visible,
        sizing,
        content,
        frame: sizing.frame(content),
    }
}

/// The frame of a windowed window for a guest mode `mode` on `screen`, clear of the frames
/// `taken` (module doc): centred in the screen's visible frame, then cascaded.
pub(crate) fn windowed_frame(
    screen: Option<&NSScreen>,
    mode: (u16, u16),
    shape: Option<Shape>,
    taken: &[NSRect],
    mtm: MainThreadMarker,
) -> NSRect {
    let Fit {
        visible,
        sizing,
        frame: frame_size,
        ..
    } = windowed_fit(screen, mode, shape, mtm);
    let origin = NSPoint::new(
        visible.origin.x + ((visible.size.width - frame_size.width) / 2.0).floor(),
        visible.origin.y + ((visible.size.height - frame_size.height) / 2.0).floor(),
    );
    let frame = cascade(NSRect::new(origin, frame_size), &sizing, visible, taken);
    log::debug!(
        "windowed: visible {visible:?} at scale {}, mode {mode:?}: frame {frame:?}",
        sizing.scale
    );
    frame
}

/// A windowed window for a guest mode `mode` on `screen`, clear of the frames `taken` (module
/// doc).
fn windowed(
    screen: Option<&NSScreen>,
    mode: (u16, u16),
    shape: Option<Shape>,
    taken: &[NSRect],
    mtm: MainThreadMarker,
) -> Retained<DisplayWindow> {
    let style = windowed_style();
    let frame = windowed_frame(screen, mode, shape, taken, mtm);
    let content_rect = msg::get("contentRectForFrameRect:styleMask:", || {
        NSWindow::contentRectForFrameRect_styleMask(frame, style, mtm)
    });
    let window = DisplayWindow::new(mtm, content_rect, style, false);
    msg::get("setContentMinSize:", || {
        window.setContentMinSize(MIN_CONTENT)
    });
    msg::get("setCollectionBehavior:", || {
        window.setCollectionBehavior(NSWindowCollectionBehavior::FullScreenPrimary);
    });
    msg::get("setFrame:display:", || {
        window.setFrame_display(frame, false)
    });
    match shape {
        Some(shape) => keep_shape(&window, shape),
        None => step_resizes(&window),
    }
    window
}

/// Has windowed `window` keep `shape` as the person resizes it: AppKit's content aspect ratio,
/// the shape's ratio, leads the drag (which side follows which), the delegate makes each size it
/// asks whole steps ([`shaped_content`]), and the content is never below the fewest steps that
/// reach [`MIN_CONTENT`] on one side. No resize increments: the steps are the delegate's.
pub(crate) fn keep_shape(window: &NSWindow, shape: Shape) {
    let scale = valid_backing_scale(msg::get("backingScaleFactor", || {
        window.backingScaleFactor()
    }));
    let (a, b) = shape.ratio();
    msg::get("setContentAspectRatio:", || {
        window.setContentAspectRatio(NSSize::new(f64::from(a), f64::from(b)));
    });
    msg::get("setContentMinSize:", || {
        window.setContentMinSize(fewest_content(shape, scale));
    });
}

/// The smallest content, in points at backing scale `scale`, of a window that keeps `shape`:
/// the fewest steps that reach [`MIN_CONTENT`] on one side (`Shape::min_steps`).
pub(crate) fn fewest_content(shape: Shape, scale: f64) -> NSSize {
    let scale = valid_backing_scale(scale);
    of_steps(shape, shape.min_steps(min_content_pixels(scale)), scale)
}

/// A backing scale that is a positive number, else 1.
fn valid_backing_scale(scale: f64) -> f64 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

/// `points` at `scale` in whole pixels, rounded down (past a float's error), at least 0.
fn to_pixels(points: f64, scale: f64) -> u64 {
    let pixels = (points * scale + 1e-6).floor();
    if pixels.is_finite() && pixels > 0.0 {
        pixels as u64
    } else {
        0
    }
}

/// [`MIN_CONTENT`] in pixels at `scale`.
fn min_content_pixels(scale: f64) -> (u64, u64) {
    (
        to_pixels(MIN_CONTENT.width, scale),
        to_pixels(MIN_CONTENT.height, scale),
    )
}

/// `steps` steps of `shape` in points at `scale`: whole points at 1x and 2x, as a step is a
/// multiple of 16 wide and even high.
fn of_steps(shape: Shape, steps: u64, scale: f64) -> NSSize {
    let (width, height) = shape.of(steps);
    NSSize::new(width as f64 / scale, height as f64 / scale)
}

/// The content a windowed window of `shape` at `current` points takes for a resize that asks
/// `asked` points, at backing scale `scale`: the largest whole steps of the shape inside it, led
/// by the side the resize moves (a drag of a side edge by its width, of the top or bottom edge by
/// its height, of a corner by the fewer steps of the two: `Shape::steps_led`), never fewer than
/// reach [`MIN_CONTENT`] on one side.
pub(crate) fn shaped_content(current: NSSize, asked: NSSize, scale: f64, shape: Shape) -> NSSize {
    let scale = valid_backing_scale(scale);
    let pixels = |size: NSSize| (to_pixels(size.width, scale), to_pixels(size.height, scale));
    let (current, asked) = (pixels(current), pixels(asked));
    let fewest = shape.min_steps(min_content_pixels(scale));
    let steps = shape.steps_led(asked, Shape::lead_of(current, asked), fewest);
    of_steps(shape, steps, scale)
}

/// The frame size windowed `window`, which keeps `shape`, takes for a resize to `proposed`
/// ([`shaped_content`]): its content made whole steps, with its title bar and borders.
pub(crate) fn shaped_frame_size(window: &NSWindow, proposed: NSSize, shape: Shape) -> NSSize {
    let scale = valid_backing_scale(msg::get("backingScaleFactor", || {
        window.backingScaleFactor()
    }));
    let frame = msg::get("frame", || window.frame());
    let content_of = |size: NSSize| {
        msg::get("contentRectForFrameRect:", || {
            window.contentRectForFrameRect(NSRect::new(frame.origin, size))
        })
        .size
    };
    let content = shaped_content(content_of(frame.size), content_of(proposed), scale, shape);
    msg::get("frameRectForContentRect:", || {
        window.frameRectForContentRect(NSRect::new(frame.origin, content))
    })
    .size
}

/// Gives windowed `window`, which keeps `shape`, the largest whole steps of it inside its
/// content, its top left corner kept, where its content is not whole steps now.
fn fit_shape(window: &NSWindow, shape: Shape) {
    let frame = msg::get("frame", || window.frame());
    let size = shaped_frame_size(window, frame.size, shape);
    if size != frame.size {
        let top = frame.origin.y + frame.size.height;
        let fitted = NSRect::new(NSPoint::new(frame.origin.x, top - size.height), size);
        msg::get("setFrame:display:", || {
            window.setFrame_display(fitted, true)
        });
    }
}

/// Whether `window` is in full screen.
fn in_full_screen(window: &NSWindow) -> bool {
    msg::get("styleMask", || window.styleMask()).contains(NSWindowStyleMask::FullScreen)
}

/// The content resize increments of a windowed window at backing scale `scale`: a step of the
/// guest's modes each way ([`geometry::MODE_WIDTH_STEP`], [`geometry::MODE_HEIGHT_STEP`]) in
/// points. A window opens on such steps ([`Sizing::content`]), and the person's drag of an edge
/// changes its content by whole steps, so the mode the guest is offered for it
/// ([`geometry::offered_mode`]) stays the whole drawable, with no black beside it. AppKit's zoom,
/// full screen and tiling take no increments, and neither does a move to a screen of another
/// scale: a content of whole steps at 2× can be 8 pixels off a step at 1×, whatever the
/// increments there.
fn resize_increments(scale: f64) -> NSSize {
    let scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    NSSize::new(
        geometry::MODE_WIDTH_STEP as f64 / scale,
        geometry::MODE_HEIGHT_STEP as f64 / scale,
    )
}

/// Sets windowed `window`'s content resize increments for its backing scale as it opens
/// ([`resize_increments`]).
pub(crate) fn step_resizes(window: &NSWindow) {
    let scale = msg::get("backingScaleFactor", || window.backingScaleFactor());
    msg::get("setContentResizeIncrements:", || {
        window.setContentResizeIncrements(resize_increments(scale));
    });
}

/// `rect`, in AppKit's screen coordinates (y up), in [`geometry`]'s (y down).
fn y_down(rect: NSRect) -> Rect {
    Rect {
        x: rect.origin.x,
        y: -(rect.origin.y + rect.size.height),
        width: rect.size.width,
        height: rect.size.height,
    }
}

/// `rect`, in [`geometry`]'s coordinates (y down), in AppKit's screen coordinates (y up).
fn y_up(rect: Rect) -> NSRect {
    NSRect::new(
        NSPoint::new(rect.x, -(rect.y + rect.height)),
        NSSize::new(rect.width, rect.height),
    )
}

/// Resizes windowed `window`, whose delegate is `delegate`, for the guest mode `mode`, as it would
/// open on its screen, keeping its top left corner, moved inside the screen's visible area
/// ([`geometry::resized_frame`]), then clear of the frames `taken` ([`cascade`]). The delegate
/// knows the resize for the library's.
fn follow(
    window: &DisplayWindow,
    delegate: &WindowDelegate,
    mode: (u16, u16),
    taken: &[NSRect],
    mtm: MainThreadMarker,
) {
    let frame = msg::get("frame", || window.frame());
    let resized = followed_frame(window, mode, delegate.ivars().shape, taken, mtm);
    if resized != frame {
        delegate.ivars().resizing.set(true);
        msg::get("setFrame:display:", || {
            window.setFrame_display(resized, true)
        });
        delegate.ivars().resizing.set(false);
    }
}

/// The frame windowed `window` takes for the guest mode `mode`, as it would open on its screen,
/// keeping its top left corner, moved inside the screen's visible area
/// ([`geometry::resized_frame`]), then clear of the frames `taken` ([`cascade`]). A window that keeps
/// `shape` takes the largest whole steps of it inside that size.
pub(crate) fn followed_frame(
    window: &NSWindow,
    mode: (u16, u16),
    shape: Option<Shape>,
    taken: &[NSRect],
    mtm: MainThreadMarker,
) -> NSRect {
    let screen = msg::get("screen", || window.screen()).or_else(|| main_screen(mtm));
    let fit = windowed_fit(screen.as_deref(), mode, shape, mtm);
    let frame = msg::get("frame", || window.frame());
    let resized = y_up(geometry::resized_frame(
        y_down(frame),
        (fit.frame.width, fit.frame.height),
        y_down(fit.visible),
    ));
    let resized = cascade(resized, &fit.sizing, fit.visible, taken);
    log::debug!(
        "following guest mode {mode:?}, scale {}: content {:?}, frame {frame:?} to {resized:?}",
        fit.sizing.scale,
        fit.content
    );
    resized
}

/// The frame a borderless window fills on `screen`: its whole frame.
pub(crate) fn screen_frame(screen: Option<&NSScreen>) -> NSRect {
    screen.map_or(
        NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(1920.0, 1080.0)),
        |s| msg::get("frame", || s.frame()),
    )
}

/// A borderless window filling `screen` (module doc).
fn borderless(screen: Option<&NSScreen>, mtm: MainThreadMarker) -> Retained<DisplayWindow> {
    let style = borderless_style();
    let frame = screen_frame(screen);
    let window = DisplayWindow::new(mtm, frame, style, true);
    look_borderless(&window);
    msg::get("setFrame:display:", || {
        window.setFrame_display(frame, false)
    });
    window
}

/// Makes a titled `window` look borderless (module doc): a transparent title bar with no title
/// and no buttons, not movable, with no shadow, and no full screen of its own.
pub(crate) fn look_borderless(window: &NSWindow) {
    msg::get("setTitlebarAppearsTransparent:", || {
        window.setTitlebarAppearsTransparent(true);
    });
    msg::get("setTitleVisibility:", || {
        window.setTitleVisibility(NSWindowTitleVisibility::Hidden);
    });
    msg::get("setMovable:", || window.setMovable(false));
    msg::get("setHasShadow:", || window.setHasShadow(false));
    msg::get("setCollectionBehavior:", || {
        window.setCollectionBehavior(NSWindowCollectionBehavior::FullScreenNone);
    });
    hide_title_bar(window);
}

/// Hides a borderless window's standard buttons, and the view that holds its (transparent)
/// title bar, which would otherwise take the clicks along the screen's top edge.
fn hide_title_bar(window: &NSWindow) {
    let buttons = [
        NSWindowButton::CloseButton,
        NSWindowButton::MiniaturizeButton,
        NSWindowButton::ZoomButton,
    ];
    let mut title_bar = None;
    for kind in buttons {
        let Some(button) = msg::get("standardWindowButton:", || {
            window.standardWindowButton(kind)
        }) else {
            continue;
        };
        msg::get("setHidden:", || button.setHidden(true));
        if title_bar.is_none() {
            // SAFETY: `superview` is a getter; the button's superview is the title bar, and
            // its superview the title bar's container.
            title_bar = msg::get("superview", || unsafe { button.superview() })
                .and_then(|bar| msg::get("superview", || unsafe { bar.superview() }));
        }
    }
    let content = msg::get("contentView", || window.contentView());
    // SAFETY: `superview` is a getter.
    let frame_view = content
        .as_deref()
        .and_then(|c| msg::get("superview", || unsafe { c.superview() }));
    if let Some(bar) = title_bar {
        // Never the window's frame view, nor its content.
        let is_frame = frame_view
            .as_deref()
            .is_some_and(|f| std::ptr::eq(f, &*bar));
        let is_content = content.as_deref().is_some_and(|c| std::ptr::eq(c, &*bar));
        if !is_frame && !is_content {
            msg::get("setHidden:", || bar.setHidden(true));
        }
    }
}

/// Fills `screen` with borderless `window`.
pub(crate) fn fill(window: &NSWindow, screen: &NSScreen) {
    let frame = msg::get("frame", || screen.frame());
    msg::get("setFrame:display:", || window.setFrame_display(frame, true));
}

/// Hides the Dock and the menu bar while the application is active (module doc).
pub(crate) fn hide_dock_and_menu_bar(mtm: MainThreadMarker) {
    let app = shared_app(mtm);
    let options =
        NSApplicationPresentationOptions::HideDock | NSApplicationPresentationOptions::HideMenuBar;
    if let Err(caught) = msg::catch("setPresentationOptions:", || {
        app.setPresentationOptions(options);
    }) {
        log::warn!(
            "the Dock and menu bar stay: setPresentationOptions: raised {}: {}",
            caught.name,
            caught.reason
        );
    }
}

/// Gives the Dock and the menu bar back once no borderless window is open.
fn restore_dock_and_menu_bar(mtm: MainThreadMarker) {
    if OPEN.get(mtm).borrow().iter().any(|s| s.borderless) {
        return;
    }
    show_dock_and_menu_bar(mtm);
}

/// Gives the Dock and the menu bar back: the application's default presentation.
pub(crate) fn show_dock_and_menu_bar(mtm: MainThreadMarker) {
    let app = shared_app(mtm);
    let _ = msg::catch("setPresentationOptions:", || {
        app.setPresentationOptions(NSApplicationPresentationOptions::Default);
    });
}

/// Opens `window`'s `NSWindow` (module doc), unless the window has ended.
pub(crate) fn open(window: &Arc<Window>, mtm: MainThreadMarker) {
    if window.is_closed() || view_of(window.id(), mtm).is_some() {
        return;
    }
    let borderless = crate::env::settings().borderless;
    let target = screens::screen_for_port(window.port()).map(|s| s.id);
    let screen = target
        .and_then(|id| screen_with_id(id, mtm))
        .or_else(|| main_screen(mtm));
    let (ns_window, view, delegate) = assemble(window, borderless, screen.as_deref(), mtm);
    OPEN.get(mtm).borrow_mut().push(Shell {
        id: window.id(),
        window: ns_window.clone(),
        view: view.clone(),
        delegate,
        borderless,
        screen: screen.as_deref().and_then(display_id),
    });
    window.surface().set_target(view.layer_ref());
    view.refresh_title();
    if borderless {
        view.fills(host_screen(screen.as_deref()));
        hide_dock_and_menu_bar(mtm);
    }
    msg::get("makeKeyAndOrderFront:", || {
        ns_window.makeKeyAndOrderFront(None)
    });
    msg::get("makeFirstResponder:", || {
        ns_window.makeFirstResponder(Some(&view))
    });
    view.relayout();
    view.occlusion_changed();
    log::info!(
        "window {:?} open: {}",
        window.title(),
        if borderless { "borderless" } else { "windowed" }
    );
}

/// `window`'s `NSWindow` on `screen`, borderless or windowed (clear of the windows open), with
/// its view and delegate, not ordered on screen.
fn assemble(
    window: &Arc<Window>,
    borderless: bool,
    screen: Option<&NSScreen>,
    mtm: MainThreadMarker,
) -> (
    Retained<DisplayWindow>,
    Retained<DisplayView>,
    Retained<WindowDelegate>,
) {
    let shape = window.shape();
    let ns_window = if borderless {
        self::borderless(screen, mtm)
    } else {
        let taken = windowed_frames(None, mtm);
        let mode = window.mode().or(window.offered()).unwrap_or(DEFAULT_MODE);
        windowed(screen, mode, shape, &taken, mtm)
    };
    let frame = msg::get("frame", || ns_window.frame());
    let bounds = msg::get("contentRectForFrameRect:", || {
        ns_window.contentRectForFrameRect(frame)
    })
    .size;
    let view = DisplayView::new(mtm, Arc::clone(window), borderless, bounds);
    msg::get("setContentView:", || ns_window.setContentView(Some(&view)));
    let delegate = WindowDelegate::new(mtm, view.clone(), borderless, shape);
    msg::get("setDelegate:", || {
        ns_window.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
    });
    (ns_window, view, delegate)
}

/// `window`'s windowed `NSWindow` on the main screen, with its view and delegate, as a display's
/// window opens, but never ordered on screen: for the checks that drive its delegate
/// (`super::shape_checks`).
pub(crate) fn hidden_windowed(
    window: &Arc<Window>,
    mtm: MainThreadMarker,
) -> (
    Retained<DisplayWindow>,
    Retained<DisplayView>,
    Retained<WindowDelegate>,
) {
    assemble(window, false, main_screen(mtm).as_deref(), mtm)
}

/// Closes window `id`, at its display's end: its input lets go, and the `NSWindow`, its view,
/// delegate and layer are released here.
pub(crate) fn close(id: u64, mtm: MainThreadMarker) {
    let shell = {
        let mut open = OPEN.get(mtm).borrow_mut();
        let Some(at) = open.iter().position(|s| s.id == id) else {
            return;
        };
        open.remove(at)
    };
    let Shell {
        window,
        view,
        delegate,
        borderless,
        ..
    } = shell;
    view.window_closing();
    alert::end(&window);
    msg::get("setDelegate:", || window.setDelegate(None));
    msg::get("close", || window.close());
    if borderless {
        restore_dock_and_menu_bar(mtm);
    }
    // The layer's last references, the surface's and the view's, go here, on the main thread.
    let layer = view.take_surface_layer();
    drop((delegate, window, view, layer));
    follow_video(mtm);
}

/// Keeps the host's screen on while the guest plays a video and a window is on screen, and lets it
/// go otherwise (`crate::awake`).
pub(crate) fn follow_video(mtm: MainThreadMarker) {
    crate::awake::follow(
        || OPEN.get(mtm).borrow().iter().any(|s| s.view.is_visible()),
        |keep| super::app::keep_screen_on(keep, mtm),
    );
}

/// The guest of window `id` set a mode: a window following the guest's mode is resized for it
/// (module doc), and the image is laid out again.
pub(crate) fn guest_mode_changed(id: u64, mtm: MainThreadMarker) {
    let found = OPEN
        .get(mtm)
        .borrow()
        .iter()
        .find(|s| s.id == id)
        .map(|s| (s.window.clone(), s.view.clone(), s.delegate.clone()));
    let Some((window, view, delegate)) = found else {
        return;
    };
    if delegate.follows_guest_mode()
        && let Some(mode) = view.guest_mode()
    {
        let taken = windowed_frames(Some(id), mtm);
        follow(&window, &delegate, mode, &taken, mtm);
    }
    view.relayout();
}

/// The guest of window `id` changed its cursor or showed or hid it.
pub(crate) fn cursor_changed(id: u64, mtm: MainThreadMarker) {
    if let Some(view) = view_of(id, mtm) {
        view.cursor_changed();
    }
}

/// The GPU's device of window `id`, which showed frames, is lost: its title and a sheet say so
/// ([`DisplayView::gpu_lost`]).
pub(crate) fn gpu_lost(id: u64, mtm: MainThreadMarker) {
    if let Some(view) = view_of(id, mtm) {
        view.gpu_lost();
    }
}

/// The VM waits for room on the host's disk, or runs again: window `id`'s title follows, and a sheet
/// says it while it waits ([`DisplayView::disk_full_changed`]).
pub(crate) fn disk_full_changed(id: u64, mtm: MainThreadMarker) {
    if let Some(view) = view_of(id, mtm) {
        view.disk_full_changed();
    }
}

/// A drag gone past another window's image's edge ended with the guest's cursor over window
/// `id`'s display, at its pixel `at` of `mode`: the window puts the host's pointer over it
/// ([`crate::Window::pointer_dropped_from_beyond`]).
pub(crate) fn pointer_dropped(id: u64, at: (u16, u16), mode: (u16, u16), mtm: MainThreadMarker) {
    if let Some(view) = view_of(id, mtm) {
        view.put_pointer(at, mode);
    }
}

/// The screens changed: each borderless window fills its screen again, or the main screen while
/// its own is gone, each titled one tells the display the screen it is on now, and every view
/// lays out again.
pub(crate) fn screens_changed(mtm: MainThreadMarker) {
    let shells: Vec<_> = OPEN
        .get(mtm)
        .borrow()
        .iter()
        .map(|s| (s.window.clone(), s.view.clone(), s.borderless, s.screen))
        .collect();
    for (window, view, borderless, screen) in shells {
        if borderless {
            let screen = screen
                .and_then(|id| screen_with_id(id, mtm))
                .or_else(|| main_screen(mtm));
            if let Some(screen) = &screen {
                fill(&window, screen);
            }
            view.fills(host_screen(screen.as_deref()));
        } else {
            view.is_on(screen_of(&window));
        }
        view.relayout();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame `size` with its bottom left at `origin`.
    fn rect(origin: (f64, f64), size: (f64, f64)) -> NSRect {
        NSRect::new(
            NSPoint::new(origin.0, origin.1),
            NSSize::new(size.0, size.1),
        )
    }

    /// A second window on one screen opens below and right of the first, not over it
    #[test]
    fn windows_on_one_screen_cascade() {
        let visible = rect((0.0, 100.0), (1728.0, 962.0));
        let sizing = Sizing {
            mode: (960, 540),
            scale: 2.0,
            chrome: NSSize::new(0.0, 32.0),
            shape: None,
        };
        let first = rect((384.0, 295.0), (960.0, 572.0));
        assert_eq!(cascade(first, &sizing, visible, &[]), first);
        let second = rect((408.0, 271.0), (960.0, 572.0));
        assert_eq!(cascade(first, &sizing, visible, &[first]), second);
        assert_eq!(
            cascade(first, &sizing, visible, &[first, second]),
            rect((432.0, 247.0), (960.0, 572.0))
        );
        // Elsewhere on the screen: no move.
        let other = rect((0.0, 100.0), (960.0, 572.0));
        assert_eq!(cascade(first, &sizing, visible, &[other]), first);
    }

    /// A cascaded window stays inside the visible area; where even its smallest content would
    /// not fit, it stays where it last was
    #[test]
    fn a_cascade_stays_on_the_screen() {
        let visible = rect((0.0, 0.0), (400.0, 260.0));
        let sizing = Sizing {
            mode: (640, 400),
            scale: 1.0,
            chrome: NSSize::new(0.0, 30.0),
            shape: None,
        };
        // The fit: 368x229 of content, centred.
        let first = rect((16.0, 0.0), (368.0, 259.0));
        let second = cascade(first, &sizing, visible, &[first]);
        assert_eq!(second, rect((40.0, 1.0), (320.0, 234.0)));
        // A third would have 289x181 of content, below the smallest.
        assert_eq!(cascade(first, &sizing, visible, &[first, second]), second);
        for frame in [first, second] {
            assert!(frame.origin.x >= visible.origin.x && frame.origin.y >= visible.origin.y);
            assert!(frame.origin.x + frame.size.width <= visible.size.width);
            assert!(frame.origin.y + frame.size.height <= visible.size.height);
        }
    }

    /// A window that fills the visible area does not open over another such window: it opens 24
    /// points right and down, made smaller from there, its content keeping the guest's ratio on
    /// whole pixels, a multiple of 16 wide and even high
    #[test]
    fn a_cascaded_window_shrinks_rather_than_overlap() {
        let visible = rect((0.0, 100.0), (1728.0, 1110.0));
        let sizing = Sizing {
            mode: (1728, 1080),
            scale: 2.0,
            chrome: NSSize::new(0.0, 30.0),
            shape: None,
        };
        let content = sizing.content(visible.size);
        assert_eq!(content, NSSize::new(1728.0, 1080.0));
        let first = NSRect::new(visible.origin, sizing.frame(content));
        assert_eq!(first, visible);
        // 1689.6x1056 of content, on whole pixels a multiple of 16 wide: 3376x2112.
        let second = cascade(first, &sizing, visible, &[first]);
        assert_eq!(second, rect((24.0, 100.0), (1688.0, 1086.0)));
        let third = cascade(first, &sizing, visible, &[first, second]);
        assert_eq!(third, rect((48.0, 100.0), (1648.0, 1062.0)));
    }

    /// A windowed window's edges move by a step of the guest's modes in pixels: 16 wide and 2
    /// high, in points at its scale
    #[test]
    fn a_windowed_window_resizes_by_a_mode_s_steps() {
        assert_eq!(resize_increments(2.0), NSSize::new(8.0, 1.0));
        assert_eq!(resize_increments(1.0), NSSize::new(16.0, 2.0));
        assert_eq!(resize_increments(f64::NAN), NSSize::new(16.0, 2.0));
        // A content on those steps stays on them at any count of steps.
        let sizing = Sizing {
            mode: (1728, 1080),
            scale: 2.0,
            chrome: NSSize::new(0.0, 30.0),
            shape: None,
        };
        let content = sizing.content(NSSize::new(1700.0, 1100.0));
        let step = resize_increments(2.0);
        for n in 0..40 {
            let width = (content.width - f64::from(n) * step.width) * 2.0;
            let height = (content.height - f64::from(n) * step.height) * 2.0;
            let drawable = (width as u64, height as u64);
            assert_eq!(geometry::offered_mode(drawable), drawable, "{n}");
        }
    }

    /// A windowed window that keeps a shape: at 1x and 2x, each size a drag asks of its delegate
    /// is answered with whole steps in pixels, the most the moved side holds (both for a
    /// corner), never fewer than the fewest that reach the smallest content on one side; it
    /// opens at whole steps, the most inside the screen's room, and its smallest content is the
    /// fewest steps
    #[test]
    fn a_shaped_window_takes_whole_steps_at_1x_and_2x() {
        let pixels = |size: NSSize, scale: f64| {
            (
                (size.width * scale + 1e-6).floor() as u64,
                (size.height * scale + 1e-6).floor() as u64,
            )
        };
        for (a, b) in [(16, 9), (16, 10), (4, 3), (64, 27), (7, 3), (9, 16)] {
            let shape = Shape::new(a, b).unwrap();
            for scale in [1.0, 2.0] {
                let fewest = shape.min_steps(pixels(MIN_CONTENT, scale));
                let least = fewest_content(shape, scale);
                assert_eq!(pixels(least, scale), shape.of(fewest), "{a}:{b} {scale}x");
                let sizing = Sizing {
                    mode: (1920, 1080),
                    scale,
                    chrome: NSSize::new(0.0, 28.0),
                    shape: Some(shape),
                };
                let opened = sizing.content(NSSize::new(1512.0, 945.0));
                assert!(
                    shape.holds(pixels(opened, scale)),
                    "{a}:{b} {scale}x opens {opened:?}"
                );
                let mut now = opened;
                let mut seed = 0x2545_f491_4f6c_dd1d_u64;
                for at in 0..300 {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let by = |bits: u64| ((bits % 181) as f64 - 90.0) / scale;
                    let asked = match seed % 3 {
                        0 => NSSize::new(now.width + by(seed >> 8), now.height),
                        1 => NSSize::new(now.width, now.height + by(seed >> 16)),
                        _ => NSSize::new(now.width + by(seed >> 8), now.height + by(seed >> 24)),
                    };
                    let asked = NSSize::new(asked.width.max(1.0), asked.height.max(1.0));
                    let answered = shaped_content(now, asked, scale, shape);
                    let got = pixels(answered, scale);
                    let lead = Shape::lead_of(pixels(now, scale), pixels(asked, scale));
                    let steps = shape.steps_led(pixels(asked, scale), lead, fewest);
                    assert_eq!(
                        got,
                        shape.of(steps),
                        "{a}:{b} {scale}x move {at}: {asked:?}"
                    );
                    now = answered;
                }
            }
        }
    }
}
