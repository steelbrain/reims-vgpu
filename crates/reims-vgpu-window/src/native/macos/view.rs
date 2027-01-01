//! A window's view: the content view that hosts the `CAMetalLayer` the render thread draws into,
//! lays the guest's image out in it, gives its events to the window's input, and shows the
//! guest's cursor over the image. Main thread only.
//!
//! **The layer.** The view is layer-hosting: its `CAMetalLayer` is set before the view wants a
//! layer, so AppKit never draws into it. The layer is BGRA8, tagged sRGB (with no colour space,
//! Core Animation shows the pixels in the screen's own gamut, oversaturated on a P3 screen),
//! opaque on black, at the window's backing scale, its drawables not framebuffer-only, as the
//! swapchain's images take transfers; the swapchain sets its device.
//!
//! **The layout.** The view is flipped, so its points run y down as [`geometry`]'s do. Whenever
//! its size, its window's backing scale, its screen or the guest's mode changes, it lays the
//! image out ([`geometry::layout`]): inside the screen's safe area when the window is borderless,
//! so the image sits below a camera housing. It keeps the layout for its events and cursor, and
//! gives it to the render thread, which draws a changed one.
//!
//! **Events.** Every mouse, scroll and key event the view receives goes to the window's
//! [`InputState`] with a [`ViewContext`]: the event's point in the view (a mouse or scroll event),
//! the image's rectangle, the guest's mode and whether the window is key. Each event's hold of the
//! host's pointer is applied after it (a game's lock, [`InputState::apply_hold`]), and the title
//! follows, naming the release chord while the lock holds. The view takes the click that makes
//! the window key (`acceptsFirstMouse:` is YES), and it goes to the input as any click does. A
//! tracking area gives the view the pointer's moves while its window is key.
//!
//! **The cursor.** A cursor rectangle over the image shows the guest's cursor
//! ([`CursorCache`]), sized as the image shows it; the bars and the title bar keep the host's
//! arrow. The rectangle is set again when the glyph, its visibility or the layout changes, and that puts the new cursor on screen at once, the pointer still. Measured on the
//! M3 Max, macOS 27.0.1 (26A434), with a scratch AppKit window opened under the pointer, key in
//! the active application, the pointer never moving: after `invalidateCursorRectsForView:`,
//! AppKit called `resetCursorRects` at once, and within 50 ms the rectangle's new cursor was the
//! application's (`currentCursor`) and the system's (`currentSystemCursor`, by its image's
//! size), each of three changes. A window that is not key has no cursor rectangles in effect, as
//! for any AppKit window.
//!
//! **The pointer and the window's size.** Nothing holds the host's pointer but a game's lock: it
//! goes where the person moves it, onto the menu bar and other windows too, and the window stays
//! resizable, as in native full screen.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::{
    AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel,
};
use objc2_app_kit::{
    NSEvent, NSEventType, NSResponder, NSTouchTypeMask, NSTrackingArea, NSTrackingAreaOptions,
    NSView, NSWindow, NSWindowOcclusionState,
};
use objc2_core_foundation::{CGFloat, CGPoint};
use objc2_core_graphics::{CGDisplayBounds, CGMainDisplayID};
use objc2_foundation::{NSObject, NSObjectProtocol, NSPoint, NSRect, NSSize};
use objc2_quartz_core::CAMetalLayer;
use reims_vgpu_vulkan::core::work::enter_ours;
use reims_vgpu_vulkan::os::msg;

use super::cursor::CursorCache;
use super::input::{self, InputState, ViewContext};
use super::main_thread::{ns_text, shared_app};
use super::render::{LayerRef, configure_layer};
use super::{alert, shell};
use crate::beyond;
use crate::close::{self, Answer, Step};
use crate::geometry::{self, Insets, Layout, Rect};
use crate::handle::Window;
use crate::input::At;
use crate::touch;

/// A view's state.
pub(crate) struct ViewIvars {
    /// The window the view shows.
    window: Arc<Window>,
    /// Whether the window is borderless: the image then fits inside its screen's safe area.
    borderless: bool,
    /// The layer the render thread draws into.
    layer: Retained<CAMetalLayer>,
    /// The window's input.
    input: RefCell<InputState>,
    /// The cursors built for the guest's glyph.
    cursors: RefCell<CursorCache>,
    /// The last layout.
    layout: Cell<Layout>,
}

define_class!(
    /// A window's content view (module doc).
    // SAFETY:
    // - NSView has no subclassing requirements beyond calling `super` where the overridden
    //   method needs it, which each override here does.
    // - The view does not implement `Drop`.
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = ViewIvars]
    pub(crate) struct DisplayView;

    impl DisplayView {
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            let _env = enter_ours();
            true
        }

        #[unsafe(method(isOpaque))]
        fn is_opaque(&self) -> bool {
            let _env = enter_ours();
            true
        }

        #[unsafe(method(acceptsFirstResponder))]
        fn accepts_first_responder(&self) -> bool {
            let _env = enter_ours();
            true
        }

        /// The click that brings the window forward is the guest's, as any other.
        #[unsafe(method(acceptsFirstMouse:))]
        fn accepts_first_mouse(&self, _event: Option<&NSEvent>) -> bool {
            let _env = enter_ours();
            true
        }

        #[unsafe(method(setFrameSize:))]
        fn set_frame_size(&self, size: NSSize) {
            let _env = enter_ours();
            // SAFETY: `setFrameSize:` takes an NSSize and returns nothing.
            msg::get("setFrameSize:", || unsafe {
                let _: () = msg_send![super(self), setFrameSize: size];
            });
            self.relayout();
        }

        #[unsafe(method(viewDidChangeBackingProperties))]
        fn did_change_backing_properties(&self) {
            let _env = enter_ours();
            // SAFETY: `viewDidChangeBackingProperties` takes nothing and returns nothing.
            msg::get("viewDidChangeBackingProperties", || unsafe {
                let _: () = msg_send![super(self), viewDidChangeBackingProperties];
            });
            self.relayout();
        }

        #[unsafe(method(viewDidMoveToWindow))]
        fn did_move_to_window(&self) {
            let _env = enter_ours();
            // SAFETY: `viewDidMoveToWindow` takes nothing and returns nothing.
            msg::get("viewDidMoveToWindow", || unsafe {
                let _: () = msg_send![super(self), viewDidMoveToWindow];
            });
            self.relayout();
        }

        #[unsafe(method(resetCursorRects))]
        fn reset_cursor_rects(&self) {
            let _env = enter_ours();
            self.add_cursor_rect();
        }

        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.mouse(event, InputState::mouse_down);
        }

        #[unsafe(method(rightMouseDown:))]
        fn right_mouse_down(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.mouse(event, InputState::mouse_down);
        }

        #[unsafe(method(otherMouseDown:))]
        fn other_mouse_down(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.mouse(event, InputState::mouse_down);
        }

        #[unsafe(method(mouseUp:))]
        fn mouse_up(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.mouse(event, InputState::mouse_up);
        }

        #[unsafe(method(rightMouseUp:))]
        fn right_mouse_up(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.mouse(event, InputState::mouse_up);
        }

        #[unsafe(method(otherMouseUp:))]
        fn other_mouse_up(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.mouse(event, InputState::mouse_up);
        }

        #[unsafe(method(mouseMoved:))]
        fn mouse_moved(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.mouse(event, InputState::mouse_moved);
        }

        #[unsafe(method(mouseDragged:))]
        fn mouse_dragged(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.mouse(event, InputState::mouse_moved);
        }

        #[unsafe(method(rightMouseDragged:))]
        fn right_mouse_dragged(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.mouse(event, InputState::mouse_moved);
        }

        #[unsafe(method(otherMouseDragged:))]
        fn other_mouse_dragged(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.mouse(event, InputState::mouse_moved);
        }

        #[unsafe(method(scrollWheel:))]
        fn scroll_wheel(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.mouse(event, InputState::scroll_wheel);
        }

        #[unsafe(method(magnifyWithEvent:))]
        fn magnify(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.mouse(event, InputState::magnified);
        }

        #[unsafe(method(rotateWithEvent:))]
        fn rotate(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.mouse(event, InputState::rotated);
        }

        #[unsafe(method(touchesBeganWithEvent:))]
        fn touches_began(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.touches(event);
        }

        #[unsafe(method(touchesMovedWithEvent:))]
        fn touches_moved(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.touches(event);
        }

        #[unsafe(method(touchesEndedWithEvent:))]
        fn touches_ended(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.touches(event);
        }

        #[unsafe(method(touchesCancelledWithEvent:))]
        fn touches_cancelled(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.touches(event);
        }

        /// The finger that rests on the guest's trackpad has done so for long enough
        /// ([`InputState::rested`]).
        #[unsafe(method(fingerRested:))]
        fn finger_rested(&self, _sender: Option<&NSObject>) {
            let _env = enter_ours();
            if let Ok(mut input) = self.ivars().input.try_borrow_mut() {
                input.rested();
            }
        }

        #[unsafe(method(keyDown:))]
        fn key_down(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.key(event, InputState::key_down);
        }

        #[unsafe(method(keyUp:))]
        fn key_up(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.key(event, InputState::key_up);
        }

        #[unsafe(method(flagsChanged:))]
        fn flags_changed(&self, event: &NSEvent) {
            let _env = enter_ours();
            self.key(event, InputState::flags_changed);
        }
    }

    unsafe impl NSObjectProtocol for DisplayView {}
);

/// Sends an event on to `super` (`send`, a send of `sel`). An exception inside AppKit's handling
/// of it stops at the send and is logged, as `-[NSApplication run]` would log it.
pub(crate) fn pass(sel: &'static str, send: impl FnOnce()) {
    if let Err(caught) = msg::catch(sel, send) {
        log::error!(
            "{sel} raised {}: {}; the event is dropped",
            caught.name,
            caught.reason
        );
    }
}

impl DisplayView {
    /// The view of `window`, `size` points, with a `CAMetalLayer` (module doc).
    pub(crate) fn new(
        mtm: MainThreadMarker,
        window: Arc<Window>,
        borderless: bool,
        size: NSSize,
    ) -> Retained<DisplayView> {
        let layer = new_layer();
        let input = InputState::new(Arc::clone(&window));
        let ivars = ViewIvars {
            window,
            borderless,
            layer,
            input: RefCell::new(input),
            cursors: RefCell::new(CursorCache::new()),
            layout: Cell::new(Layout::default()),
        };
        let frame = NSRect::new(NSPoint::new(0.0, 0.0), size);
        // SAFETY: `initWithFrame:` is NSView's designated initializer, taking an NSRect.
        let this: Retained<DisplayView> = msg::get("initWithFrame:", || unsafe {
            msg_send![super(DisplayView::alloc(mtm).set_ivars(ivars)), initWithFrame: frame]
        });
        let layer: &CAMetalLayer = &this.ivars().layer;
        // A layer-hosting view: the layer first, then the wish for one.
        msg::get("setLayer:", || this.setLayer(Some(layer)));
        msg::get("setWantsLayer:", || this.setWantsLayer(true));
        // The places of the fingers on the trackpad, which a view isn't told unless it asks.
        msg::get("setAllowedTouchTypes:", || {
            this.setAllowedTouchTypes(NSTouchTypeMask::Indirect);
        });
        let options = NSTrackingAreaOptions::MouseMoved
            | NSTrackingAreaOptions::MouseEnteredAndExited
            | NSTrackingAreaOptions::ActiveInKeyWindow
            | NSTrackingAreaOptions::InVisibleRect;
        let owner: &DisplayView = &this;
        // SAFETY: the owner is the view, which receives the area's events; there is no user info.
        let area = msg::get("initWithRect:options:owner:userInfo:", || unsafe {
            NSTrackingArea::initWithRect_options_owner_userInfo(
                NSTrackingArea::alloc(),
                NSRect::ZERO,
                options,
                Some(owner),
                None,
            )
        });
        msg::get("addTrackingArea:", || this.addTrackingArea(&area));
        this
    }

    /// A reference to the view's layer, for the render thread.
    pub(crate) fn layer_ref(&self) -> LayerRef {
        LayerRef::new(&self.ivars().layer)
    }

    /// The render thread's surface's reference to the layer, taken back at the window's end to
    /// be released on the main thread.
    pub(crate) fn take_surface_layer(&self) -> Option<LayerRef> {
        self.ivars().window.surface().take_target()
    }

    /// The last layout ([`DisplayView::relayout`]).
    pub(crate) fn layout(&self) -> Layout {
        self.ivars().layout.get()
    }

    /// Lays the image out again, for the view's size, its window's backing scale and screen, and
    /// the guest's mode; a changed layout goes to the render thread, and moves the cursor's
    /// rectangle.
    pub(crate) fn relayout(&self) {
        let ivars = self.ivars();
        let window = msg::get("window", || self.window());
        let scale = window.as_deref().map_or(1.0, |w| {
            msg::get("backingScaleFactor", || w.backingScaleFactor())
        });
        let insets = match (&window, ivars.borderless) {
            (Some(w), true) => msg::get("screen", || w.screen())
                .map(|screen| super::shell::safe_area(&screen))
                .unwrap_or_default(),
            _ => Insets::default(),
        };
        let bounds = msg::get("bounds", || self.bounds()).size;
        let layout = geometry::layout_shaped(
            (bounds.width, bounds.height),
            scale,
            insets,
            ivars.window.mode(),
            ivars.window.shape(),
        );
        let layer = &ivars.layer;
        if msg::get("contentsScale", || layer.contentsScale()) != scale {
            msg::get("setContentsScale:", || layer.setContentsScale(scale));
        }
        if ivars.layout.replace(layout) != layout {
            log::debug!(
                "layout: {bounds:?} points at scale {scale}, insets {insets:?}: {layout:?}"
            );
            self.invalidate_cursor();
        }
        ivars.window.surface().set_layout(layout);
    }

    /// Whether any of the window is on screen, as last told.
    pub(crate) fn is_visible(&self) -> bool {
        self.ivars().window.surface().is_visible()
    }

    /// Tells the render thread whether any of the window is on screen; the host's screen, kept on
    /// for a video the guest plays, follows (`crate::awake`).
    pub(crate) fn occlusion_changed(&self) {
        let visible = msg::get("window", || self.window()).is_some_and(|w| {
            msg::get("occlusionState", || w.occlusionState())
                .contains(NSWindowOcclusionState::Visible)
        });
        log::debug!(
            "window {:?} visible: {visible}",
            self.ivars().window.title()
        );
        self.ivars().window.surface().set_visible(visible);
        crate::native::follow_video();
    }

    /// The window's title: its `Window`'s, then why the VM or its picture stands, where it does
    /// (`Window::title_note`), then the release chord while a game's lock holds
    /// ([`InputState::title_suffix`]).
    pub(crate) fn refresh_title(&self) {
        let suffix = self
            .ivars()
            .input
            .try_borrow()
            .map_or("", |input| input.title_suffix());
        let window = &self.ivars().window;
        let title = ns_text(&format!(
            "{}{}{suffix}",
            window.title(),
            window.title_note()
        ));
        if let Some(window) = msg::get("window", || self.window()) {
            msg::get("setTitle:", || window.setTitle(&title));
        }
    }

    /// Has AppKit set the cursor's rectangle again (`resetCursorRects`).
    pub(crate) fn invalidate_cursor(&self) {
        if let Some(window) = msg::get("window", || self.window()) {
            msg::get("invalidateCursorRectsForView:", || {
                window.invalidateCursorRectsForView(self);
            });
        }
    }

    /// The guest's cursor or its visibility changed: a pointer driving the guest's mouse may be
    /// the window's again (`input`'s module doc).
    pub(crate) fn cursor_changed(&self) {
        self.ivars().window.take_cursor_refresh();
        self.invalidate_cursor();
        let cx = self.context_now();
        if let Ok(mut input) = self.ivars().input.try_borrow_mut() {
            input.cursor_changed(&cx);
        }
        self.apply_hold();
    }

    /// Holds the host's pointer still while it drives the guest's mouse, or lets it go, as the
    /// input asks ([`InputState::apply_hold`]); the title follows a hold applied, naming the
    /// release chord while the lock holds.
    fn apply_hold(&self) {
        let applied = self
            .ivars()
            .input
            .try_borrow_mut()
            .is_ok_and(|mut input| input.apply_hold(|point| self.global_point(point)));
        if applied {
            self.refresh_title();
        }
    }

    /// Puts the host's pointer over the guest's pixel `at` of `mode` in the image, where a drag
    /// gone past another window's image's edge ended over this window's display
    /// ([`input::put_pointer`]).
    pub(crate) fn put_pointer(&self, at: (u16, u16), mode: (u16, u16)) {
        let point = beyond::point_of(at, self.ivars().layout.get().image, mode);
        if let Some(global) = self.global_point(point) {
            input::put_pointer(global);
            log::debug!(
                "window {:?}: the drag past another image's edge ended here: the pointer goes to {point:?}",
                self.ivars().window.title()
            );
        }
    }

    /// `point`, in the view's flipped points, in the displays' global coordinates (the main
    /// display's top left the origin, y down), where the view is in a window.
    fn global_point(&self, point: (f64, f64)) -> Option<CGPoint> {
        let window = msg::get("window", || self.window())?;
        let in_window = msg::get("convertPoint:toView:", || {
            self.convertPoint_toView(NSPoint::new(point.0, point.1), None)
        });
        Some(global_of(&window, in_window))
    }

    /// The cursor rectangle over the image, with the guest's cursor, invisible while the window
    /// draws it itself (`handle`'s module doc); none (the host's arrow) before the guest has set
    /// one.
    fn add_cursor_rect(&self) {
        let ivars = self.ivars();
        let guest = ivars.window.guest();
        let image = ivars.layout.get().image;
        let per_pixel = geometry::cursor_points_per_pixel(image, guest.mode.unwrap_or((0, 0)));
        let cursor = ivars.cursors.try_borrow_mut().ok().and_then(|mut cursors| {
            cursors.cursor(
                guest.cursor.as_deref(),
                guest.host_cursor_visible(),
                per_pixel,
                self.mtm(),
            )
        });
        if let Some(cursor) = cursor {
            msg::get("addCursorRect:cursor:", || {
                self.addCursorRect_cursor(ns_rect(image), &cursor);
            });
        }
    }

    /// What the view knows as `event` reaches it; the event's point when `located`.
    fn context(&self, event: &NSEvent, located: bool) -> ViewContext {
        let mut cx = self.context_now();
        cx.at.point = located.then(|| {
            let location = msg::get("locationInWindow", || event.locationInWindow());
            let point = msg::get("convertPoint:fromView:", || {
                self.convertPoint_fromView(location, None)
            });
            (point.x, point.y)
        });
        cx
    }

    /// What the view knows with no event: no point.
    fn context_now(&self) -> ViewContext {
        let window_is_key = msg::get("window", || self.window())
            .is_some_and(|w| msg::get("isKeyWindow", || w.isKeyWindow()));
        ViewContext {
            at: At {
                point: None,
                image: self.ivars().layout.get().image,
                guest: self.ivars().window.mode(),
                cursor: self.ivars().window.shown_cursor_at(),
            },
            window_is_key,
        }
    }

    /// Gives a mouse or scroll event to the input with `f`, and applies its hold.
    fn mouse(&self, event: &NSEvent, f: impl FnOnce(&mut InputState, &NSEvent, &ViewContext)) {
        let cx = self.context(event, true);
        if let Ok(mut input) = self.ivars().input.try_borrow_mut() {
            f(&mut input, event, &cx);
        }
        self.apply_hold();
    }

    /// Gives the fingers on the trackpad to the input ([`InputState::touches`]).
    fn touches(&self, event: &NSEvent) {
        let rests =
            (self.ivars().input.try_borrow_mut()).is_ok_and(|mut input| input.touches(event, self));
        if rests {
            let after = f64::from(touch::REST_MS) / 1000.0;
            // SAFETY: `fingerRested:` is the view's own and takes an object or none; the run loop
            // keeps the view until it has called it.
            msg::get("performSelector:withObject:afterDelay:", || unsafe {
                let none: Option<&NSObject> = None;
                let _: () = msg_send![
                    self,
                    performSelector: sel!(fingerRested:),
                    withObject: none,
                    afterDelay: after
                ];
            });
        }
    }

    /// Gives a key event to the input with `f`, and applies its hold (the release chord's end of a
    /// game's lock).
    fn key(&self, event: &NSEvent, f: impl FnOnce(&mut InputState, &NSEvent)) {
        if let Ok(mut input) = self.ivars().input.try_borrow_mut() {
            f(&mut input, event);
        }
        self.apply_hold();
    }

    /// The application saw `event` while this view's window is key, before AppKit dispatches
    /// it: true when the input took it.
    pub(crate) fn app_send_event(&self, event: &NSEvent) -> bool {
        let located = self.is_located_here(event);
        let cx = self.context(event, located);
        let taken = self
            .ivars()
            .input
            .try_borrow_mut()
            .is_ok_and(|mut input| input.app_send_event(event, &cx));
        self.apply_hold();
        taken
    }

    /// Whether `event` is a mouse or scroll event in this view's window.
    fn is_located_here(&self, event: &NSEvent) -> bool {
        let located = matches!(
            msg::get("type", || event.r#type()),
            NSEventType::LeftMouseDown
                | NSEventType::LeftMouseUp
                | NSEventType::RightMouseDown
                | NSEventType::RightMouseUp
                | NSEventType::OtherMouseDown
                | NSEventType::OtherMouseUp
                | NSEventType::MouseMoved
                | NSEventType::LeftMouseDragged
                | NSEventType::RightMouseDragged
                | NSEventType::OtherMouseDragged
                | NSEventType::ScrollWheel
        );
        located
            && msg::get("window", || self.window()).is_some_and(|w| {
                msg::get("windowNumber", || w.windowNumber())
                    == msg::get("windowNumber", || event.windowNumber())
            })
    }

    /// The window became key.
    pub(crate) fn focus_gained(&self) {
        let window = &self.ivars().window;
        crate::clipboard::focus(window.id(), window.callbacks(), true);
        super::post_main(|_| crate::clipboard::settle());
        if let Ok(mut input) = self.ivars().input.try_borrow_mut() {
            input.focus_gained();
        }
    }

    /// The window stopped being key.
    pub(crate) fn focus_lost(&self) {
        crate::clipboard::focus(self.ivars().window.id(), None, false);
        super::post_main(|_| crate::clipboard::settle());
        if let Ok(mut input) = self.ivars().input.try_borrow_mut() {
            input.focus_lost();
        }
        self.apply_hold();
    }

    /// Tells the window the host screen it fills now, where it is borderless
    /// ([`Window::filled_screen`]).
    pub(crate) fn fills(&self, screen: Option<crate::screens::HostScreen>) {
        self.ivars().window.fills(screen);
    }

    /// Tells the window the host screen it is on now, where it is titled ([`Window::is_on`]).
    pub(crate) fn is_on(&self, screen: Option<crate::screens::HostScreen>) {
        self.ivars().window.is_on(screen);
    }

    /// The window is closing, or about to: every key held goes up, and a game's lock lets the
    /// pointer go.
    pub(crate) fn window_closing(&self) {
        if let Ok(mut input) = self.ivars().input.try_borrow_mut() {
            input.window_closing();
        }
        self.apply_hold();
    }

    /// The person closed the window: the input lets go, then the person is asked whether to turn
    /// the VM off, where the host would hear of it (`crate::close`); Turn Off tells the host, which
    /// ends the VM ([`shell::answered`]). The window stays until the display's release closes it.
    pub(crate) fn close_requested(&self) {
        log::info!(
            "window {:?}: closed by the person",
            self.ivars().window.title()
        );
        self.window_closing();
        match close::request(self.host_hears()) {
            Step::Nothing | Step::Resume => {}
            Step::Ask => self.ask(vec![self.ivars().window.id()]),
            Step::Tell => self.tell_host(),
        }
    }

    /// The GPU's device is lost and the picture stands still: the title says so, and the person is
    /// told as a close asks (`crate::close`), the input let go first.
    pub(crate) fn gpu_lost(&self) {
        self.window_closing();
        if close::gpu_lost(self.host_hears()) == Step::Ask {
            self.ask(vec![self.ivars().window.id()]);
        }
        self.stood();
    }

    /// Why the VM stands changed: the title and the hold of the pointer follow ([`Self::stood`]), and
    /// while the VM is stopped the person is told as a close asks (`crate::close`), the input let go
    /// first.
    pub(crate) fn standing_changed(&self) {
        if close::stands() {
            self.window_closing();
            if close::standing_changed(self.host_hears()) == Step::Ask {
                self.ask(vec![self.ivars().window.id()]);
            }
        }
        self.stood();
    }

    /// Whether the VM or its picture stands may have changed: the window holds no pointer while one
    /// does (`Window::stands`), and the title follows.
    fn stood(&self) {
        if let Ok(mut input) = self.ivars().input.try_borrow_mut() {
            input.stands(self.ivars().window.stands());
        }
        self.apply_hold();
        self.refresh_title();
    }

    /// Whether the host would hear of a close: the window lives, and the host gave a close
    /// callback.
    pub(crate) fn host_hears(&self) -> bool {
        self.ivars()
            .window
            .callbacks()
            .is_some_and(|callbacks| callbacks.close.is_some())
    }

    /// Tells the host the person closed the window, which ends the VM.
    pub(crate) fn tell_host(&self) {
        let close = self.ivars().window.callbacks().and_then(|c| c.close);
        if let Some(close) = close {
            close();
        }
    }

    /// Has the host run the VM again.
    pub(crate) fn resume_vm(&self) {
        let resume = self.ivars().window.callbacks().and_then(|c| c.resume);
        if let Some(resume) = resume {
            resume();
        }
    }

    /// Asks the person whether to turn the VM off, for windows `ids`, in a sheet on this view's
    /// window (`super::alert`); the answer goes to [`shell::answered`]. A view out of its window
    /// asks nothing.
    pub(crate) fn ask(&self, ids: Vec<u64>) {
        let mtm = self.mtm();
        match msg::get("window", || self.window()) {
            Some(window) => alert::ask(&window, ids, mtm),
            None => shell::answered(&ids, Answer::Cancel, mtm),
        }
    }
}

/// The key window's view, when it is a display's.
pub(crate) fn key_view(mtm: MainThreadMarker) -> Option<Retained<DisplayView>> {
    let app = shared_app(mtm);
    let window = msg::get("keyWindow", || app.keyWindow())?;
    let content = msg::get("contentView", || window.contentView())?;
    msg::get("isKindOfClass:", || content.downcast::<DisplayView>()).ok()
}

/// Whether the key window's view, a display's, takes `event` before AppKit dispatches it.
pub(crate) fn key_view_takes(event: &NSEvent, mtm: MainThreadMarker) -> bool {
    key_view(mtm).is_some_and(|view| view.app_send_event(event))
}

/// A new `CAMetalLayer`, set up for the window (module doc).
fn new_layer() -> Retained<CAMetalLayer> {
    let layer = msg::get("new", CAMetalLayer::new);
    configure_layer(&layer);
    layer
}

/// `in_window`, a point in `window`'s coordinates, in the displays' global coordinates: the main
/// display's top left the origin, y down.
pub(crate) fn global_of(window: &NSWindow, in_window: NSPoint) -> CGPoint {
    let on_screen = msg::get("convertPointToScreen:", || {
        window.convertPointToScreen(in_window)
    });
    let main = CGDisplayBounds(CGMainDisplayID());
    CGPoint::new(on_screen.x, main.size.height - on_screen.y)
}

/// `rect` as an NSRect in the flipped view's points.
fn ns_rect(rect: Rect) -> NSRect {
    NSRect::new(
        NSPoint::new(rect.x as CGFloat, rect.y as CGFloat),
        NSSize::new(rect.width as CGFloat, rect.height as CGFloat),
    )
}

#[cfg(test)]
mod tests {
    use objc2::{ClassType, sel};
    use objc2_metal::MTLPixelFormat;

    use super::*;

    /// A layer is BGRA8 and opaque, and its drawables are not framebuffer-only: the swapchain's
    /// images take transfers
    #[test]
    fn a_layer_is_bgra8_opaque_and_takes_transfers() {
        let layer = new_layer();
        assert!(!layer.framebufferOnly());
        assert_eq!(layer.pixelFormat(), MTLPixelFormat::BGRA8Unorm);
        assert!(layer.isOpaque());
    }

    /// The view answers the trackpad's events itself, by the names AppKit sends them under
    #[test]
    fn the_view_takes_the_trackpad_s_events() {
        for sel in [
            sel!(scrollWheel:),
            sel!(magnifyWithEvent:),
            sel!(rotateWithEvent:),
            sel!(touchesBeganWithEvent:),
            sel!(touchesMovedWithEvent:),
            sel!(touchesEndedWithEvent:),
            sel!(touchesCancelledWithEvent:),
        ] {
            let ours = DisplayView::class().instance_method(sel).unwrap();
            let appkit = NSResponder::class().instance_method(sel).unwrap();
            assert!(!std::ptr::eq(ours, appkit), "{sel}");
        }
    }
}
