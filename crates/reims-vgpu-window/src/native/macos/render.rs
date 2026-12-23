//! A window's render thread, which draws the display's current frame into the window's
//! `CAMetalLayer` when there is something new to show, and the [`Surface`] it shares with the
//! window and its view.
//!
//! One thread per window (`reims-vgpu.window`), started when the window attaches. It waits until
//! there is something to draw: a new guest frame, a new layout (the view resized or moved to a
//! screen of another scale, or the guest set a mode), the window showing again, or a change of
//! the guest's cursor where the window draws it ([`Window::drawn_cursor`], which each draw hands
//! the sink), whose changes alone are drawn at most once a refresh of the window's screen, where
//! they last put it (`crate::pace`). It draws only while the window is at least partly visible, once its layer and
//! layout exist.
//!
//! Each draw goes through the sink's presenter over a Vulkan surface of the layer
//! ([`super::metal_surface::LayerTarget`]), as on Linux (`crate::present`): made at the first
//! draw, tried again after [`RETRY`](crate::present::RETRY) where no image came in time, made again
//! where one ends, and a frame that did not show is drawn again.
//! Its swapchain sizes the layer's drawables (from the layer's bounds and scale, which the view
//! keeps), and takes them. The presenter goes before the thread lets its reference to the layer
//! go.
//!
//! Requests that come while it draws fold into one: it draws the latest frame once more. It
//! copies the sink out of the window's lock before a draw, and holds no lock of the window's
//! while it draws.
//!
//! It ends at the window's end ([`Surface::close`]). Nothing joins it: a release that races a
//! draw ends the display on this thread (the draw's hold on the display is then the last one),
//! and the window's end waits for nothing. The thread holds the window, so the window's last
//! reference may go here.
//!
//! **The layer off the main thread.** objc2 does not make a `CAMetalLayer` `Send`. This thread
//! only has a presenter make a Vulkan surface of it, whose driver retains it and sets it up as
//! any thread may (`metal_surface`). Its reference to the layer is released on the main thread,
//! as the view's is ([`LayerRef`]).

use std::sync::Arc;
use std::time::Duration;

use objc2::Message;
use objc2::rc::Retained;
use objc2_core_graphics::{CGColor, CGColorSpace, kCGColorBlack, kCGColorSpaceSRGB};
use objc2_metal::MTLPixelFormat;
use objc2_quartz_core::CAMetalLayer;
use reims_vgpu_vulkan::core::rt::spawn_named;
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex};
use reims_vgpu_vulkan::exit_gate;
use reims_vgpu_vulkan::os::OsThreads;
use reims_vgpu_vulkan::os::msg;

use super::main_thread::post_main;
use super::metal_surface::LayerTarget;
use crate::geometry::Layout;
use crate::handle::Window;
use crate::pace::{CursorPace, DEFAULT_REFRESH};
use crate::present::Presenting;

/// The render thread's stack.
const STACK: usize = 512 * 1024;

/// A window's `CAMetalLayer`, as the render thread holds it.
///
/// Made on the main thread with the view, and released on the main thread: the surface's
/// reference is taken back there at the window's end ([`Surface::take_layer`]), and the render
/// thread posts its own there as it ends.
pub(crate) struct LayerRef(Retained<CAMetalLayer>);

// SAFETY: the render thread only retains the layer and makes a Vulkan surface of it, whose driver
// retains it and sets it up as any thread may, and lets its retain go before the layer's last
// (`metal_surface`); every release of a `LayerRef` is on the main thread (above).
unsafe impl Send for LayerRef {}

impl LayerRef {
    /// A reference to `layer`, made on the main thread.
    pub(crate) fn new(layer: &CAMetalLayer) -> LayerRef {
        LayerRef(layer.retain())
    }

    /// The layer's pointer, which a Vulkan surface is made of (`metal_surface`).
    pub(crate) fn as_ptr(&self) -> *const std::ffi::c_void {
        Retained::as_ptr(&self.0).cast()
    }

    /// Another reference to the same layer.
    fn retain(&self) -> LayerRef {
        LayerRef(self.0.clone())
    }
}

/// Sets up `layer` in BGRA8, tagged sRGB, opaque on black, its drawables not framebuffer-only,
/// as the swapchain's images take transfers: with no colour space, Core Animation shows the
/// pixels in the screen's own gamut, oversaturated on a P3 screen. The swapchain sets the layer's
/// device. On the main thread, before the render thread has the layer.
pub(crate) fn configure_layer(layer: &CAMetalLayer) {
    msg::get("setPixelFormat:", || {
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    });
    // SAFETY: `kCGColorSpaceSRGB` is a constant CoreGraphics defines.
    let srgb = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceSRGB }));
    msg::get("setColorspace:", || layer.setColorspace(srgb.as_deref()));
    // SAFETY: `kCGColorBlack` is a constant CoreGraphics defines.
    let black = CGColor::constant_color(Some(unsafe { kCGColorBlack }));
    msg::get("setBackgroundColor:", || {
        layer.setBackgroundColor(black.as_deref());
    });
    msg::get("setOpaque:", || layer.setOpaque(true));
    msg::get("setFramebufferOnly:", || layer.setFramebufferOnly(false));
}

/// What the render thread draws with, shared with the window and its view.
#[derive(Debug, Default)]
pub(crate) struct Surface {
    state: Mutex<SurfaceState>,
    wake: Condvar,
}

/// The surface's state.
struct SurfaceState {
    /// The view's layer, once the window has opened on the main thread.
    layer: Option<LayerRef>,
    /// Where the drawable and the image are, once the view has laid out.
    layout: Option<Layout>,
    /// Whether any part of the window is on screen (its occlusion state).
    visible: bool,
    /// Something new to show: a frame, a layout, the window showing again.
    dirty: bool,
    /// A change of the guest's cursor where the window draws it, drawn at most once a
    /// [`SurfaceState::refresh`] (`crate::pace`).
    cursor: CursorPace,
    /// A refresh of the window's screen ([`Surface::set_refresh`]).
    refresh: Duration,
    /// The window has ended: the render thread ends.
    closed: bool,
}

impl Default for SurfaceState {
    fn default() -> SurfaceState {
        SurfaceState {
            layer: None,
            layout: None,
            visible: false,
            dirty: false,
            cursor: CursorPace::default(),
            refresh: DEFAULT_REFRESH,
            closed: false,
        }
    }
}

impl std::fmt::Debug for SurfaceState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SurfaceState")
            .field("layer", &self.layer.is_some())
            .field("layout", &self.layout)
            .field("visible", &self.visible)
            .field("dirty", &self.dirty)
            .field("cursor", &self.cursor)
            .field("refresh", &self.refresh)
            .field("closed", &self.closed)
            .finish()
    }
}

/// A draw the render thread takes: the layer, the first time, and the layout.
struct Work {
    layer: Option<LayerRef>,
    layout: Layout,
}

impl SurfaceState {
    /// The draw to make now, if any: something new, or a change of the cursor's that is due
    /// (`crate::pace`), the window visible, its layer and layout there. `want_layer` asks for a
    /// reference to the layer.
    fn take(&mut self, want_layer: bool) -> Option<Work> {
        let now = super::now();
        if !((self.dirty || self.cursor.is_due(now, self.refresh)) && self.visible) {
            return None;
        }
        let (Some(layer), Some(layout)) = (&self.layer, self.layout) else {
            return None;
        };
        self.dirty = false;
        self.cursor.drawn(now);
        Some(Work {
            layer: want_layer.then(|| layer.retain()),
            layout,
        })
    }

    /// How long to wait for a change of the cursor's to be due, where one waits and would be
    /// drawn then; else none, and only a request wakes the render thread.
    fn cursor_wait(&self) -> Option<Duration> {
        if !(self.visible && self.layer.is_some() && self.layout.is_some()) {
            return None;
        }
        self.cursor.wait(super::now(), self.refresh)
    }

    /// The draw to make again after a presenter's that had no image in time (`layout`): the
    /// newest, else the same, while the window is visible. None while it is not: the draw waits
    /// for it to show, which asks for one ([`Surface::set_visible`]).
    fn retake(&mut self, want_layer: bool, layout: Layout) -> Option<Work> {
        if !self.visible {
            return None;
        }
        Some(self.take(want_layer).unwrap_or(Work {
            layer: None,
            layout,
        }))
    }
}

impl Surface {
    /// An empty surface: no layer, no layout, not visible.
    pub(crate) fn new() -> Surface {
        Surface::default()
    }

    /// Changes the state with `f` and wakes the render thread.
    fn update(&self, f: impl FnOnce(&mut SurfaceState)) {
        f(&mut self.state.lock());
        self.wake.notify_all();
    }

    /// The view's layer, on the main thread as the window opens.
    pub(crate) fn set_layer(&self, layer: LayerRef) {
        self.update(|s| {
            s.layer = Some(layer);
            s.dirty = true;
        });
    }

    /// The surface's reference to the layer, taken back on the main thread at the window's end,
    /// to be released there.
    pub(crate) fn take_layer(&self) -> Option<LayerRef> {
        self.state.lock().layer.take()
    }

    /// The view's layout: a changed one is drawn.
    pub(crate) fn set_layout(&self, layout: Layout) {
        self.update(|s| {
            if s.layout != Some(layout) {
                s.layout = Some(layout);
                s.dirty = true;
            }
        });
    }

    /// Whether the window is at least partly on screen: nothing is drawn while it is not, and it
    /// is drawn again when it shows.
    pub(crate) fn set_visible(&self, visible: bool) {
        self.update(|s| {
            if visible && !s.visible {
                s.dirty = true;
            }
            s.visible = visible;
        });
    }

    /// The guest presented a frame: it is drawn.
    pub(crate) fn request_draw(&self) {
        self.update(|s| s.dirty = true);
    }

    /// A look of the presenter's asked now ([`crate::Window::look_now`]): nothing on macOS, where
    /// no presenter looks (a window's plane is Linux's, under Wayland).
    pub(crate) fn request_look(&self) {}

    /// The guest's cursor changed where the window draws it: drawn at most once a refresh of
    /// the window's screen (`crate::pace`).
    pub(crate) fn request_cursor_draw(&self) {
        self.update(|s| s.cursor.ask());
    }

    /// The window's screen refreshes every `refresh`: the cursor's changes are drawn at most
    /// that often.
    pub(crate) fn set_refresh(&self, refresh: Duration) {
        self.update(|s| s.refresh = refresh);
    }

    /// The window's end: the render thread ends.
    pub(crate) fn close(&self) {
        self.update(|s| s.closed = true);
    }

    /// Waits for the next draw; `None` at the window's end. `retry` asks for a draw of that
    /// layout again after its wait, where nothing newer comes first.
    fn next(&self, want_layer: bool, retry: Option<(Layout, Duration)>) -> Option<Work> {
        let mut state = self.state.lock();
        if let Some((layout, wait)) = retry
            && !state.closed
        {
            self.wake.wait_for(&mut state, wait);
            if state.closed {
                return None;
            }
            if let Some(work) = state.retake(want_layer, layout) {
                return Some(work);
            }
        }
        loop {
            if state.closed {
                return None;
            }
            if let Some(work) = state.take(want_layer) {
                return Some(work);
            }
            match state.cursor_wait() {
                Some(left) => {
                    self.wake.wait_for(&mut state, left);
                }
                None => self.wake.wait(&mut state),
            }
        }
    }
}

/// Starts `window`'s render thread.
pub(crate) fn start(window: Arc<Window>) {
    spawn_named(
        &OsThreads::new(),
        "reims-vgpu.window",
        STACK,
        Box::new(()),
        move || run(&window),
    );
}

/// The render thread's body: draws until the window's end, then lets its presenter go, and hands
/// its reference to the layer to the main thread.
fn run(window: &Window) {
    let surface = window.surface();
    let mut layer: Option<LayerRef> = None;
    let mut presenting = Presenting::new(window.port());
    let mut retry = None;
    while let Some(work) = surface.next(layer.is_none(), retry.take()) {
        // A frame is a step of the exit gate's: the process's exit waits for the frame in
        // progress, and the next one parks the thread for good.
        let Some(_step) = exit_gate::step() else {
            exit_gate::stay()
        };
        if work.layer.is_some() {
            layer = work.layer;
        }
        let Some(layer) = &layer else {
            continue;
        };
        // The sink is copied out of the window's lock: none is held while it draws.
        let Some(sink) = window.sink() else {
            continue;
        };
        let cursor = window.drawn_cursor();
        if presenting.needs_presenter() {
            presenting.make(|| sink.presenter(&LayerTarget(layer)), || None);
        }
        let again = presenting.draw(
            work.layout.drawable,
            work.layout.screen_scale,
            work.layout.place(),
            cursor.as_ref(),
            None,
        );
        retry = again.map(|wait| (work.layout, wait));
        if presenting.shown() {
            window.set_shown();
        }
        if presenting.take_loss() {
            super::gpu_lost(window.id());
        }
    }
    // The swapchain and the surface go before the layer under them.
    drop(presenting);
    if let Some(layer) = layer {
        post_main(move |_| drop(layer));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{self, Insets};
    use crate::present::RETRY;

    /// A layout for a 100×50 point view at scale 2.
    fn a_layout() -> Layout {
        geometry::layout((100.0, 50.0), 2.0, Insets::default(), Some((1920, 1080)))
    }

    /// A layer, made off the main thread as Core Animation allows.
    fn a_layer() -> LayerRef {
        LayerRef(CAMetalLayer::new())
    }

    /// Nothing is drawn while the window is hidden, and the window is drawn again as it shows
    #[test]
    fn a_hidden_window_is_drawn_when_it_shows() {
        let mut s = SurfaceState {
            layer: Some(a_layer()),
            layout: Some(a_layout()),
            dirty: true,
            ..SurfaceState::default()
        };
        assert!(s.take(false).is_none());
        s.visible = true;
        assert!(s.take(false).is_some());
        assert!(s.take(false).is_none(), "one draw per request");
    }

    /// Nothing is drawn before the view has a layer and a layout
    #[test]
    fn nothing_is_drawn_before_the_layer_and_layout() {
        let mut s = SurfaceState {
            visible: true,
            dirty: true,
            ..SurfaceState::default()
        };
        assert!(s.take(false).is_none());
        s.layout = Some(a_layout());
        assert!(s.take(false).is_none());
        s.layer = Some(a_layer());
        let work = s.take(true).unwrap();
        assert!(work.layer.is_some());
        assert_eq!(work.layout, a_layout());
    }

    /// Showing again, a new layout and a new frame each ask for a draw; an unchanged layout
    /// does not
    #[test]
    fn what_asks_for_a_draw() {
        let surface = Surface::new();
        surface.set_layer(a_layer());
        surface.set_layout(a_layout());
        surface.set_visible(true);
        assert!(surface.state.lock().take(false).is_some());
        surface.set_layout(a_layout());
        assert!(surface.state.lock().take(false).is_none());
        surface.request_draw();
        assert!(surface.state.lock().take(false).is_some());
        surface.set_visible(false);
        surface.set_visible(true);
        assert!(surface.state.lock().take(false).is_some());
        surface.close();
        assert!(surface.next(false, None).is_none());
        drop(surface.take_layer());
    }

    /// A surface visible, laid out with `layout` and drawn once, with no draw left to make.
    fn drawn_with(layout: Layout) -> Surface {
        let surface = Surface::new();
        surface.set_layer(a_layer());
        surface.set_layout(layout);
        surface.set_visible(true);
        assert!(surface.state.lock().take(false).is_some(), "the first draw");
        assert!(surface.state.lock().take(false).is_none(), "nothing left");
        surface
    }

    /// A window resized while the guest presents nothing is drawn at its new size: the new
    /// layout alone asks for the draw, with no new frame, as the device asks for none while the
    /// guest's scanout shows and the host's dirty log saw no write
    #[test]
    fn a_resized_layout_asks_a_draw_with_no_new_frame() {
        let surface = drawn_with(a_layout());
        let resized = geometry::layout((200.0, 120.0), 2.0, Insets::default(), Some((1920, 1080)));
        assert_ne!(resized, a_layout());
        surface.set_layout(resized);
        let work = surface.state.lock().take(false);
        assert_eq!(
            work.map(|w| w.layout),
            Some(resized),
            "drawn at the new size"
        );
        assert!(surface.state.lock().take(false).is_none(), "once");
        drop(surface.take_layer());
    }

    /// A window moved to a screen of another backing scale while the guest presents nothing is
    /// drawn at that scale: the layout at the new scale alone asks for the draw, with no new
    /// frame
    #[test]
    fn a_layout_at_another_scale_asks_a_draw_with_no_new_frame() {
        let surface = drawn_with(a_layout());
        let rescaled = geometry::layout((100.0, 50.0), 1.0, Insets::default(), Some((1920, 1080)));
        assert_ne!(rescaled, a_layout());
        surface.set_layout(rescaled);
        let work = surface.state.lock().take(false);
        assert_eq!(
            work.map(|w| w.layout),
            Some(rescaled),
            "drawn at the new scale"
        );
        assert!(surface.state.lock().take(false).is_none(), "once");
        drop(surface.take_layer());
    }

    /// A window uncovered while the guest presents nothing is drawn again with no new frame. The
    /// window server composites every window and keeps its layer's contents, so a window partly
    /// covered and uncovered needs no draw, and AppKit tells only a change of its occlusion state
    /// (the view's `occlusion_changed`): a window fully covered and then uncovered is told it
    /// shows, and that alone asks for the draw
    #[test]
    fn an_uncovered_window_asks_a_draw_with_no_new_frame() {
        let surface = drawn_with(a_layout());
        surface.set_visible(false);
        assert!(
            surface.state.lock().take(false).is_none(),
            "nothing while covered"
        );
        surface.set_visible(true);
        assert!(
            surface.state.lock().take(false).is_some(),
            "an uncovered window was not drawn"
        );
        assert!(surface.state.lock().take(false).is_none(), "once");
        drop(surface.take_layer());
    }

    /// The guest's cursor moved on its own several times inside one refresh of the window's
    /// screen (60 Hz, where the window is told no other rate), where the window draws it: one
    /// draw, at the last place, not one a move. A run whose moves took more than half a
    /// refresh (a loaded host) is tried again
    #[test]
    fn guest_cursor_moves_inside_one_refresh_are_drawn_once() {
        const MOVES: u16 = 8;
        for _ in 0..5 {
            let window = Window::new(
                crate::config::WindowConfig::default(),
                0,
                crate::handle::title(0),
            );
            window.cursor_glyph(1, 1, (0, 0), &[255; 4]);
            window.guest_mode(64, 32);
            window.cursor_show(true);
            window.cursor_at((1, 1));
            window.cursor_at((2, 1));
            assert!(
                window.drawn_cursor().is_some(),
                "the guest leads its cursor"
            );
            let surface = window.surface();
            surface.set_layer(a_layer());
            surface.set_layout(a_layout());
            surface.set_visible(true);
            assert!(surface.state.lock().take(false).is_some(), "the first draw");
            let start = super::super::now();
            let mut draws = 0;
            for x in 0..MOVES {
                window.cursor_at((10 + x, 1));
                draws += usize::from(surface.state.lock().take(false).is_some());
            }
            let took = super::super::now().saturating_duration_since(start);
            std::thread::sleep(std::time::Duration::from_millis(40));
            draws += usize::from(surface.state.lock().take(false).is_some());
            if took > std::time::Duration::from_millis(8) {
                window.close();
                drop(surface.take_layer());
                continue;
            }
            assert_eq!(draws, 1, "{MOVES} moves inside one refresh");
            assert_eq!(
                window.drawn_cursor().map(|c| c.at),
                Some((10 + MOVES - 1, 1)),
                "drawn at the last place"
            );
            assert!(surface.state.lock().take(false).is_none(), "nothing more");
            window.close();
            drop(surface.take_layer());
            return;
        }
        panic!("every run's moves took more than half a refresh");
    }

    /// A presenter's draw with no image in time comes again, the newest layout first, while the
    /// window is visible; hidden, it waits for the window to show
    #[test]
    fn a_draw_with_no_image_comes_again_while_visible() {
        let surface = Surface::new();
        surface.set_layer(a_layer());
        surface.set_layout(a_layout());
        surface.set_visible(true);
        let work = surface.next(true, None).unwrap();
        assert!(work.layer.is_some());
        let again = surface.next(false, Some((work.layout, RETRY))).unwrap();
        assert_eq!(again.layout, a_layout(), "the draw comes again");
        assert!(again.layer.is_none());
        let mut s = SurfaceState {
            layer: Some(a_layer()),
            layout: Some(a_layout()),
            ..SurfaceState::default()
        };
        assert!(s.retake(false, a_layout()).is_none(), "hidden, it does not");
        s.visible = true;
        assert!(s.retake(false, a_layout()).is_some(), "visible, it does");
        drop(s.layer.take());
        drop(surface.take_layer());
    }
}
