//! A window's render thread, which draws the display's current frame into the window's
//! `CAMetalLayer` when there is something new to show.
//!
//! One thread per window (`reims-vgpu.window`), started when the window attaches. It waits on the
//! [`Surface`] it shares with the window and its view, which says when there is something to draw
//! (`crate::surface`), and draws only while the window is at least partly visible.
//!
//! Each draw goes through the sink's presenter over a Vulkan surface of the layer
//! ([`super::metal_surface::LayerTarget`]), as on Linux (`crate::present`): made at the first
//! draw, tried again after [`RETRY`](crate::present::RETRY) where no image came in time, made again
//! where one ends, and a frame that did not show is drawn again.
//! Its swapchain sizes the layer's drawables (from the layer's bounds and scale, which the view
//! keeps), and takes them. The presenter goes before the thread lets its reference to the layer
//! go.
//!
//! It copies the sink out of the window's lock before a draw, and holds no lock of the window's
//! while it draws.
//!
//! It ends at the window's end (`Surface::close`). Nothing joins it: a release that races a
//! draw ends the display on this thread (the draw's hold on the display is then the last one),
//! and the window's end waits for nothing. The thread holds the window, so the window's last
//! reference may go here.
//!
//! **The layer off the main thread.** objc2 does not make a `CAMetalLayer` `Send`. This thread
//! only has a presenter make a Vulkan surface of it, whose driver retains it and sets it up as
//! any thread may (`metal_surface`). Its reference to the layer is released on the main thread,
//! as the view's is ([`LayerRef`]).

use std::sync::Arc;

use objc2::Message;
use objc2::rc::Retained;
use objc2_core_graphics::{CGColor, CGColorSpace, kCGColorBlack, kCGColorSpaceSRGB};
use objc2_metal::MTLPixelFormat;
use objc2_quartz_core::CAMetalLayer;
use reims_vgpu_vulkan::core::work::{DRIVER_STACK, spawn_named};
use reims_vgpu_vulkan::exit_gate;
use reims_vgpu_vulkan::os::OsThreads;
use reims_vgpu_vulkan::os::msg;

use super::main_thread::post_main;
use super::metal_surface::LayerTarget;
use crate::handle::Window;
use crate::present::Presenting;
use crate::surface::{self, Next};

/// A window's `CAMetalLayer`, as the render thread holds it.
///
/// Made on the main thread with the view, and released on the main thread: the surface's
/// reference is taken back there at the window's end (`Surface::take_target`), and the render
/// thread posts its own there as it ends.
#[derive(Clone)]
pub(crate) struct LayerRef(Retained<CAMetalLayer>);

/// Its name alone: a layer's own description is Core Animation's, asked of the layer.
impl std::fmt::Debug for LayerRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LayerRef")
    }
}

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

impl surface::Target for LayerRef {
    const LOOKS: bool = false;
}

/// What the window and its view tell the render thread (`crate::surface`).
pub(crate) type Surface = surface::Surface<LayerRef>;

/// Starts `window`'s render thread.
pub(crate) fn start(window: Arc<Window>) {
    spawn_named(
        &OsThreads::new(),
        "reims-vgpu.window",
        DRIVER_STACK,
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
    while let Some(next) = surface.next(layer.is_none(), retry.take(), None) {
        // A frame is a step of the exit gate's: the process's exit waits for the frame in
        // progress, and the next one parks the thread for good.
        let Some(_step) = exit_gate::step() else {
            exit_gate::stay()
        };
        // No presenter looks here ([`surface::Target::LOOKS`]).
        let Next::Draw(work) = next else {
            continue;
        };
        if work.target.is_some() {
            layer = work.target;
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
        if work.hidden {
            presenting.hidden();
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
        window.picture_gone(presenting.is_gone());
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

/// A layer no view has, made off the main thread as Core Animation allows, for a window's tests.
#[cfg(test)]
pub(crate) fn a_target() -> LayerRef {
    LayerRef(CAMetalLayer::new())
}
