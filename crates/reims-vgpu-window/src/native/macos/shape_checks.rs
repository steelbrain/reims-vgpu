//! Checks of a window that keeps a shape (`crate::geometry::Shape`) that need the process's main
//! thread, which AppKit runs on: the test harness runs each test on a thread of its own, so the
//! crate's `shape_checks` test, a harness of its own (`tests/shape_checks.rs`), runs these from
//! its `main` (`crate::shape_checks`). No window is ever ordered on screen, and the process's
//! activation policy is prohibited, so it shows in neither the Dock nor the menu bar.
//!
//! Each check answers a line saying what it checked, or why it failed.

use std::sync::Arc;

use objc2::rc::Retained;
use objc2::{MainThreadMarker, msg_send};
use objc2_app_kit::{NSApplication, NSApplicationActivationPolicy, NSWindow};
use objc2_foundation::{NSPoint, NSRect, NSSize};
use reims_vgpu_vulkan::os::msg;

use super::shell::{self, WindowDelegate};
use super::view::DisplayView;
use crate::config::WindowConfig;
use crate::geometry::Shape;
use crate::handle::{PixelRect, Window};

/// The shapes the checks drive: the step table's, 21:9's (7:3) and a tall one.
const SHAPES: [(u32, u32); 6] = [(16, 9), (16, 10), (4, 3), (64, 27), (7, 3), (9, 16)];

/// The main thread's marker, with the application's activation policy prohibited (the module
/// doc).
fn main_thread() -> Result<MainThreadMarker, String> {
    let mtm = MainThreadMarker::new().ok_or("not on the main thread")?;
    let app = NSApplication::sharedApplication(mtm);
    msg::get("setActivationPolicy:", || {
        app.setActivationPolicy(NSApplicationActivationPolicy::Prohibited)
    });
    Ok(mtm)
}

/// The shape of `ratio`.
fn shape_of(ratio: (u32, u32)) -> Result<Shape, String> {
    Shape::new(ratio.0, ratio.1).map_err(|refused| refused.to_string())
}

/// A display's window that keeps `shape`, windowed, never ordered on screen, with its view and
/// delegate (`shell::hidden_windowed`).
fn hidden(
    shape: Shape,
    mtm: MainThreadMarker,
) -> (
    Arc<Window>,
    Retained<shell::DisplayWindow>,
    Retained<DisplayView>,
    Retained<WindowDelegate>,
) {
    let config = WindowConfig {
        shape: Some(shape),
        ..WindowConfig::default()
    };
    let (a, b) = shape.ratio();
    let window = Window::new(config, 0, format!("shape check {a}:{b}"));
    let (ns_window, view, delegate) = shell::hidden_windowed(&window, mtm);
    (window, ns_window, view, delegate)
}

/// `size` points at `scale` in whole pixels, past a float's error.
fn pixels(size: NSSize, scale: f64) -> (u64, u64) {
    let side = |points: f64| (points * scale + 1e-6).floor().max(0.0) as u64;
    (side(size.width), side(size.height))
}

/// `ns_window`'s content size in points.
fn content(ns_window: &NSWindow) -> NSSize {
    let frame = msg::get("frame", || ns_window.frame());
    msg::get("contentRectForFrameRect:", || {
        ns_window.contentRectForFrameRect(frame)
    })
    .size
}

/// Gives `ns_window` the frame size `size`, its top left corner kept, as AppKit lays a window out
/// at the size its delegate answers.
fn set_frame_size(ns_window: &NSWindow, size: NSSize) {
    let frame = msg::get("frame", || ns_window.frame());
    let top = frame.origin.y + frame.size.height;
    let to = NSRect::new(NSPoint::new(frame.origin.x, top - size.height), size);
    msg::get("setFrame:display:", || {
        ns_window.setFrame_display(to, false)
    });
}

/// A small generator of the drag's moves, the same each run.
struct Moves(u64);

impl Moves {
    /// The next number below `bound`.
    fn below(&mut self, bound: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % bound
    }

    /// The next move, in points, of `-reach` to `reach`.
    fn by(&mut self, reach: u64) -> f64 {
        self.below(2 * reach + 1) as f64 - reach as f64
    }
}

/// The person drags a windowed window that keeps a shape, through its delegate
/// (`windowWillResize:toSize:`), by the side edges, the top or bottom edge and the corners, the
/// way AppKit's live resize asks: one side moved, both moved freely, or both at the shape's ratio
/// as the window's content aspect ratio has AppKit ask. At each step the delegate's answer is
/// laid out as AppKit lays it out. The window is never ordered on screen. Each answer is whole
/// steps: the most the moved side holds (both sides for a corner), never fewer than the fewest;
/// and each layout's drawable is the answer's pixels, which the image fills.
pub fn appkit_drag_takes_whole_steps() -> Result<String, String> {
    let mtm = main_thread()?;
    let mut moves = Moves(0x9e37_79b9_7f4a_7c15);
    let mut answers = 0;
    let mut scales = Vec::new();
    for ratio in SHAPES {
        let shape = shape_of(ratio)?;
        let (_window, ns_window, view, delegate) = hidden(shape, mtm);
        let scale = msg::get("backingScaleFactor", || ns_window.backingScaleFactor());
        if !scales.contains(&scale) {
            scales.push(scale);
        }
        let fewest = shape.min_steps(pixels(shell::MIN_CONTENT, scale));
        let opened = pixels(content(&ns_window), scale);
        if !shape.holds(opened) {
            return Err(format!(
                "{ratio:?} opens at {opened:?} pixels, not whole steps"
            ));
        }
        for at in 0..400 {
            let frame = msg::get("frame", || ns_window.frame()).size;
            let now = content(&ns_window);
            let chrome = (frame.width - now.width, frame.height - now.height);
            let asked = match moves.below(4) {
                0 => NSSize::new(now.width + moves.by(90), now.height),
                1 => NSSize::new(now.width, now.height + moves.by(90)),
                2 => NSSize::new(now.width + moves.by(90), now.height + moves.by(90)),
                _ => {
                    let width = (now.width + moves.by(90)).max(1.0);
                    NSSize::new(width, width * f64::from(ratio.1) / f64::from(ratio.0))
                }
            };
            let asked = NSSize::new(asked.width.max(1.0), asked.height.max(1.0));
            let proposed = NSSize::new(asked.width + chrome.0, asked.height + chrome.1);
            // SAFETY: the delegate's `windowWillResize:toSize:`, which takes the window and an
            // NSSize and answers an NSSize, as AppKit sends it.
            let answered: NSSize = msg::get("windowWillResize:toSize:", || unsafe {
                msg_send![&*delegate, windowWillResize: &**ns_window, toSize: proposed]
            });
            set_frame_size(&ns_window, answered);
            let laid = content(&ns_window);
            let laid_pixels = pixels(laid, scale);
            let lead = Shape::lead_of(pixels(now, scale), pixels(asked, scale));
            let steps = shape.steps_led(pixels(asked, scale), lead, fewest);
            let step = format!("{ratio:?} move {at} at {scale}x: {now:?} to {asked:?} ({lead:?})");
            if msg::get("frame", || ns_window.frame()).size != answered {
                return Err(format!(
                    "{step}: the window is not the delegate's {answered:?}"
                ));
            }
            if laid_pixels != shape.of(steps) {
                return Err(format!(
                    "{step}: {laid_pixels:?} pixels, not {steps} steps, {:?}",
                    shape.of(steps)
                ));
            }
            let layout = view.layout();
            let whole = PixelRect {
                x: 0,
                y: 0,
                width: laid_pixels.0,
                height: laid_pixels.1,
            };
            if layout.drawable != laid_pixels || layout.pixels != whole {
                return Err(format!(
                    "{step}: laid out {:?} with the image at {:?}, not {laid_pixels:?} whole",
                    layout.drawable, layout.pixels
                ));
            }
            answers += 1;
        }
    }
    Ok(format!(
        "{answers} moves over {} shapes at {scales:?}x: each whole steps, laid out as answered",
        SHAPES.len()
    ))
}

/// A size the system gives a windowed window that keeps a shape, without its delegate (a zoom,
/// a tiling), off its steps: the window keeps it, and the image is the largest size of whole
/// steps inside it, centred on whole pixels.
pub fn appkit_system_size_shows_the_largest_steps_centred() -> Result<String, String> {
    let mtm = main_thread()?;
    let mut sizes = 0;
    for ratio in SHAPES {
        let shape = shape_of(ratio)?;
        let (_window, ns_window, view, _delegate) = hidden(shape, mtm);
        let scale = msg::get("backingScaleFactor", || ns_window.backingScaleFactor());
        for size in [
            (1001.0, 777.0),
            (1440.0, 900.0),
            (900.0, 1400.0),
            (1512.0, 945.0),
        ] {
            let frame = msg::get("frame", || ns_window.frame()).size;
            let now = content(&ns_window);
            let chrome = (frame.width - now.width, frame.height - now.height);
            set_frame_size(
                &ns_window,
                NSSize::new(size.0 + chrome.0, size.1 + chrome.1),
            );
            let drawable = pixels(content(&ns_window), scale);
            let area = PixelRect {
                x: 0,
                y: 0,
                width: drawable.0,
                height: drawable.1,
            };
            let layout = view.layout();
            if layout.drawable != drawable || Some(layout.pixels) != shape.place_in(area) {
                return Err(format!(
                    "{ratio:?} at {size:?} points, {scale}x: laid out {:?} with the image at {:?}, \
                     not {drawable:?} with {:?}",
                    layout.drawable,
                    layout.pixels,
                    shape.place_in(area)
                ));
            }
            sizes += 1;
        }
    }
    Ok(format!(
        "{sizes} sizes off the steps: the image the largest steps, centred"
    ))
}

/// A live resize of SDL's window that keeps a shape ends (`NSWindowDidEndLiveResizeNotification`,
/// posted on its `NSWindow`, which is never ordered on screen) at a size off its steps: the
/// window then has the largest whole steps inside that size, the next smaller. Once the window's
/// observer is removed (`super::sdl::forget_shape`, as the window closes), the notification
/// changes nothing.
#[cfg(feature = "macos-sdl")]
pub fn sdl_live_resize_end_takes_the_next_smaller_steps() -> Result<String, String> {
    use objc2_app_kit::NSWindowDidEndLiveResizeNotification;
    use objc2_foundation::NSNotificationCenter;
    use sdl3_sys::everything::*;

    let _mtm = main_thread()?;
    // SAFETY: NUL-terminated strings SDL copies; on the main thread, inside the application,
    // which SDL's Cocoa video takes and, as a background application, leaves as it is.
    let started = unsafe {
        SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, c"1".as_ptr());
        SDL_Init(SDL_INIT_VIDEO)
    };
    if !started {
        return Err(format!(
            "SDL's video does not start: {}",
            crate::sdl::sdl_error()
        ));
    }
    let post = |ns_window: &NSWindow| {
        let center = msg::get("defaultCenter", NSNotificationCenter::defaultCenter);
        // SAFETY: a constant AppKit defines.
        let name = unsafe { NSWindowDidEndLiveResizeNotification };
        // SAFETY: AppKit's notification, about the window it names, on the main thread, as
        // AppKit posts it.
        msg::get("postNotificationName:object:", || unsafe {
            center.postNotificationName_object(name, Some(ns_window.as_ref()));
        });
    };
    let size_of = |sdl: *mut SDL_Window| {
        let (mut w, mut h, mut pw, mut ph) = (0, 0, 0, 0);
        // SAFETY: SDL's window, on the main thread.
        unsafe {
            SDL_SyncWindow(sdl);
            SDL_GetWindowSize(sdl, &mut w, &mut h);
            SDL_GetWindowSizeInPixels(sdl, &mut pw, &mut ph);
        }
        ((w, h), (pw.max(0) as u64, ph.max(0) as u64))
    };
    let mut ends = 0;
    for ratio in SHAPES {
        let shape = shape_of(ratio)?;
        let flags = SDL_WINDOW_HIDDEN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
        // SAFETY: a NUL-terminated title SDL copies; SDL's video runs on this thread.
        let sdl = unsafe { SDL_CreateWindow(c"shape check".as_ptr(), 1280, 720, flags) };
        if sdl.is_null() {
            return Err(format!("no SDL window: {}", crate::sdl::sdl_error()));
        }
        let ns_window = super::sdl::cocoa_window(sdl).ok_or("SDL names no NSWindow")?;
        let scale = msg::get("backingScaleFactor", || ns_window.backingScaleFactor());
        let fewest = shape.min_steps(pixels(shell::MIN_CONTENT, scale));
        let observer = super::sdl::keep_shape(sdl, &ns_window, shape);
        let mut failed = None;
        for size in [
            (1001, 777),
            (1279, 719),
            (640, 361),
            (1513, 946),
            (700, 1100),
        ] {
            // SAFETY: SDL's window, on the main thread.
            unsafe { SDL_SetWindowSize(sdl, size.0, size.1) };
            let (_, before) = size_of(sdl);
            post(&ns_window);
            let (points, after) = size_of(sdl);
            let expected = shape.of(shape.steps_in(before).max(fewest));
            if after != expected {
                failed = Some(format!(
                    "{ratio:?}: {size:?} points, {before:?} pixels, ended at {points:?} points, \
                     {after:?} pixels, not {expected:?}"
                ));
                break;
            }
            ends += 1;
        }
        super::sdl::forget_shape(Some(observer));
        if failed.is_none() {
            // SAFETY: SDL's window, on the main thread.
            unsafe { SDL_SetWindowSize(sdl, 1001, 777) };
            let (_, before) = size_of(sdl);
            post(&ns_window);
            let (_, after) = size_of(sdl);
            if after != before {
                failed = Some(format!(
                    "{ratio:?}: the observer removed, the end still made {before:?} {after:?}"
                ));
            }
        }
        drop(ns_window);
        // SAFETY: the window made above, on the main thread.
        unsafe { SDL_DestroyWindow(sdl) };
        if let Some(failed) = failed {
            return Err(failed);
        }
    }
    // SAFETY: on the main thread; nothing of SDL's is left.
    unsafe { SDL_Quit() };
    Ok(format!(
        "{ends} live resize ends: each the next smaller whole steps"
    ))
}
