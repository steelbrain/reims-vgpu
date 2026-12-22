//! SDL3's window on macOS (`REIMS_VGPU_WINDOW_IMPL=sdl`): the shared SDL window's macOS side
//! (`crate::sdl::os`), and the extensions over SDL's `NSWindow` that make it AppKit's window's
//! equal.
//!
//! SDL makes the window, its delegate and its content view, and reports the window's changes
//! (its size, scale, screen, key status, occlusion, a close by the person), on the main thread
//! inside the application (`ui`). The rest is AppKit's window's, over SDL's `NSWindow`:
//! - **Where it opens**, and how it follows the guest's mode: the frames AppKit's window takes
//!   (`super::shell`'s), on the `NSScreen` that is the CoreGraphics screen picked for the
//!   display's port: centred in the screen's visible frame, clear of the other windowed windows'
//!   top left corners, and, following the guest's mode, its top left corner kept inside the
//!   visible frame. The host's screens stay CoreGraphics', as AppKit's window lists them.
//! - **Borderless**: a titled window made to look borderless, filling its screen's whole frame,
//!   the Dock and the menu bar hidden while the application is active, its image inside the
//!   screen's safe area (below a camera housing); when the screens change, it fills its screen
//!   again, or the main screen while its own is gone.
//! - **The surface**: SDL's Metal view, whose `CAMetalLayer` is set up as AppKit's view's
//!   (`super::render::configure_layer`) and drawn into by the same render thread
//!   (`super::render`). The layout is the content view's points at the window's backing scale.
//! - **Input**: AppKit's events, given to AppKit's window's input (`super::input`) by the
//!   application before it dispatches them (`input`); SDL's own input events are not taken.
//!   Nothing holds the pointer but a game's lock and a drag gone on onto another display, and the
//!   window stays resizable.
//! - **The end**: at the display's end the window lets its input go and hides, and SDL's window
//!   and Metal view go at once: the render thread holds the layer itself, and lets go of it on
//!   the main thread.

mod input;
mod ui;

use std::ptr::NonNull;
use std::sync::Arc;

use block2::RcBlock;
use objc2::MainThreadMarker;
use objc2::rc::Retained;
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2_app_kit::{
    NSWindow, NSWindowDidEndLiveResizeNotification, NSWindowOcclusionState, NSWindowStyleMask,
};
use objc2_foundation::{NSNotification, NSNotificationCenter, NSRect, NSSize};
use objc2_quartz_core::CAMetalLayer;
use reims_vgpu_vulkan::core::rt::BlockEnv;
use reims_vgpu_vulkan::os::msg;
use sdl3_sys::everything::*;

pub(crate) use self::input::{Input, quit_requested, takes};
pub(crate) use self::ui::start;
use super::alert;
use super::main_thread::post_main;
use super::render::{LayerRef, configure_layer};
use super::shell as appkit;
use crate::close::Answer;
use crate::geometry::{Insets, Shape};
use crate::handle::Window;
use crate::screens;
/// The SDL windows' shell, which the application's requests go to (`super`).
pub(crate) use crate::sdl::shell as windows;
use crate::sdl::shell::{self, DEFAULT_MODE, MIN_CONTENT, Opened, Shell};
use crate::sdl::{c_string, sdl_error};

/// SDL3's window is built in (`super::sdl_windows`).
pub(crate) const BUILT_IN: bool = true;

/// Where an open windowed window is, for placing others: its frame, in screen coordinates.
pub(crate) type Frame = NSRect;

/// What macOS keeps of a window.
pub(crate) struct State {
    /// SDL's `NSWindow`.
    ns_window: Retained<NSWindow>,
    /// Where it keeps a shape, the observer of the end of its live resizes ([`keep_shape`]),
    /// removed as the window closes.
    resize_ended: Option<Retained<ProtocolObject<dyn NSObjectProtocol>>>,
    /// SDL's Metal view, whose layer the render thread draws into.
    metal_view: SDL_MetalView,
    /// Whether it is borderless: it fills its screen.
    borderless: bool,
    /// The CoreGraphics display of the screen it opened on, which a borderless window fills
    /// again when the screens change.
    screen: Option<u32>,
}

impl State {
    /// SDL's `NSWindow`.
    pub(crate) fn ns_window(&self) -> &NSWindow {
        &self.ns_window
    }
}

/// Where `shell`'s window is, for placing others: its frame, where it is an open windowed one.
pub(crate) fn frame_of(shell: &Shell) -> Option<Frame> {
    (!shell.os.borderless && !shell.closed)
        .then(|| msg::get("frame", || shell.os.ns_window.frame()))
}

/// SDL's `NSWindow` of `sdl`.
pub(crate) fn cocoa_window(sdl: *mut SDL_Window) -> Option<Retained<NSWindow>> {
    // SAFETY: `sdl` is a live window of SDL's, on the main thread; the property is SDL's pointer
    // to its NSWindow, which lives while SDL's window does, and is retained here.
    unsafe {
        let properties = SDL_GetWindowProperties(sdl);
        let window = SDL_GetPointerProperty(
            properties,
            SDL_PROP_WINDOW_COCOA_WINDOW_POINTER,
            std::ptr::null_mut(),
        );
        Retained::retain(window.cast::<NSWindow>())
    }
}

/// Sets `window`'s style mask to `style`, keeping its content view's next responder, which SDL
/// set (its window's listener) and AppKit may reset with the style.
fn restyle(window: &NSWindow, style: NSWindowStyleMask) {
    let content = msg::get("contentView", || window.contentView());
    // SAFETY: a getter.
    let next = content
        .as_deref()
        .and_then(|c| msg::get("nextResponder", || unsafe { c.nextResponder() }));
    msg::get("setStyleMask:", || window.setStyleMask(style));
    if let (Some(content), Some(next)) = (content, next) {
        // SAFETY: the next responder is SDL's listener of the window, which SDL keeps while the
        // window lives.
        msg::get("setNextResponder:", || unsafe {
            content.setNextResponder(Some(&next));
        });
    }
}

/// Makes SDL's Metal view in `sdl`, sets its layer up, and hands `window`'s render thread the
/// layer. `None` where SDL makes no view.
fn attach_layer(window: &Window, sdl: *mut SDL_Window) -> Option<SDL_MetalView> {
    // SAFETY: SDL's window, made with `SDL_WINDOW_METAL`, on the main thread.
    let view = unsafe { SDL_Metal_CreateView(sdl) };
    if view.is_null() {
        shell::refused("no Metal view", window.title());
        return None;
    }
    // SAFETY: the view's layer is a CAMetalLayer, which the view keeps while it lives; it is
    // retained here for the render thread.
    let layer = unsafe { SDL_Metal_GetLayer(view).cast::<CAMetalLayer>().as_ref() };
    let Some(layer) = layer else {
        shell::refused("no Metal layer", window.title());
        // SAFETY: the view just made.
        unsafe { SDL_Metal_DestroyView(view) };
        return None;
    };
    configure_layer(layer);
    window.surface().set_layer(LayerRef::new(layer));
    Some(view)
}

/// Has SDL's window `sdl`, whose `NSWindow` is `ns_window`, keep `shape`, through SDL's and
/// AppKit's documented calls alone: SDL's aspect ratio (`SDL_SetWindowAspectRatio`, the shape's
/// ratio as both bounds, which SDL 3.4.22 gives the `NSWindow` as its content aspect ratio,
/// `Cocoa_SetWindowAspectRatio`), the fewest steps as its minimum size, and at the end of each
/// live resize (`NSWindowDidEndLiveResizeNotification`, observed on `ns_window`) the largest whole
/// steps inside the size the drag left ([`snap_to_shape`]). So the drag itself keeps the ratio to
/// AppKit's rounding but not the steps: while it lasts the image is the largest whole steps of
/// the shape inside the window, centred between bars of less than a step
/// (`geometry::layout_shaped`), and once it ends the window is whole steps and the image fills it.
/// AppKit's window, which a user's build opens, takes whole steps throughout the drag
/// (`super::shell::shaped_content`); this one opens only where `REIMS_VGPU_WINDOW_IMPL=sdl` is
/// set. The observer is the caller's to remove ([`forget_shape`]) before SDL's window goes.
pub(crate) fn keep_shape(
    sdl: *mut SDL_Window,
    ns_window: &NSWindow,
    shape: Shape,
) -> Retained<ProtocolObject<dyn NSObjectProtocol>> {
    let (a, b) = shape.ratio();
    let ratio = a as f32 / b as f32;
    let scale = msg::get("backingScaleFactor", || ns_window.backingScaleFactor());
    let fewest = appkit::fewest_content(shape, scale);
    // SAFETY: SDL's window, on the main thread.
    unsafe {
        SDL_SetWindowMinimumSize(sdl, fewest.width as i32, fewest.height as i32);
        if !SDL_SetWindowAspectRatio(sdl, ratio, ratio) {
            log::debug!(target: "reims_vgpu_window", "SDL keeps no aspect ratio: {}", sdl_error());
        }
    }
    let block = RcBlock::new(move |_: NonNull<NSNotification>| {
        let _env = BlockEnv::foreign();
        snap_to_shape(sdl, shape);
    });
    let center = msg::get("defaultCenter", NSNotificationCenter::defaultCenter);
    // SAFETY: a constant AppKit defines.
    let name = unsafe { NSWindowDidEndLiveResizeNotification };
    // SAFETY: the block runs on the posting thread, AppKit's main thread, as the window's live
    // resize ends; the caller removes the observer before SDL's window goes, so the window the
    // block names is live whenever it runs.
    msg::get("addObserverForName:object:queue:usingBlock:", || unsafe {
        center.addObserverForName_object_queue_usingBlock(
            Some(name),
            Some(ns_window.as_ref()),
            None,
            &block,
        )
    })
}

/// Removes the observer [`keep_shape`] added, where there is one.
pub(crate) fn forget_shape(observer: Option<Retained<ProtocolObject<dyn NSObjectProtocol>>>) {
    let Some(observer) = observer else {
        return;
    };
    let center = msg::get("defaultCenter", NSNotificationCenter::defaultCenter);
    // SAFETY: an observer the center returned.
    msg::get("removeObserver:", || unsafe {
        center.removeObserver(observer.as_ref());
    });
}

/// Gives SDL's window `sdl`, which keeps `shape`, the largest whole steps of it inside its
/// content, where its content is not whole steps now and it is not in full screen: SDL's size,
/// in points (`SDL_SetWindowSize`), which keeps its top left corner.
pub(crate) fn snap_to_shape(sdl: *mut SDL_Window, shape: Shape) {
    let Some(ns_window) = cocoa_window(sdl) else {
        return;
    };
    if msg::get("styleMask", || ns_window.styleMask()).contains(NSWindowStyleMask::FullScreen) {
        return;
    }
    let scale = msg::get("backingScaleFactor", || ns_window.backingScaleFactor());
    let (w, h) = sdl_size(sdl);
    let now = NSSize::new(f64::from(w), f64::from(h));
    let fitted = appkit::shaped_content(now, now, scale, shape);
    if fitted != now {
        // SAFETY: SDL's window, on the main thread.
        unsafe { SDL_SetWindowSize(sdl, fitted.width as i32, fitted.height as i32) };
    }
}

/// Tells the render thread whether any of `window` is on screen.
fn occlusion_changed(window: &Window, ns_window: &NSWindow) {
    let visible = msg::get("occlusionState", || ns_window.occlusionState())
        .contains(NSWindowOcclusionState::Visible);
    window.surface().set_visible(visible);
}

/// SDL's size of `sdl` in points.
fn sdl_size(sdl: *mut SDL_Window) -> (i32, i32) {
    let (mut w, mut h) = (0, 0);
    // SAFETY: SDL's window, on the main thread.
    unsafe { SDL_GetWindowSize(sdl, &mut w, &mut h) };
    (w, h)
}

/// Makes and shows `window`'s SDL window where AppKit's would open, clear of the windowed frames
/// `taken` (the module doc), and hands the render thread its layer.
pub(crate) fn open(window: &Arc<Window>, borderless: bool, taken: &[Frame]) -> Option<Opened> {
    let mtm = MainThreadMarker::new()?;
    let target = screens::screen_for_port(window.port()).map(|s| s.id);
    let screen = target
        .and_then(|id| appkit::screen_with_id(id, mtm))
        .or_else(|| appkit::main_screen(mtm));
    let frame = if borderless {
        appkit::screen_frame(screen.as_deref())
    } else {
        let mode = window.mode().or(window.offered()).unwrap_or(DEFAULT_MODE);
        appkit::windowed_frame(screen.as_deref(), mode, window.shape(), taken, mtm)
    };
    let title = c_string(window.title());
    let flags =
        SDL_WINDOW_METAL | SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIDDEN;
    // SAFETY: SDL's video runs on the main thread; the title is copied.
    let sdl = unsafe { SDL_CreateWindow(title.as_ptr(), MIN_CONTENT.0, MIN_CONTENT.1, flags) };
    if sdl.is_null() {
        shell::refused("no window", window.title());
        return None;
    }
    let destroy = || {
        // SAFETY: the window just made, which nothing else holds.
        unsafe { SDL_DestroyWindow(sdl) };
    };
    let Some(ns_window) = cocoa_window(sdl) else {
        shell::refused("no NSWindow", window.title());
        destroy();
        return None;
    };
    // SAFETY: SDL's window, on the main thread.
    unsafe { SDL_SetWindowMinimumSize(sdl, MIN_CONTENT.0, MIN_CONTENT.1) };
    if borderless {
        restyle(&ns_window, appkit::borderless_style());
        appkit::look_borderless(&ns_window);
    }
    msg::get("setFrame:display:", || {
        ns_window.setFrame_display(frame, false);
    });
    let resize_ended = match window.shape() {
        _ if borderless => None,
        Some(shape) => Some(keep_shape(sdl, &ns_window, shape)),
        None => {
            appkit::step_resizes(&ns_window);
            None
        }
    };
    let Some(metal_view) = attach_layer(window, sdl) else {
        forget_shape(resize_ended);
        destroy();
        return None;
    };
    if borderless {
        appkit::hide_dock_and_menu_bar(mtm);
    }
    // SAFETY: SDL's window, on the main thread.
    unsafe { SDL_ShowWindow(sdl) };
    if borderless {
        // Ordering it front may have moved it below the menu bar.
        msg::get("setFrame:display:", || {
            ns_window.setFrame_display(frame, true);
        });
    }
    occlusion_changed(window, &ns_window);
    Some(Opened {
        sdl,
        asked: sdl_size(sdl),
        input: Input::new(window),
        state: State {
            screen: screen.as_deref().and_then(appkit::display_id),
            ns_window,
            resize_ended,
            metal_view,
            borderless,
        },
    })
}

/// Resizes a window following the guest's mode for `mode` as AppKit's would
/// (`super::shell::followed_frame`), clear of the windowed frames `taken`.
pub(crate) fn follow(shell: &mut Shell, mode: (u16, u16), taken: &[Frame]) {
    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let ns_window = &shell.os.ns_window;
    let frame = msg::get("frame", || ns_window.frame());
    let resized = appkit::followed_frame(ns_window, mode, shell.window.shape(), taken, mtm);
    if resized != frame {
        msg::get("setFrame:display:", || {
            ns_window.setFrame_display(resized, true);
        });
    }
    shell.asked = sdl_size(shell.sdl);
}

/// The window's size in points and its pixels per point: its content view's bounds, at its
/// backing scale, as AppKit's view lays out. `None` before it has a size.
pub(crate) fn metrics(shell: &Shell) -> Option<((f64, f64), f64)> {
    let ns_window = &shell.os.ns_window;
    let content = msg::get("contentView", || ns_window.contentView())?;
    let size = msg::get("bounds", || content.bounds()).size;
    let scale = msg::get("backingScaleFactor", || ns_window.backingScaleFactor());
    (size.width > 0.0 && size.height > 0.0 && scale > 0.0)
        .then_some(((size.width, size.height), scale))
}

/// The pixels a host point of the screen the window is on, which its guest is told: its backing
/// scale, `density` ([`metrics`]), as AppKit's sizes are points.
pub(crate) fn screen_scale(_shell: &Shell, density: f64) -> f64 {
    density
}

/// The room the window keeps clear around the image: a borderless window's screen's safe area.
pub(crate) fn insets(shell: &Shell) -> Insets {
    if !shell.os.borderless {
        return Insets::default();
    }
    msg::get("screen", || shell.os.ns_window.screen())
        .map(|screen| appkit::safe_area(&screen))
        .unwrap_or_default()
}

/// The host screen `shell`'s window is on: its `NSWindow`'s screen, as CoreGraphics lists it.
pub(crate) fn screen_of(shell: &Shell) -> Option<crate::screens::HostScreen> {
    let screen = msg::get("screen", || shell.os.ns_window.screen())?;
    appkit::display_id(&screen).and_then(super::screens::screen)
}

/// The host screen a borderless `shell`'s window fills: the one it is on ([`screen_of`]).
pub(crate) fn filled_screen(shell: &Shell) -> Option<crate::screens::HostScreen> {
    screen_of(shell)
}

/// The window went into macOS's full screen or left it: answers that its display goes on offering
/// what it offered, as AppKit's window's does.
pub(crate) fn full_screen_changed(_shell: &mut Shell, _entered: bool) -> bool {
    false
}

/// The screens changed: a borderless window fills its screen again, or the main screen while its
/// own is gone.
pub(crate) fn screens_changed(shell: &mut Shell) {
    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    if !shell.os.borderless {
        return;
    }
    let screen = shell
        .os
        .screen
        .and_then(|id| appkit::screen_with_id(id, mtm))
        .or_else(|| appkit::main_screen(mtm));
    if let Some(screen) = screen {
        appkit::fill(&shell.os.ns_window, &screen);
    }
}

/// The window was laid out again: nothing more, as its question is a sheet ([`ask`]).
pub(crate) fn laid_out(_shell: &mut Shell) {}

/// Whether a question is open in the window, over which the host's arrow shows: none, as its
/// question is a sheet ([`ask`]).
pub(crate) fn asks(_shell: &Shell) -> bool {
    false
}

/// SDL's input events are not taken: AppKit's events are, before the application dispatches
/// them (`input`).
pub(crate) fn input_event(_shell: &mut Shell, _kind: u32, _event: &SDL_Event) -> bool {
    false
}

/// Nothing: macOS's window holds no keyboard grab (`crate::grab`).
pub(crate) fn grab_keyboard(_shell: &Shell, _wanted: bool) {}

/// Nothing: SDL acts on no key of its own here.
pub(crate) fn keys_follow(_shell: &Shell) {}

/// Holds the host's pointer for a game or a drag gone past the image's edge, or lets it go, as
/// AppKit's window's input asks ([`input::apply_hold`]).
pub(crate) fn apply_hold(shell: &mut Shell) {
    input::apply_hold(shell);
}

/// Puts the host's pointer at `point`, in the content's points, where a drag gone past another
/// window's image's edge ended over this window's display ([`input::put_pointer`]).
pub(crate) fn put_pointer(shell: &mut Shell, point: (f64, f64)) {
    input::put_pointer(shell, point);
}

/// The guest showed or hid its cursor: AppKit's window's input follows it
/// ([`input::cursor_changed`]).
pub(crate) fn cursor_changed(shell: &mut Shell) {
    input::cursor_changed(shell);
}

/// Asks the person whether to turn the VM off, for windows `ids` (`crate::close`), in a sheet on
/// SDL's `NSWindow`, as AppKit's window asks (`super::alert`), rather than in SDL's message box,
/// which on macOS runs a modal loop of its own on the main thread. It begins from posted work,
/// outside the event at hand, with no window borrowed; the answer goes to [`shell::answered`]. A
/// window whose display ended before then asks nothing.
pub(crate) fn ask(shell: &Shell, ids: Vec<u64>) {
    let id = shell.window.id();
    post_main(move |mtm| {
        let window = shell::with_shell(id, |s| (!s.closed).then(|| s.os.ns_window.clone()));
        match window.flatten() {
            Some(window) => alert::ask(
                &window,
                ids,
                |ids, answer, _| shell::answered(ids, answer),
                mtm,
            ),
            None => shell::answered(&ids, Answer::Cancel),
        }
    });
}

/// The display ended: an open question's sheet comes off (`super::alert::end`), the window
/// hides, and the surface's reference to the layer goes, on the main thread. SDL's window may go
/// at once.
pub(crate) fn close(shell: &mut Shell) -> bool {
    alert::end(&shell.os.ns_window);
    // SAFETY: SDL's window, on the main thread.
    unsafe { SDL_HideWindow(shell.sdl) };
    drop(shell.window.surface().take_layer());
    true
}

/// The window goes: its Metal view goes, and the Dock and the menu bar come back once no
/// borderless window is open.
pub(crate) fn destroy(mut shell: Shell) {
    forget_shape(shell.os.resize_ended.take());
    // SAFETY: SDL's view, made with the window, which nothing else destroys.
    unsafe { SDL_Metal_DestroyView(shell.os.metal_view) };
    if shell.os.borderless
        && shell::each_open(|s| s.os.borderless.then_some(())).is_empty()
        && let Some(mtm) = MainThreadMarker::new()
    {
        appkit::show_dock_and_menu_bar(mtm);
    }
}
