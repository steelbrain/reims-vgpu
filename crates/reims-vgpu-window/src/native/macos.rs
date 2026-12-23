//! The window on macOS: AppKit and Core Animation. The window's AppKit side (the application,
//! its `NSWindow`, view and cursor) lives on the main thread, reached through work posted there
//! (`main_thread`); its render thread draws into the view's `CAMetalLayer` (`render`), through
//! the sink's presenter over a Vulkan surface of the layer (`metal_surface`, `crate::present`).
//! This file is what the shared window code asks of it: what draws into the layer
//! ([`FrameSink`](crate::FrameSink)), the window's opening, changes and end, the host's screens
//! (`screens`, from CoreGraphics) and the keyboard's kind (`iso`, from Carbon).

// AppKit's side: the application, its windows, their views, render threads, input and cursor,
// and the question a close asks.
mod alert;
mod app;
mod cursor;
mod input;
mod iso;
mod main_thread;
mod metal_surface;
mod render;
mod screens;
pub(crate) mod shape_checks;
mod shell;
mod view;

use std::sync::Arc;

use objc2::MainThreadMarker;
use objc2_app_kit::{NSEvent, NSEventMask};
use reims_vgpu_vulkan::core::platform::os::{Clock as _, MonoTime};
use reims_vgpu_vulkan::os::OsClock;

pub(crate) use self::iso::is_iso_keyboard;
pub(crate) use self::screens::host_screens;
pub(crate) use render::Surface;
#[cfg(test)]
pub(crate) use render::a_target;

use crate::handle::Window;
use main_thread::post_main;

/// Starts `window`'s render thread and, once per process, the application, and posts the
/// window's opening to the main thread.
pub(crate) fn open(window: &Arc<Window>) {
    render::start(Arc::clone(window));
    app::start();
    let window = Arc::downgrade(window);
    post_main(move |mtm| {
        if let Some(window) = window.upgrade() {
            window.opening();
            shell::open(&window, mtm);
        }
    });
}

/// Posts to the main thread that the guest of window `id` set a mode.
pub(crate) fn guest_mode_changed(id: u64) {
    post_main(move |mtm| {
        shell::guest_mode_changed(id, mtm);
    });
}

/// Posts a cursor refresh of window `id` to the main thread.
pub(crate) fn cursor_changed(id: u64) {
    post_main(move |mtm| {
        shell::cursor_changed(id, mtm);
    });
}

/// Posts to the main thread a look at whether the host's screen is kept on for a video the guest
/// plays (`crate::awake`).
pub(crate) fn follow_video() {
    post_main(shell::follow_video);
}

/// Posts to the main thread that window `id` puts the host's pointer over the guest's pixel `at`
/// of `mode`, where a drag gone past another window's image's edge ended
/// ([`crate::Window::pointer_dropped_from_beyond`]).
pub(crate) fn pointer_dropped(id: u64, at: (u16, u16), mode: (u16, u16)) {
    post_main(move |mtm| {
        shell::pointer_dropped(id, at, mode, mtm);
    });
}

/// Posts to the main thread that the GPU's device of window `id`, which showed frames, is lost, from
/// its render thread.
fn gpu_lost(id: u64) {
    post_main(move |mtm| {
        shell::gpu_lost(id, mtm);
    });
}

/// Posts to the main thread that the VM waits for room on the host's disk, or runs again, for window
/// `id`.
pub(crate) fn disk_full_changed(id: u64) {
    post_main(move |mtm| {
        shell::disk_full_changed(id, mtm);
    });
}

/// Posts the close of window `id` to the main thread.
pub(crate) fn close(id: u64) {
    post_main(move |mtm| {
        shell::close(id, mtm);
    });
}

/// Now, on the monotonic clock the library's platform reads (`OsClock`).
pub(crate) fn now() -> MonoTime {
    OsClock::new().now_mono()
}

/// Whether the key window's input takes `event` before AppKit dispatches it.
pub(crate) fn input_takes(event: &NSEvent, mtm: MainThreadMarker) -> bool {
    view::key_view_takes(event, mtm)
}

/// The events a host's application gives the windows' input first (`app`'s monitor): the keys.
pub(crate) fn monitored_events() -> NSEventMask {
    NSEventMask::KeyDown
        | NSEventMask::KeyUp
        | NSEventMask::FlagsChanged
        | NSEventMask::SystemDefined
}

/// Quit: every window lets its input go, and the person is asked once whether to turn the VM
/// off (`crate::close`); Turn Off tells the host through every window, which ends the VM.
pub(crate) fn quit_requested(mtm: MainThreadMarker) {
    shell::quit_requested(mtm);
}

/// The screens were added, removed, moved or resized.
pub(crate) fn screens_changed(mtm: MainThreadMarker) {
    shell::screens_changed(mtm);
}
