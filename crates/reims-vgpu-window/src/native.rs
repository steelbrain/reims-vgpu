//! The window's OS side, one file per OS: the render thread and what it draws on (`Surface`), the
//! window's opening, changes and end on the OS's UI thread, the
//! host's screens, and the keyboard's kind.
//!
//! - **macOS** (`native/macos.rs`): AppKit, on the main thread but for the render thread.
//! - **Linux and Windows** (`native/sdl_thread.rs`): SDL3, on Wayland or X11, or Win32, on the
//!   library's UI thread (`reims-vgpu.ui`) but for the render thread, which draws into the
//!   window's Vulkan swapchain; the window's shell and cursor are SDL's shared ones (`sdl`), with
//!   the SDL thread's side in `native/sdl_thread/sdl.rs`, and what each OS adds in its own file
//!   (`native/linux.rs`: the window system the windows open through, and the GPU a Wayland
//!   compositor composites on; `native/windows.rs`).

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod sdl_thread;
#[cfg(target_os = "windows")]
mod windows;

// What the OS adds under the SDL thread's windows: the window system they open through, the GPU
// its compositor composites on, its names for the release chord's keys in the title, and on Linux
// the rates a screen's DRM connector lists and an X11 window's resize steps.
#[cfg(target_os = "linux")]
use linux::{
    HOST_OS, ask_x11_steps, compositor_device, connector_rates, direct_plane, fingers_lifted,
    fingers_scrolled, listen_to_fingers, window_system, x11_fingers_event,
};
#[cfg(target_os = "windows")]
pub(crate) use windows::drag_out;
#[cfg(target_os = "windows")]
use windows::{HOST_OS, compositor_device, window_system};

/// The host drag source of a platform that has none yet: the request ends cancelled, so a
/// host cleans its staged files. A Linux backend (Wayland data-source / X11 XDND) exports
/// `drag_out` with the same signature under `native/linux/` and replaces this fallback.
#[cfg(not(target_os = "windows"))]
pub(crate) fn drag_out(
    generation: u64,
    paths: Vec<std::path::PathBuf>,
    active: std::sync::Arc<std::sync::atomic::AtomicBool>,
) {
    log::warn!(
        target: "reims_vgpu_window",
        "no host drag of {} file(s): this platform has no drag source yet",
        paths.len()
    );
    crate::drag_out::trace(&format!(
        "gen={generation} no host drag source on this platform"
    ));
    active.store(false, std::sync::atomic::Ordering::Release);
    crate::drag_out::record_result(generation, false);
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) use macos::a_target;
#[cfg(target_os = "macos")]
pub(crate) use macos::shape_checks;
#[cfg(target_os = "macos")]
pub(crate) use macos::{
    Surface, close, cursor_changed, follow_video, guest_mode_changed, host_screens, input_takes,
    is_iso_keyboard, monitored_events, now, open, pointer_dropped, quit_requested, screens_changed,
    standing_changed,
};
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
pub(crate) use sdl_thread::a_target;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) use sdl_thread::{
    Surface, close, cursor_changed, follow_video, guest_mode_changed, host_screens, now, open,
    pointer_dropped, sdl as sdl_os, standing_changed,
};
