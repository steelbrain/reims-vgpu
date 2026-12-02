//! The window through SDL3 on a thread of the library's own: Linux's, on Wayland or X11, and
//! Windows's, drawn through Vulkan. The window's shell and cursor are SDL's shared ones
//! (`crate::sdl`), and what the SDL thread does its own way is here: SDL runs on the library's UI
//! thread (`ui`), where the window opens, changes and ends, as `sdl` places, sizes and ends it,
//! and its events become the host's input (`input`, `keymap`); each window's render thread draws
//! into its swapchain (`render`), on Linux with the question a close asks over the frame
//! (`question`). What the OS under it adds is its own file (`super::linux`: the
//! GPU a Wayland compositor composites on; `super::windows`). This file is what the shared window
//! code asks of it: the render thread (`render`, through the display's
//! [`FrameSink`](crate::FrameSink)), the window's opening, changes and end, posted to the UI
//! thread, and the host's screens as SDL lists them.

mod input;
mod keymap;
#[cfg(target_os = "linux")]
mod question;
mod render;
pub(crate) mod sdl;
mod ui;

use std::sync::Arc;

use reims_vgpu_vulkan::core::platform::os::{Clock as _, MonoTime};
use reims_vgpu_vulkan::os::OsClock;

pub(crate) use render::Surface;

use crate::handle::Window;
use crate::screens::HostScreen;
use crate::sdl::shell;

/// Starts `window`'s render thread and posts its opening to the UI thread, starting that where it
/// has not started, with the window's sink, whose GPU the window system the windows open through
/// is chosen by (`ui::start_presenting`).
pub(crate) fn open(window: &Arc<Window>) {
    render::start(Arc::clone(window));
    ui::start_presenting(window.sink());
    let window = Arc::downgrade(window);
    ui::post(move || {
        if let Some(window) = window.upgrade() {
            window.opening();
            shell::open(&window);
        }
    });
}

/// Posts to the UI thread that the guest of window `id` set a mode.
pub(crate) fn guest_mode_changed(id: u64) {
    ui::post(move || shell::guest_mode_changed(id));
}

/// Posts a cursor refresh of window `id` to the UI thread.
pub(crate) fn cursor_changed(id: u64) {
    ui::post(move || shell::cursor_changed(id));
}

/// Posts the close of window `id` to the UI thread, ending first a question of its that zenity
/// shows, which the UI thread waits for (`sdl::end_dialog_of`).
pub(crate) fn close(id: u64) {
    #[cfg(target_os = "linux")]
    sdl::end_dialog_of(id);
    ui::post(move || shell::close(id));
}

/// Now, on the monotonic clock the library's platform reads (`OsClock`).
pub(crate) fn now() -> MonoTime {
    OsClock::new().now_mono()
}

/// The host's screens, as SDL lists them (`ui`).
pub(crate) fn host_screens() -> Vec<HostScreen> {
    ui::screens()
}
