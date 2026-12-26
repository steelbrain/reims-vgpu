//! The window through SDL3 on a thread of the library's own: Linux's, on Wayland or X11, and
//! Windows's, drawn through Vulkan. The window's shell and cursor are SDL's shared ones
//! (`crate::sdl`), and what the SDL thread does its own way is here: SDL runs on the library's UI
//! thread (`ui`), where the window opens, changes and ends, as `sdl` places, sizes and ends it,
//! and its events become the host's input (`input`, `keymap`); each window's render thread draws
//! into its swapchain (`render`), on Linux with the question a close asks over the frame
//! (`question`); the question a close asks in a dialog shows on a thread of its own (`dialog`). What the OS under it adds is its own file (`super::linux`: the
//! GPU a Wayland compositor composites on; `super::windows`). This file is what the shared window
//! code asks of it: the render thread (`render`, through the display's
//! [`FrameSink`](crate::FrameSink)), the window's opening, changes and end, posted to the UI
//! thread, and the host's screens as SDL lists them.

pub(super) mod dialog;
mod input;
mod keymap;
#[cfg(target_os = "linux")]
mod question;
mod render;
pub(crate) mod sdl;
pub(in crate::native) mod ui;

use std::sync::Arc;

use reims_vgpu_vulkan::core::platform::os::{Clock as _, MonoTime};
use reims_vgpu_vulkan::os::OsClock;

pub(crate) use render::Surface;
#[cfg(test)]
pub(crate) use render::a_target;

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

/// Posts to the UI thread a look at whether the host's screen is kept on for a video the guest
/// plays (`crate::awake`).
pub(crate) fn follow_video() {
    ui::post(shell::follow_video);
}

/// Has the UI thread make a pass, in which it looks at what a thread of a drag's has done
/// (`super::windows::drag::pass`, `super::linux::x11_dnd_pass`).
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub(super) fn make_a_pass() {
    ui::post(|| {});
}

/// Posts to the UI thread that window `id` puts the host's pointer over the guest's pixel `at` of
/// `mode`, where a drag gone past another window's image's edge ended
/// ([`crate::Window::pointer_dropped_from_beyond`]).
pub(crate) fn pointer_dropped(id: u64, at: (u16, u16), mode: (u16, u16)) {
    ui::post(move || shell::pointer_dropped(id, at, mode));
}

/// Posts to the UI thread that the GPU's device of window `id`, which showed frames, is lost, from
/// its render thread.
fn gpu_lost(id: u64) {
    ui::post(move || shell::gpu_lost(id));
}

/// Posts to the UI thread that why the VM stands changed, for window `id`.
pub(crate) fn standing_changed(id: u64) {
    ui::post(move || shell::standing_changed(id));
}

/// Posts the close of window `id` to the UI thread, ending first a question of its that a dialog
/// shows on the question thread (`dialog::end_of`).
pub(crate) fn close(id: u64) {
    dialog::end_of(id);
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
