//! The window on Linux: SDL3's, on Wayland or X11, on the library's UI thread
//! (`super::sdl_thread`), and what only Linux has: the window system the windows open through,
//! one the GPU presents to (`winsys`), which the UI thread asks for as SDL's video starts
//! (`window_system`), the GPU a Wayland compositor composites on (`feedback`), which a window's
//! render thread asks for (`compositor_device`), the rates a screen's DRM connector lists, which a
//! borderless window's screen takes where SDL lists its own rate alone (`connectors`), a plane
//! over a Wayland window that the compositor shows a presented surface's own buffer on (`plane`,
//! on the timelines of `syncobj`), which a window's render thread asks for (`direct_plane`), when a
//! Wayland compositor showed the window's frames (`presentation`, `present_times`), where a
//! touchpad's scrolling is in its gesture on Wayland (`fingers`) and on an X server
//! (`x11_fingers`), a touchpad's gestures as a Wayland compositor tells of them (`gestures`), files dragged into and out of a window on an X server (`x11_dnd`) or a
//! Wayland compositor (`wayland_dnd`), and Linux's names for the release chord's keys in the
//! title ([`HOST_OS`]).

pub(crate) mod clipboard;
mod connectors;
mod feedback;
mod fingers;
mod gestures;
mod plane;
mod presentation;
mod syncobj;
mod wayland_dnd;
mod winsys;
mod x11_dnd;
mod x11_fingers;
mod x11_steps;
mod xlib;

pub(super) use connectors::connector_rates;
pub(super) use feedback::is_surface_of;
pub(super) use feedback::main_device_of as compositor_device;
pub(super) use fingers::{
    around as pinch_around, listen as listen_to_fingers, told as gestures_told,
};
pub(crate) use gestures::Told;
pub(super) use plane::plane_of as direct_plane;
pub(super) use presentation::times_of as present_times;
pub(super) use wayland_dnd::{
    event as wayland_dnd_event, install as wayland_dnd_install, pass as wayland_dnd_pass,
    remove as wayland_dnd_remove, wait as wayland_dnd_wait,
};
pub(super) use winsys::window_system;
pub(super) use x11_dnd::{
    event as x11_dnd_event, install as x11_dnd_install, pass as x11_dnd_pass,
    remove as x11_dnd_remove, wait as x11_dnd_wait,
};
pub(super) use x11_fingers::event as x11_fingers_event;
pub(super) use x11_steps::ask_steps as ask_x11_steps;

use crate::grab::HostOs;

/// The OS whose names the title gives the release chord's keys: Ctrl+Alt+Super, SDL's GUI key
/// being the Super key on Linux.
pub(super) const HOST_OS: HostOs = HostOs::Linux;

/// Whether the scroll SDL hands over now is a touchpad's fingers', where the window system says so.
pub(super) fn fingers_scrolled() -> bool {
    fingers::scrolled() || x11_fingers::scrolled()
}

/// Whether the fingers lifted since it was last asked, and how many ms after they last scrolled,
/// where the window system says that too.
pub(super) fn fingers_lifted() -> Option<Option<u32>> {
    let lifted = fingers::lifted().map(Some);
    lifted.or_else(|| x11_fingers::lifted().then_some(None))
}
