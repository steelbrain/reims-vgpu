//! A guest display's own window: on macOS an AppKit window per display, whose `CAMetalLayer`
//! the display's current frame is drawn into in one GPU pass, and whose keyboard, pointer and
//! scroll input goes to the host through [`WindowCallbacks`];
//! on Linux and Windows an SDL3 window per display, on Wayland or X11, or Win32, whose Vulkan
//! swapchain the frame is drawn into the same way, on the runtime's own device. On macOS's Vulkan platform the frame goes
//! into a Vulkan swapchain over the window's `CAMetalLayer` likewise, through the same presenter
//! (`present`).
//!
//! What the window does for the person at the host is listed in `features.md`, next to this
//! crate's manifest: each entry there is deliberate, and names the test that holds it.
//!
//! The crate knows nothing of devices or displays. `reims-vgpu` makes a [`Window`] for a display
//! created with a [`WindowConfig`], tells it what the guest does (a new frame, a mode, the cursor)
//! and gives it a [`FrameSink`] that presents the display's current frame in it. On macOS
//! the window opens once the process's main thread runs its run loop, as QEMU's does under
//! `-display none`: nothing here waits for the main thread. On Linux and Windows it opens on the
//! library's UI thread, and the process's main thread is never used.
//!
//! Modules:
//! - what a window decides, with no AppKit in it, each unit-tested: [`geometry`] (the image's
//!   rectangle and the pointer's position in it), [`keymap`] (macOS key codes to USB usages),
//!   [`keys`] (modifiers and the keys held down), [`grab`] (who gets the keyboard, when a window
//!   holds it, and where the pointer may go), [`beyond`] (a drag past the image's edge, onto the
//!   guest's other displays), [`scroll`] (wheel and trackpad deltas to notches or smooth scrolling),
//!   [`env`](mod@env) (the `REIMS_VGPU_WINDOW_*` variables) and [`winsys`] (on Linux, the window
//!   system the windows open through: one their GPU presents to);
//! - a close the person asks for, which ends the VM, and the question asked before it: [`close`]
//!   (when the window asks, its words, and what an answer does), with each OS's question in its
//!   `native` side: on Linux one the library draws in the window (`native/sdl_thread/question`);
//! - the host's screens ([`screens`]), as the OS lists them;
//! - on Linux, a plane the compositor shows a presented surface's own buffer on over the window,
//!   with no draw of the window's own (`direct`), the sink deciding at each frame;
//! - reims-vgpu's icon, which the Dock or the task bar shows for the windows (`icon`);
//! - what the host is told on stderr of whether a window shows (`told`);
//! - the window itself: [`handle`] (the [`Window`] the display holds), and its OS side
//!   (`native`, one directory per OS behind one file). On macOS (`native/macos/`) that is the
//!   AppKit side, on the main thread but for the render thread: `main_thread` (work posted to the
//!   main thread, and the state only it touches), `app` (the application, its menu and its end),
//!   `shell` (a display's `NSWindow` and its delegate), `view` (its content view, layer and
//!   layout), `render` (the thread that draws each frame into the layer), `input` (the view's and
//!   the application's events to the host's callbacks), `cursor` (the guest's cursor as the
//!   host's). On Linux and Windows
//!   (`native/sdl_thread/`) it is SDL's: a UI thread of the library's own that SDL runs on
//!   (`ui`), a window's input there (`input`, `keymap`), and its render thread (`render`), which
//!   draws through a presenter the display's sink makes over the window's swapchain (`present`,
//!   which macOS's render thread draws through too on the Vulkan platform), with the window's
//!   shell and cursor SDL's shared ones (`sdl`), and what each OS adds in its own file
//!   (`native/linux.rs`, `native/windows.rs`).

// Tests start threads of their own (`clippy.toml`).
#![cfg_attr(test, allow(clippy::disallowed_types))]

pub mod awake;
pub mod beyond;
mod close;
pub mod config;
#[cfg(target_os = "linux")]
pub mod direct;
pub mod env;
pub mod game;
pub mod geometry;
pub mod grab;
pub mod handle;
// Live host-drag events: a window with its own OS drop target (Windows' OLE target, Linux's
// X11 XDND target) reports enter/over/leave/drop through this client.
#[cfg_attr(
    not(any(target_os = "windows", target_os = "linux")),
    allow(
        dead_code,
        reason = "only Windows and Linux (X11 or Wayland) have a live drop target of their own"
    )
)]
pub(crate) mod host_drag;
// The host's own drag of files dragged out of the guest: Windows runs OLE's, Linux X11 runs
// XDND's and Linux Wayland a wl_data_source (`native/windows/drag.rs`,
// `native/linux/x11_dnd/source.rs`, `native/linux/wayland_dnd/source.rs`). Its decisions are
// tested on every host.
#[cfg(any(target_os = "windows", target_os = "linux", test))]
pub(crate) mod drag_out;
// The files of the drags of an X server and a Wayland compositor, tested on every host.
#[cfg(any(target_os = "linux", test))]
mod drag_uri;
mod icon;
mod input;
pub mod keymap;
pub mod keys;
mod native;
mod pace;
mod present;
pub mod screens;
pub mod scroll;
mod shake;
mod surface;
#[cfg_attr(
    target_os = "macos",
    allow(dead_code, reason = "SDL's windows alone tell most of these lines")
)]
mod told;
// The guest's trackpad under the host's touchpad: Windows alone tells its windows where the fingers
// are (`native/windows/touchpad.rs`). Its decisions are tested on every host.
#[cfg_attr(
    not(target_os = "windows"),
    allow(dead_code, reason = "the others tell of a pinch or a twist alone")
)]
mod touch;
pub mod winsys;

// The SDL3 window, Linux's and Windows's (`native/sdl_thread.rs`).
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod sdl;

/// Checks of a window that keeps a shape that need the process's main thread, which AppKit runs
/// on: the `shape_checks` test, a harness of its own, runs them (`tests/shape_checks.rs`). Not
/// part of the API.
#[cfg(target_os = "macos")]
#[doc(hidden)]
pub mod shape_checks {
    pub use crate::native::shape_checks::*;
}

pub use close::{title_note, vm_disk_full, vm_disk_waits, vm_failed, vm_resetting, vm_saving};
pub use config::{
    BUTTON_EXTRA, BUTTON_LEFT, BUTTON_MIDDLE, BUTTON_RIGHT, BUTTON_SIDE, CloseFn, GuestScroll,
    GuestTouch, KeyFn, Landed, MomentumPhase, PointerBeyond, PointerFn, PointerMotion, ResumeFn,
    ScrollEvent, ScrollFn, ScrollPhase, WindowCallbacks, WindowConfig,
};
pub use handle::{DrawnCursor, DrawnOverlay, FrameSink, Glyph, ImagePlace, PixelRect, Window};
pub use keys::{guest_resumed, guest_started};
pub use present::{Drawn, Look, PresentTimes, Presenter, Screened, VulkanTarget, WindowSystem};
pub use screens::HostScreen;
pub use touch::{HALF_HEIGHT as TOUCH_HALF_HEIGHT, HALF_WIDTH as TOUCH_HALF_WIDTH};

#[cfg(test)]
mod features;
