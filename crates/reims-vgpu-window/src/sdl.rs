//! A display's window through SDL3. SDL is the window library: it opens and sizes the window,
//! follows the screen's scale (fractional ones included), reports the window's changes, sets the
//! guest's cursor, and gives the surface the window is drawn into, so this crate speaks no window
//! system's protocol of its own but where an OS's extension does ([`os`]).
//!
//! - **Linux and Windows** (`native/sdl_thread/sdl.rs`, the only window there): Wayland's or
//!   X11's window, or Win32's, presented through Vulkan on the runtime's own device. SDL runs on a
//!   thread of the library's own, `reims-vgpu.ui` (`native/sdl_thread/ui.rs`), started with the
//!   first window or the first look at the host's screens: QEMU's main thread is never taken nor
//!   waited on. Work for it is posted and runs between its events; the window's input reaches the
//!   host's callbacks there, one at a time, in the order the events came
//!   (`native/sdl_thread/input.rs`, `native/sdl_thread/keymap.rs`). Each window has a render
//!   thread too, `reims-vgpu.window` (`native/sdl_thread/render.rs`), which draws the display's
//!   current frame into the window's swapchain through the display's sink.
//!
//! Modules: [`shell`] (the windows open, each one's opening, size, title, layout,
//! events and end), [`cursor`] (the guest's cursor as SDL's) and [`units`] (SDL's sizes, points
//! or pixels, and a window's first size in them).

pub(crate) mod cursor;
pub(crate) mod shell;
pub(crate) mod units;

/// What the window does its own way on each OS: the window's making and placing, its surface,
/// its input and its end.
pub(crate) use crate::native::sdl_os as os;

use std::ffi::{CStr, CString};

/// SDL's last error, for a log line.
pub(crate) fn sdl_error() -> String {
    // SAFETY: SDL's error is a string it keeps for the thread, valid until its next call.
    unsafe { CStr::from_ptr(sdl3_sys::everything::SDL_GetError()) }
        .to_string_lossy()
        .into_owned()
}

/// SDL's file-drop events as host-drop asks them ([`crate::host_drop::file_drop_events`]):
/// turned on where it has an endpoint (`crate::env`). With none, SDL's drop events are left as
/// SDL has them, and the shell ignores every drop, as it did before host drops. Called on the
/// thread SDL's video runs on, once it has started.
pub(crate) fn gate_drop_events() {
    use sdl3_sys::everything::{SDL_EVENT_DROP_FILE, SDL_SetEventEnabled};

    // A Windows window with a live host-drag endpoint owns its OLE drop target: SDL's own
    // drop target must not register there, or its target would replace ours.
    #[cfg(target_os = "windows")]
    if crate::env::settings().host_drag_url.is_some() {
        // SAFETY: SDL's video runs and its event types are its own constants.
        unsafe {
            SDL_SetEventEnabled(SDL_EVENT_DROP_FILE.0, false);
            SDL_SetEventEnabled(sdl3_sys::everything::SDL_EVENT_DROP_TEXT.0, false);
        }
        return;
    }
    let endpoint = crate::env::settings().host_drop_url.is_some();
    if let Some(enabled) = crate::host_drop::file_drop_events(endpoint) {
        // SAFETY: SDL's video runs and its event type is its own constant.
        unsafe { SDL_SetEventEnabled(SDL_EVENT_DROP_FILE.0, enabled) };
    }
}

/// Keeps the host's screen on, with no screen saver, while the guest plays a video (`keep`), or
/// lets it go (`crate::awake`), on SDL's thread. SDL asks the session over D-Bus where it has it,
/// else the compositor or the X server, and Windows (read from SDL 3.4.22's code,
/// `SuspendScreenSaver` of each driver). Where none takes it, the screen follows the host's own
/// settings, and that is logged.
pub(crate) fn keep_screen_on(keep: bool) {
    use sdl3_sys::everything::{SDL_DisableScreenSaver, SDL_EnableScreenSaver};

    // SAFETY: SDL's video runs, on this thread.
    let taken = unsafe {
        if keep {
            SDL_DisableScreenSaver()
        } else {
            SDL_EnableScreenSaver()
        }
    };
    if keep && !taken {
        log::warn!(
            "the host's screen may turn off while the guest plays a video: {}",
            sdl_error()
        );
    }
}

/// A string SDL takes, from `text`, with any NUL dropped.
pub(crate) fn c_string(text: &str) -> CString {
    CString::new(text.replace('\0', "")).unwrap_or_default()
}
