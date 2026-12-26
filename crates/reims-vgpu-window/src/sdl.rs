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

/// Turns SDL's own file-drop events on or off on Linux. They are on while a window on Wayland takes
/// host files: SDL's data device then accepts and finishes a drag the compositor gives it too, or
/// gives it alone (`crate::native`'s `wayland_dnd`, which its events go to). During a Wayland drag
/// out they are off, so a drop back onto the VM's own window is refused.
#[cfg(target_os = "linux")]
pub(crate) fn set_drop_events(enabled: bool) {
    use sdl3_sys::everything::{
        SDL_EVENT_DROP_BEGIN, SDL_EVENT_DROP_COMPLETE, SDL_EVENT_DROP_FILE,
        SDL_EVENT_DROP_POSITION, SDL_EVENT_DROP_TEXT, SDL_SetEventEnabled,
    };

    // SAFETY: SDL's video runs on the UI thread and its event types are its own constants.
    unsafe {
        for kind in [
            SDL_EVENT_DROP_BEGIN,
            SDL_EVENT_DROP_COMPLETE,
            SDL_EVENT_DROP_FILE,
            SDL_EVENT_DROP_POSITION,
            SDL_EVENT_DROP_TEXT,
        ] {
            SDL_SetEventEnabled(kind.0, enabled);
        }
    }
}

/// Turns SDL's own file-drop events off: a window that accepts host files reports
/// live drags through its own target (`crate::host_drag`), and no window takes
/// SDL's gathered drops. Called on the thread SDL's video runs on, once it has
/// started.
pub(crate) fn gate_drop_events() {
    #[cfg(target_os = "linux")]
    set_drop_events(false);
    #[cfg(not(target_os = "linux"))]
    {
        use sdl3_sys::everything::{
            SDL_EVENT_DROP_BEGIN, SDL_EVENT_DROP_COMPLETE, SDL_EVENT_DROP_FILE,
            SDL_EVENT_DROP_POSITION, SDL_EVENT_DROP_TEXT, SDL_SetEventEnabled,
        };

        // SAFETY: SDL's video runs and its event types are its own constants.
        unsafe {
            for kind in [
                SDL_EVENT_DROP_BEGIN,
                SDL_EVENT_DROP_COMPLETE,
                SDL_EVENT_DROP_FILE,
                SDL_EVENT_DROP_POSITION,
                SDL_EVENT_DROP_TEXT,
            ] {
                SDL_SetEventEnabled(kind.0, false);
            }
        }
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
