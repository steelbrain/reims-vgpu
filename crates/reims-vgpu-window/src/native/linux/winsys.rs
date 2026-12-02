//! The window system SDL's windows open through on Linux ([`window_system`], the choice of
//! `crate::winsys`): before SDL's video starts, the GPU of the first window's sink is asked whether
//! it presents to the session's Wayland compositor, and where it does not, to its X server, over
//! connections of this module's own, each made for the question and closed after it
//! ([`answers`]). libwayland-client
//! and libX11 are the libraries SDL opens, opened here by their names and their calls looked up
//! by name, so nothing is linked; a library or a call missing, or a connection refused, is a window
//! system the session does not have. The X server is asked about its default screen's default
//! visual, the one SDL's window takes.
//!
//! Where the session hands its Wayland connection over in `WAYLAND_SOCKET`, which a client can
//! take once, nothing is asked and SDL picks: a connection of this module's would take it from
//! SDL.

use std::ffi::{CStr, c_char, c_int, c_ulong, c_void};
use std::sync::OnceLock;

use reims_vgpu_vulkan::swapchain::WindowSystem;

use crate::present::FrameSink;
use crate::winsys::{Answers, Choice, asks_x11, choose};

/// The window system SDL's windows open through, from what the GPU of `sink`, the first window's,
/// answers ([`answers`], `crate::winsys`), logged at info with the answers; SDL's own pick where
/// there is no sink, its GPU cannot be asked, or the session's Wayland connection is handed over.
pub(crate) fn window_system(sink: Option<&dyn FrameSink>) -> Choice {
    if std::env::var_os("WAYLAND_SOCKET").is_some() {
        return Choice::Sdls;
    }
    let Some(answers) = sink.and_then(answers) else {
        return Choice::Sdls;
    };
    let choice = choose(Some(answers));
    log::info!(
        target: "reims_vgpu_window",
        "the windows' GPU presents to the Wayland compositor: {}; to the X server: {}; the windows \
         open through {}",
        said(answers.wayland, "no compositor"),
        if asks_x11(answers.wayland) {
            said(answers.x11, "no X server")
        } else {
            "not asked"
        },
        match choice {
            Choice::Sdls => "SDL's own pick",
            Choice::Wayland => "Wayland",
            Choice::X11 => "X11",
            Choice::Neither => "neither, so no window opens",
        }
    );
    choice
}

/// An answer as the log says it: `yes`, `no`, or `absent` where the session has no such window
/// system.
fn said(answer: Option<bool>, absent: &'static str) -> &'static str {
    match answer {
        Some(true) => "yes",
        Some(false) => "no",
        None => absent,
    }
}

/// Whether the GPU of `sink` presents to the session's Wayland compositor, and where it does not,
/// to its X server (`crate::winsys`), `None` for one the session does not have; `None` where the
/// sink has no GPU to ask.
fn answers(sink: &dyn FrameSink) -> Option<Answers> {
    let mut asked = true;
    let mut ask = |system| {
        let answer = sink.presents_to(system);
        asked &= answer.is_some();
        answer.unwrap_or(false)
    };
    // Each connection is live, and this thread's own, during its question.
    let wayland = with_wayland(|display| ask(WindowSystem::Wayland { display }));
    let x11 = if asks_x11(wayland) {
        with_xlib(|display, visual| ask(WindowSystem::Xlib { display, visual }))
    } else {
        None
    };
    asked.then_some(Answers { wayland, x11 })
}

/// Opens `name`, a library SDL opens too, for the process: `None` where it is not installed.
fn open(name: &CStr) -> Option<Library> {
    // SAFETY: a library of the window system's, opened by its name; it stays loaded for the
    // process, as SDL's own opening of it keeps it.
    let lib = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    (!lib.is_null()).then_some(Library(lib))
}

/// An opened library's handle.
struct Library(*mut c_void);

impl Library {
    /// The call `name`, read as a `T`, a function pointer of its C type.
    ///
    /// # Safety
    ///
    /// `T` is the C type of the library's symbol `name`, a function pointer.
    unsafe fn call<T: Copy>(&self, name: &CStr) -> Option<T> {
        // SAFETY: a live handle and a symbol name.
        let p = unsafe { libc::dlsym(self.0, name.as_ptr()) };
        // SAFETY: the caller's: `T` is the symbol's type, a pointer's size.
        (!p.is_null()).then(|| unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }
}

/// `wl_display_connect`.
type Connect = unsafe extern "C" fn(*const c_char) -> *mut c_void;
/// `wl_display_disconnect`.
type Disconnect = unsafe extern "C" fn(*mut c_void);

/// libwayland-client's calls this module makes.
#[derive(Clone, Copy)]
struct Wayland {
    connect: Connect,
    disconnect: Disconnect,
}

/// `XOpenDisplay`.
type OpenDisplay = unsafe extern "C" fn(*const c_char) -> *mut c_void;
/// `XDefaultScreen`.
type DefaultScreen = unsafe extern "C" fn(*mut c_void) -> c_int;
/// `XDefaultVisual`.
type DefaultVisual = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
/// `XVisualIDFromVisual`.
type VisualId = unsafe extern "C" fn(*mut c_void) -> c_ulong;
/// `XCloseDisplay`.
type CloseDisplay = unsafe extern "C" fn(*mut c_void) -> c_int;

/// libX11's calls this module makes.
#[derive(Clone, Copy)]
struct Xlib {
    open_display: OpenDisplay,
    default_screen: DefaultScreen,
    default_visual: DefaultVisual,
    visual_id: VisualId,
    close_display: CloseDisplay,
}

/// libwayland-client's calls, looked up once: `None` where the library or a call is missing.
fn wayland_calls() -> Option<Wayland> {
    static CALLS: OnceLock<Option<Wayland>> = OnceLock::new();
    *CALLS.get_or_init(|| {
        let lib = open(c"libwayland-client.so.0")?;
        // SAFETY: each is libwayland-client's call of that name, of the C type it is read as
        // (wayland-client-core.h).
        unsafe {
            Some(Wayland {
                connect: lib.call(c"wl_display_connect")?,
                disconnect: lib.call(c"wl_display_disconnect")?,
            })
        }
    })
}

/// libX11's calls, looked up once: `None` where the library or a call is missing.
fn xlib_calls() -> Option<Xlib> {
    static CALLS: OnceLock<Option<Xlib>> = OnceLock::new();
    *CALLS.get_or_init(|| {
        let lib = open(c"libX11.so.6")?;
        // SAFETY: each is libX11's call of that name, of the C type it is read as (Xlib.h).
        unsafe {
            Some(Xlib {
                open_display: lib.call(c"XOpenDisplay")?,
                default_screen: lib.call(c"XDefaultScreen")?,
                default_visual: lib.call(c"XDefaultVisual")?,
                visual_id: lib.call(c"XVisualIDFromVisual")?,
                close_display: lib.call(c"XCloseDisplay")?,
            })
        }
    })
}

/// `ask` with a connection to the session's Wayland compositor (`WAYLAND_DISPLAY`'s), made for it
/// and closed after: `None` where there is none to connect to.
fn with_wayland(ask: impl FnOnce(*mut c_void) -> bool) -> Option<bool> {
    let calls = wayland_calls()?;
    // SAFETY: libwayland-client's call; NULL connects to the session's compositor.
    let display = unsafe { (calls.connect)(std::ptr::null()) };
    if display.is_null() {
        return None;
    }
    let answer = ask(display);
    // SAFETY: the connection made above, used by no one else.
    unsafe { (calls.disconnect)(display) };
    Some(answer)
}

/// `ask` with a connection to the session's X server (`DISPLAY`'s), made for it and closed after,
/// and its default screen's default visual: `None` where there is none to connect to.
fn with_xlib(ask: impl FnOnce(*mut c_void, c_ulong) -> bool) -> Option<bool> {
    let calls = xlib_calls()?;
    // SAFETY: libX11's call; NULL connects to the session's server.
    let display = unsafe { (calls.open_display)(std::ptr::null()) };
    if display.is_null() {
        return None;
    }
    // SAFETY: the live connection made above, and the screen and visual it names.
    let visual = unsafe {
        let screen = (calls.default_screen)(display);
        (calls.visual_id)((calls.default_visual)(display, screen))
    };
    let answer = ask(display, visual);
    // SAFETY: the connection made above, used by no one else.
    unsafe { (calls.close_display)(display) };
    Some(answer)
}
