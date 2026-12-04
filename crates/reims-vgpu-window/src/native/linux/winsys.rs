//! The window system SDL's windows open through on Linux ([`window_system`], the choice of
//! `crate::winsys`): before SDL's video starts, the GPU of the first window's sink is asked whether
//! it presents to a window of the session's Wayland compositor, and where it does not, to one of
//! its X server ([`answers`]), once, as SDL's video starts. Each question is asked of a window
//! made for it, over a connection of this module's own, and both are destroyed after it, whatever
//! the answer: on Wayland a `wl_surface` given no role, which the compositor never shows, and on
//! X11 a 1 x 1 window on the default screen's root, of its default visual, the one SDL's window
//! takes. The sink makes a Vulkan surface of the window and asks what its swapchain asks of a
//! window's surface ([`FrameSink::presents_to`]). Where the GPU presents to the X server's
//! window, the window is then mapped, and an X server that does not show it within [`SHOW_WAIT`]
//! is no route ([`Shown`]): SDL's opening of a window on X11 (`X11_ShowWindow`) waits for the
//! window manager to show it, with no bound. Measured on homelab-um870's KWin session: its window
//! manager showed no X client's window, neither SDL's (potluck jobs m3-max-87109, m3-max-87121,
//! m3-max-87122 and m3-max-87130, the session locked and unlocked), whose opening never returned,
//! nor a 1 x 1 one made as this module makes it, while an override-redirect one, which no window
//! manager handles, was shown in 10 ms (m3-max-87158). Where it does not present to the Wayland
//! window, the GPU the compositor composites on is read from that window's dma-buf feedback
//! (`feedback.rs`) for the host's no-window lines (`crate::told`), which name it as the GPU the
//! desktop is drawn on. libwayland-client and libX11 are the
//! libraries SDL opens, opened here by their names and their calls and interface tables looked up
//! by name, so nothing is linked; a library or a call missing, a connection refused, or a
//! compositor that lists no `wl_compositor` is a window system the session does not have.
//!
//! Where the session hands its Wayland connection over in `WAYLAND_SOCKET`, which a client can
//! take once, nothing is asked and SDL picks: a connection of this module's would take it from
//! SDL.

use std::ffi::{CStr, c_char, c_int, c_long, c_uint, c_ulong, c_void};
use std::sync::OnceLock;
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::MonoTime;
use reims_vgpu_vulkan::swapchain::WindowSystem;

use super::feedback::{Argument, RegistryListener, global_remove, main_device_of_surface};
use crate::present::FrameSink;
use crate::told;
use crate::winsys::{Answers, Choice, asks_x11, choose};

/// The window system SDL's windows open through, from what the GPU of `sink`, the first window's,
/// answers ([`answers`], `crate::winsys`), logged at info with the answers and why each no; SDL's
/// own pick where there is no sink, its GPU cannot be asked, or the session's Wayland connection
/// is handed over.
pub(crate) fn window_system(sink: Option<&dyn FrameSink>) -> Choice {
    if std::env::var_os("WAYLAND_SOCKET").is_some() {
        return Choice::Sdls;
    }
    let Some(asked) = sink.and_then(answers) else {
        return Choice::Sdls;
    };
    let choice = choose(Some(asked.answers()));
    log::info!(
        target: "reims_vgpu_window",
        "the windows' GPU presents to a window of the Wayland compositor: {}; of the X server: \
         {}; the windows open through {}",
        said(asked.wayland.as_ref(), "no compositor"),
        if asks_x11(asked.answers().wayland) {
            said(asked.x11.as_ref(), "no X server")
        } else {
            "not asked".to_owned()
        },
        match choice {
            Choice::Sdls => "SDL's own pick",
            Choice::X11 => "X11",
            Choice::Neither => "neither, so no window opens",
        }
    );
    choice
}

/// An answer as the log says it: `yes`, `no (why)`, or `absent` where the session has no such
/// window system.
fn said(answer: Option<&Result<(), String>>, absent: &str) -> String {
    match answer {
        Some(Ok(())) => "yes".to_owned(),
        Some(Err(why)) => format!("no ({why})"),
        None => absent.to_owned(),
    }
}

/// What the GPU answered of each window system's window: why not where it does not present to
/// it; `None` for one the session does not have, or was not asked about.
struct Asked {
    /// The Wayland compositor's window.
    wayland: Option<Result<(), String>>,
    /// The X server's window, asked only where the GPU does not present to the compositor's.
    x11: Option<Result<(), String>>,
}

impl Asked {
    /// The answers, as the choice takes them.
    fn answers(&self) -> Answers {
        Answers {
            wayland: self.wayland.as_ref().map(Result::is_ok),
            x11: self.x11.as_ref().map(Result::is_ok),
        }
    }
}

/// Whether the GPU of `sink` presents to a window of the session's Wayland compositor, and where
/// it does not, to one of its X server (`crate::winsys`, the module doc); `None` where the sink
/// has no GPU to ask.
fn answers(sink: &dyn FrameSink) -> Option<Asked> {
    let mut asked = true;
    let mut ask = |system| {
        let answer = sink.presents_to(system);
        asked &= answer.is_some();
        answer.unwrap_or(Ok(()))
    };
    // Each connection and window is live, and this thread's own, during its question.
    let wayland = with_wayland(|display, surface| {
        let answer = ask(WindowSystem::Wayland { display, surface });
        if answer.is_err() {
            // The GPU the compositor composites on, which can show a window there, for the
            // host's no-window lines (`crate::told`).
            // SAFETY: the live connection and surface made for the question.
            if let Some(node) = unsafe { main_device_of_surface(display, surface) } {
                told::desktop_is_on(node);
            }
        }
        answer
    });
    let x11 = if asks_x11(wayland.as_ref().map(Result::is_ok)) {
        with_xlib(|display, window| ask(WindowSystem::Xlib { display, window }))
            .map(|(answer, shown)| answer.and_then(|()| shown.ask()))
    } else {
        None
    };
    asked.then_some(Asked { wayland, x11 })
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

    /// The address of the library's data `name`.
    fn data(&self, name: &CStr) -> Option<*const c_void> {
        // SAFETY: a live handle and a symbol name.
        let p = unsafe { libc::dlsym(self.0, name.as_ptr()) };
        (!p.is_null()).then_some(p.cast_const())
    }
}

/// `wl_display_connect`.
type Connect = unsafe extern "C" fn(*const c_char) -> *mut c_void;
/// `wl_display_disconnect` and `wl_proxy_destroy`.
type OfProxy = unsafe extern "C" fn(*mut c_void);
/// `wl_display_roundtrip`.
type Roundtrip = unsafe extern "C" fn(*mut c_void) -> c_int;
/// `wl_proxy_marshal_array_flags`, the interface being one of the library's `wl_interface`s.
type Marshal =
    unsafe extern "C" fn(*mut c_void, u32, *const c_void, u32, u32, *mut Argument) -> *mut c_void;
/// `wl_proxy_add_listener`.
type AddListener = unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void) -> c_int;
/// `wl_proxy_get_version`.
type ProxyVersion = unsafe extern "C" fn(*mut c_void) -> u32;

/// libwayland-client's calls and interface tables this module uses.
#[derive(Clone, Copy)]
struct Wayland {
    connect: Connect,
    disconnect: OfProxy,
    roundtrip: Roundtrip,
    marshal: Marshal,
    add_listener: AddListener,
    proxy_destroy: OfProxy,
    proxy_version: ProxyVersion,
    /// `wl_registry_interface`.
    registry: *const c_void,
    /// `wl_compositor_interface`.
    compositor: *const c_void,
    /// `wl_surface_interface`.
    surface: *const c_void,
}

// SAFETY: function pointers and the library's own interface tables, never written.
unsafe impl Send for Wayland {}
// SAFETY: as above.
unsafe impl Sync for Wayland {}

/// `wl_display.get_registry`'s opcode.
const GET_REGISTRY: u32 = 1;
/// `wl_registry.bind`'s opcode.
const BIND: u32 = 0;
/// `wl_compositor.create_surface`'s opcode.
const CREATE_SURFACE: u32 = 0;
/// `wl_surface.destroy`'s opcode.
const DESTROY: u32 = 0;
/// `WL_MARSHAL_FLAG_DESTROY`.
const MARSHAL_DESTROY: u32 = 1;
/// The newest `wl_compositor` bound: version 4, which every libwayland-client since 1.4 knows.
const COMPOSITOR_VERSION: u32 = 4;

/// `XOpenDisplay`.
type OpenDisplay = unsafe extern "C" fn(*const c_char) -> *mut c_void;
/// `XDefaultScreen`.
type DefaultScreen = unsafe extern "C" fn(*mut c_void) -> c_int;
/// `XRootWindow`.
type RootWindow = unsafe extern "C" fn(*mut c_void, c_int) -> c_ulong;
/// `XCreateSimpleWindow`.
type CreateSimpleWindow = unsafe extern "C" fn(
    *mut c_void,
    c_ulong,
    c_int,
    c_int,
    c_uint,
    c_uint,
    c_uint,
    c_ulong,
    c_ulong,
) -> c_ulong;
/// `XDestroyWindow` and `XMapWindow`.
type OfWindow = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int;
/// `XSelectInput`.
type SelectInput = unsafe extern "C" fn(*mut c_void, c_ulong, c_long) -> c_int;
/// `XCheckTypedWindowEvent`, the event an `XEvent`.
type CheckTypedWindowEvent =
    unsafe extern "C" fn(*mut c_void, c_ulong, c_int, *mut c_void) -> c_int;
/// `XConnectionNumber`.
type ConnectionNumber = unsafe extern "C" fn(*mut c_void) -> c_int;
/// `XCloseDisplay`.
type CloseDisplay = unsafe extern "C" fn(*mut c_void) -> c_int;

/// libX11's calls this module makes.
#[derive(Clone, Copy)]
struct Xlib {
    open_display: OpenDisplay,
    default_screen: DefaultScreen,
    root_window: RootWindow,
    create_simple_window: CreateSimpleWindow,
    destroy_window: OfWindow,
    map_window: OfWindow,
    select_input: SelectInput,
    check_typed_window_event: CheckTypedWindowEvent,
    connection_number: ConnectionNumber,
    close_display: CloseDisplay,
}

/// libwayland-client's calls and tables, looked up once: `None` where the library or one of them
/// is missing.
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
                roundtrip: lib.call(c"wl_display_roundtrip")?,
                marshal: lib.call(c"wl_proxy_marshal_array_flags")?,
                add_listener: lib.call(c"wl_proxy_add_listener")?,
                proxy_destroy: lib.call(c"wl_proxy_destroy")?,
                proxy_version: lib.call(c"wl_proxy_get_version")?,
                registry: lib.data(c"wl_registry_interface")?,
                compositor: lib.data(c"wl_compositor_interface")?,
                surface: lib.data(c"wl_surface_interface")?,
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
                root_window: lib.call(c"XRootWindow")?,
                create_simple_window: lib.call(c"XCreateSimpleWindow")?,
                destroy_window: lib.call(c"XDestroyWindow")?,
                map_window: lib.call(c"XMapWindow")?,
                select_input: lib.call(c"XSelectInput")?,
                check_typed_window_event: lib.call(c"XCheckTypedWindowEvent")?,
                connection_number: lib.call(c"XConnectionNumber")?,
                close_display: lib.call(c"XCloseDisplay")?,
            })
        }
    })
}

/// `ask` with a connection to the session's Wayland compositor (`WAYLAND_DISPLAY`'s) and a
/// `wl_surface` of it ([`with_surface`]), made for it and destroyed after, whatever it answers:
/// `None` where there is no compositor to connect to, or no surface is made.
fn with_wayland<T>(ask: impl FnOnce(*mut c_void, *mut c_void) -> T) -> Option<T> {
    let calls = wayland_calls()?;
    // SAFETY: libwayland-client's call; NULL connects to the session's compositor.
    let display = unsafe { (calls.connect)(std::ptr::null()) };
    if display.is_null() {
        return None;
    }
    // SAFETY: the connection made above, this thread's alone.
    let answer = unsafe { with_surface(&calls, display, ask) };
    // SAFETY: the connection made above, every proxy of it this module made destroyed.
    unsafe { (calls.disconnect)(display) };
    answer
}

/// A global listed: `wl_compositor`'s name and version kept.
unsafe extern "C" fn global(
    data: *mut c_void,
    _registry: *mut c_void,
    name: u32,
    interface: *const c_char,
    version: u32,
) {
    // SAFETY: `data` is the `Option<(u32, u32)>` the listener was added with, which outlives the
    // registry; `interface` is the event's string.
    let (listed, interface) = unsafe {
        (
            &mut *data.cast::<Option<(u32, u32)>>(),
            CStr::from_ptr(interface),
        )
    };
    if interface == c"wl_compositor" {
        *listed = Some((name, version));
    }
}

static REGISTRY_LISTENER: RegistryListener = RegistryListener {
    global,
    global_remove,
};

/// `ask` with `display` and a `wl_surface` of it, given no role: the registry, `wl_compositor`
/// bound, the surface made, and each destroyed after the question, whatever it answers, and on
/// every path that made it. `None` where the round trip fails, the compositor lists no
/// `wl_compositor`, or a request makes no proxy.
///
/// # Safety
///
/// `display` is a live connection of the caller's own, which no other thread uses during the call.
unsafe fn with_surface<T>(
    calls: &Wayland,
    display: *mut c_void,
    ask: impl FnOnce(*mut c_void, *mut c_void) -> T,
) -> Option<T> {
    // The registry listener's data: it outlives the registry, destroyed before this returns.
    let mut listed: Option<(u32, u32)> = None;
    let mut args = [Argument {
        o: std::ptr::null_mut(),
    }];
    // SAFETY: the caller's live connection; the request's one argument is its new registry.
    let registry = unsafe {
        (calls.marshal)(
            display,
            GET_REGISTRY,
            calls.registry,
            (calls.proxy_version)(display),
            0,
            args.as_mut_ptr(),
        )
    };
    if registry.is_null() {
        return None;
    }
    // SAFETY: the registry made above, and `listed`, which outlives it.
    let found = unsafe {
        (calls.add_listener)(
            registry,
            (&raw const REGISTRY_LISTENER).cast(),
            (&raw mut listed).cast(),
        );
        ((calls.roundtrip)(display) >= 0)
            .then_some(listed)
            .flatten()
    };
    let mut answer = None;
    if let Some((name, version)) = found {
        let version = version.min(COMPOSITOR_VERSION);
        // SAFETY: the caller's connection, and the registry made above, which lists
        // `wl_compositor` as `name` at `version` or later.
        answer = unsafe { with_compositor(calls, display, registry, name, version, ask) };
    }
    // SAFETY: the registry made above, nothing made of it left: the compositor's proxy is
    // destroyed.
    unsafe { (calls.proxy_destroy)(registry) };
    answer
}

/// `ask` with `display` and a `wl_surface` of it: `wl_compositor`, the global `name` of
/// `registry`, bound at `version`, the surface made, and both destroyed after the question.
///
/// # Safety
///
/// `display` is a live connection of the caller's own, and `registry` a live registry of it, which
/// lists `wl_compositor` as `name` at `version` or later.
unsafe fn with_compositor<T>(
    calls: &Wayland,
    display: *mut c_void,
    registry: *mut c_void,
    name: u32,
    version: u32,
    ask: impl FnOnce(*mut c_void, *mut c_void) -> T,
) -> Option<T> {
    let mut bind = [
        Argument { u: name },
        Argument {
            s: c"wl_compositor".as_ptr(),
        },
        Argument { u: version },
        Argument {
            o: std::ptr::null_mut(),
        },
    ];
    // SAFETY: the caller's registry; `wl_registry.bind`'s arguments, the last its new proxy.
    let compositor = unsafe {
        (calls.marshal)(
            registry,
            BIND,
            calls.compositor,
            version,
            0,
            bind.as_mut_ptr(),
        )
    };
    if compositor.is_null() {
        return None;
    }
    let mut made = [Argument {
        o: std::ptr::null_mut(),
    }];
    // SAFETY: the compositor bound above; the request's one argument is its new surface.
    let surface = unsafe {
        (calls.marshal)(
            compositor,
            CREATE_SURFACE,
            calls.surface,
            version,
            0,
            made.as_mut_ptr(),
        )
    };
    let answer = (!surface.is_null()).then(|| {
        let answer = ask(display, surface);
        // SAFETY: the surface made above, destroyed by its `destroy` request, nothing made of
        // it left: the question destroyed the Vulkan surface it made of it.
        unsafe {
            (calls.marshal)(
                surface,
                DESTROY,
                std::ptr::null(),
                version,
                MARSHAL_DESTROY,
                std::ptr::null_mut(),
            )
        };
        answer
    });
    // SAFETY: the compositor bound above, which has no destroy request, its surface destroyed.
    unsafe { (calls.proxy_destroy)(compositor) };
    answer
}

/// `ask` with a connection to the session's X server (`DISPLAY`'s) and an unmapped window of it,
/// on its default screen's root, of the root's visual, its default one, each made for it, with
/// them as a [`Shown`], which asks whether the X server shows the window once mapped and destroys
/// both as it drops, whatever was asked; `None` where there is no server to connect to, or no
/// window is made.
fn with_xlib(
    ask: impl FnOnce(*mut c_void, c_ulong) -> Result<(), String>,
) -> Option<(Result<(), String>, Shown)> {
    let calls = xlib_calls()?;
    // SAFETY: libX11's call; NULL connects to the session's server.
    let display = unsafe { (calls.open_display)(std::ptr::null()) };
    if display.is_null() {
        return None;
    }
    // SAFETY: the live connection made above, and the screen and root window it names; the
    // window is 1 x 1 pixels, with no border.
    let window = unsafe {
        let screen = (calls.default_screen)(display);
        let root = (calls.root_window)(display, screen);
        (calls.create_simple_window)(display, root, 0, 0, 1, 1, 0, 0, 0)
    };
    let shown = Shown {
        calls,
        display,
        window,
    };
    // Where no window is made, `shown` drops here, closing the connection.
    (window != 0).then(|| (ask(display, window), shown))
}

/// How long the X server is given to show a window of the question's ([`shown`]).
const SHOW_WAIT: Duration = Duration::from_secs(3);

/// `MapNotify`'s event type.
const MAP_NOTIFY: c_int = 19;
/// `StructureNotifyMask`.
const STRUCTURE_NOTIFY_MASK: c_long = 1 << 17;

/// The connection and window of the X server's question, destroyed and closed as it drops,
/// whether or not it was asked whether the X server shows the window.
struct Shown {
    calls: Xlib,
    display: *mut c_void,
    /// The window; 0 where none was made.
    window: c_ulong,
}

impl Shown {
    /// Maps the window and waits for the X server to say it is shown ([`shown`]).
    fn ask(self) -> Result<(), String> {
        let (calls, display, window) = (self.calls, self.display, self.window);
        // SAFETY: the live connection and window, the Vulkan surface the question made of it
        // destroyed.
        let fd = unsafe {
            (calls.select_input)(display, window, STRUCTURE_NOTIFY_MASK);
            (calls.map_window)(display, window);
            (calls.connection_number)(display)
        };
        // An `XEvent`: a union of 24 longs.
        let mut event = [0 as c_long; 24];
        let now = super::super::sdl_thread::now;
        let is_shown = shown(
            now().saturating_add(SHOW_WAIT),
            now,
            // SAFETY: the live connection and window; `event` is an `XEvent`'s size. It flushes
            // the requests and reads what the server sent without blocking.
            || unsafe {
                (calls.check_typed_window_event)(
                    display,
                    window,
                    MAP_NOTIFY,
                    event.as_mut_ptr().cast(),
                ) != 0
            },
            |left| {
                let mut fd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let ms = c_int::try_from(left.as_millis())
                    .unwrap_or(c_int::MAX)
                    .max(1);
                // SAFETY: one pollfd, of the connection's socket.
                unsafe { libc::poll(&mut fd, 1, ms) };
            },
        );
        if is_shown {
            Ok(())
        } else {
            Err(format!(
                "its window manager has not shown a window in {} s",
                SHOW_WAIT.as_secs()
            ))
        }
    }
}

impl Drop for Shown {
    fn drop(&mut self) {
        // SAFETY: the window made of the connection, nothing made of it left: the question
        // destroyed the Vulkan surface it made of it; then the connection, used by no one else.
        unsafe {
            if self.window != 0 {
                (self.calls.destroy_window)(self.display, self.window);
            }
            (self.calls.close_display)(self.display);
        }
    }
}

/// Whether `is_shown` says yes before `until` on the clock `now`, asked again each time `wait`,
/// given the time left, returns: as soon as it says yes, and no later than `until`.
fn shown(
    until: MonoTime,
    mut now: impl FnMut() -> MonoTime,
    mut is_shown: impl FnMut() -> bool,
    mut wait: impl FnMut(Duration),
) -> bool {
    loop {
        if is_shown() {
            return true;
        }
        let left = until.saturating_duration_since(now());
        if left.is_zero() {
            return false;
        }
        wait(left);
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// The X server's question waits for the window manager to show the window no longer than
    /// [`SHOW_WAIT`], where it never does, and returns at the first yes where it does: SDL's
    /// own opening, which has no bound, starts only after a window of the X server's was shown.
    #[test]
    fn an_x_window_the_window_manager_does_not_show_is_given_up_on_at_the_wait_s_end() {
        let clock = Cell::new(MonoTime::from_nanos(1_000));
        let until = clock.get().saturating_add(SHOW_WAIT);
        let waits = Cell::new(0u32);
        let wait = |left: Duration| {
            waits.set(waits.get() + 1);
            clock.set(
                clock
                    .get()
                    .saturating_add(left.min(Duration::from_millis(250))),
            );
        };

        assert!(!shown(until, || clock.get(), || false, wait));
        assert_eq!(
            clock.get(),
            until,
            "given up on at the wait's end, no sooner"
        );
        assert_eq!(waits.get(), 12);

        let start = MonoTime::from_nanos(1_000);
        clock.set(start);
        waits.set(0);
        let asked = Cell::new(0u32);
        let is_shown = || {
            asked.set(asked.get() + 1);
            asked.get() == 3
        };
        assert!(shown(
            start.saturating_add(SHOW_WAIT),
            || clock.get(),
            is_shown,
            wait
        ));
        assert_eq!(waits.get(), 2, "the first yes ends the wait");
    }
}
