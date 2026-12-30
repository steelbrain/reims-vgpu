//! The window system SDL's windows open through on Linux ([`window_system`], the choice of
//! `crate::winsys`): before SDL's video starts, the GPU of the first window's sink is asked whether
//! it presents to a window of the session's Wayland compositor, and where it does not, to one of
//! its X server ([`answers`]), once, as SDL's video starts. Each question is asked of a window
//! made for it, over a connection of this module's own, and both are destroyed after it, whatever
//! the answer: on Wayland a `wl_surface` given no role, which the compositor never shows, and on
//! X11 an unmapped window on the default screen's root, of its default visual, the one SDL's
//! window takes. The sink makes a Vulkan surface of the window and asks what its swapchain asks of
//! a window's surface ([`FrameSink::presents_to`]). Where it does not present to the Wayland
//! window, the GPU the compositor composites on is read from that window's dma-buf feedback
//! (`feedback.rs`) for the host's no-window lines (`crate::told`), which name it as the GPU the
//! desktop is drawn on. libwayland-client and libX11 are the libraries SDL opens, opened here by
//! their names and their calls and interface tables looked up by name, so nothing is linked; a
//! library or a call missing, a connection refused, or a compositor that lists no `wl_compositor`
//! is a window system the session does not have.
//!
//! Where the session hands its Wayland connection over in `WAYLAND_SOCKET`, which a client can
//! take once, nothing is asked and SDL picks: a connection of this module's would take it from
//! SDL.

use std::ffi::{CStr, c_char, c_int, c_uint, c_ulong, c_void};
use std::sync::OnceLock;

use reims_vgpu_vulkan::swapchain::{PresentsTo, WindowSystem};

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
        "the windows' GPU presents to a window of the Wayland compositor{}: {}; of the X server: \
         {}; the windows open through {}",
        if asked.title_bars || asked.wayland.is_none() {
            ""
        } else {
            ", which draws no title bars"
        },
        said(asked.wayland.as_ref(), "no compositor", true),
        if asks_x11(asked.answers().wayland) {
            said(asked.x11.as_ref(), "no X server", false)
        } else {
            "not asked".to_owned()
        },
        match choice {
            Choice::Sdls => "SDL's own pick",
            Choice::Wayland => "Wayland",
            Choice::X11 => "X11",
            Choice::Neither => "neither, so no window opens",
            Choice::NoWindowSystem => "none, as there is no window system, so no window opens",
        }
    );
    choice
}

/// An answer as the log says it: `yes`, and how where `how` is asked for, `no (why)`, or `absent`
/// where the session has no such window system.
fn said(answer: Option<&Result<PresentsTo, String>>, absent: &str, how: bool) -> String {
    match answer {
        Some(Ok(PresentsTo { newest: true })) if how => "yes, the newest frame".to_owned(),
        Some(Ok(_)) if how => "yes, each frame in turn".to_owned(),
        Some(Ok(_)) => "yes".to_owned(),
        Some(Err(why)) => format!("no ({why})"),
        None => absent.to_owned(),
    }
}

/// What the GPU answered of each window system's window: why not where it does not present to
/// it; `None` for one the session does not have, or was not asked about.
struct Asked {
    /// The Wayland compositor's window.
    wayland: Option<Result<PresentsTo, String>>,
    /// Whether the compositor draws its windows' title bars ([`Answers::title_bars`]).
    title_bars: bool,
    /// The X server's window, asked only where the GPU does not present to the compositor's.
    x11: Option<Result<PresentsTo, String>>,
}

impl Asked {
    /// The answers, as the choice takes them.
    fn answers(&self) -> Answers {
        Answers {
            wayland: self.wayland.as_ref().map(Result::is_ok),
            title_bars: self.title_bars,
            newest: matches!(self.wayland, Some(Ok(PresentsTo { newest: true }))),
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
        answer.unwrap_or(Ok(PresentsTo { newest: false }))
    };
    // Each connection and window is live, and this thread's own, during its question.
    let mut title_bars = false;
    let wayland = with_wayland(|display, surface, draws| {
        title_bars = draws;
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
    } else {
        None
    };
    asked.then_some(Asked {
        wayland,
        title_bars,
        x11,
    })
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
/// `XDestroyWindow`.
type DestroyWindow = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int;
/// `XCloseDisplay`.
type CloseDisplay = unsafe extern "C" fn(*mut c_void) -> c_int;

/// libX11's calls this module makes.
#[derive(Clone, Copy)]
struct Xlib {
    open_display: OpenDisplay,
    default_screen: DefaultScreen,
    root_window: RootWindow,
    create_simple_window: CreateSimpleWindow,
    destroy_window: DestroyWindow,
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
                close_display: lib.call(c"XCloseDisplay")?,
            })
        }
    })
}

/// `ask` with a connection to the session's Wayland compositor (`WAYLAND_DISPLAY`'s) and a
/// `wl_surface` of it ([`with_surface`]), made for it and destroyed after, whatever it answers, and
/// whether the compositor draws title bars: `None` where there is no compositor to connect to, or
/// no surface is made.
fn with_wayland<T>(ask: impl FnOnce(*mut c_void, *mut c_void, bool) -> T) -> Option<T> {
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

/// What the compositor lists that the question looks for.
#[derive(Clone, Copy, Default)]
struct Listed {
    /// `wl_compositor`'s name and version.
    compositor: Option<(u32, u32)>,
    /// xdg-decoration, by which a compositor that draws title bars says so, and SDL asks for one.
    decoration: bool,
}

/// A global listed: what [`Listed`] looks for is kept.
unsafe extern "C" fn global(
    data: *mut c_void,
    _registry: *mut c_void,
    name: u32,
    interface: *const c_char,
    version: u32,
) {
    // SAFETY: `data` is the `Listed` the listener was added with, which outlives the registry;
    // `interface` is the event's string.
    let (listed, interface) = unsafe { (&mut *data.cast::<Listed>(), CStr::from_ptr(interface)) };
    if interface == c"wl_compositor" {
        listed.compositor = Some((name, version));
    } else if interface == c"zxdg_decoration_manager_v1" {
        listed.decoration = true;
    }
}

static REGISTRY_LISTENER: RegistryListener = RegistryListener {
    global,
    global_remove,
};

/// `ask` with `display`, a `wl_surface` of it, given no role, and whether the compositor draws
/// title bars: the registry, `wl_compositor` bound, the surface made, and each destroyed after the
/// question, whatever it answers, and on every path that made it. `None` where the round trip
/// fails, the compositor lists no `wl_compositor`, or a request makes no proxy.
///
/// # Safety
///
/// `display` is a live connection of the caller's own, which no other thread uses during the call.
unsafe fn with_surface<T>(
    calls: &Wayland,
    display: *mut c_void,
    ask: impl FnOnce(*mut c_void, *mut c_void, bool) -> T,
) -> Option<T> {
    // The registry listener's data: it outlives the registry, destroyed before this returns.
    let mut listed = Listed::default();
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
            .then_some(listed.compositor)
            .flatten()
    };
    let ask = |display, surface| ask(display, surface, listed.decoration);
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
/// on its default screen's root, of the root's visual, its default one: each made for it and
/// destroyed after, whatever it answers; `None` where there is no server to connect to.
fn with_xlib<T>(ask: impl FnOnce(*mut c_void, c_ulong) -> T) -> Option<T> {
    let calls = xlib_calls()?;
    // SAFETY: libX11's call; NULL connects to the session's server.
    let display = unsafe { (calls.open_display)(std::ptr::null()) };
    if display.is_null() {
        return None;
    }
    // SAFETY: the live connection made above, and the screen and root window it names; the
    // window is 1 x 1 pixels, with no border, never mapped.
    let window = unsafe {
        let screen = (calls.default_screen)(display);
        let root = (calls.root_window)(display, screen);
        (calls.create_simple_window)(display, root, 0, 0, 1, 1, 0, 0, 0)
    };
    let answer = (window != 0).then(|| {
        let answer = ask(display, window);
        // SAFETY: the window made above, nothing made of it left: the question destroyed the
        // Vulkan surface it made of it.
        unsafe { (calls.destroy_window)(display, window) };
        answer
    });
    // SAFETY: the connection made above, used by no one else.
    unsafe { (calls.close_display)(display) };
    answer
}
