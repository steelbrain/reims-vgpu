//! Xlib, for what the windows on an X server do beside SDL: the library SDL opened
//! (`libX11.so.6`), opened again by its name, which answers the same library, its calls looked up
//! by name. Nothing of Xlib is linked. Where the library or a call is missing, there is no
//! [`Xlib`], and what stands on it does nothing.
//!
//! **Errors.** Xlib hands every X error of the process to one handler, whose own ends the process.
//! A window of another program can go at any moment, so a request that names one can fail and
//! is made under [`quietly`]. The handler that takes those errors is put in once and stays, and
//! hands every other one to the handler before it: one put in and taken out around each call would
//! take the errors of other threads, and could put back one of theirs.

use std::cell::Cell;
use std::ffi::{CStr, c_char, c_int, c_long, c_uchar, c_uint, c_ulong, c_void};
use std::sync::OnceLock;

use sdl3_sys::everything::{
    SDL_GetNumberProperty, SDL_GetPointerProperty, SDL_GetWindowProperties,
    SDL_PROP_WINDOW_X11_DISPLAY_POINTER, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, SDL_Window,
};

use super::x11_steps::SizeHints;

/// `XErrorHandler`.
type ErrorHandler = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;

/// The library SDL opened, by its name (the module doc); null where there is none.
fn library() -> *mut c_void {
    // SAFETY: a library's name; it stays loaded for the process, as SDL's own opening keeps it.
    unsafe { libc::dlopen(c"libX11.so.6".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) }
}

/// Call `name` of `library`.
pub(super) fn symbol(library: *mut c_void, name: &CStr) -> Option<*mut c_void> {
    if library.is_null() {
        return None;
    }
    // SAFETY: a live handle and a symbol's name.
    let call = unsafe { libc::dlsym(library, name.as_ptr()) };
    (!call.is_null()).then_some(call)
}

/// Declares [`Xlib`]: each call's field, its name in the library and its C type (`X11/Xlib.h`,
/// `X11/Xutil.h`).
macro_rules! calls {
    ($($field:ident = $name:literal, fn($($argument:ty),* $(,)?) $(-> $answer:ty)?;)*) => {
        /// Xlib's calls the windows make.
        pub(super) struct Xlib {
            $(pub(super) $field: unsafe extern "C" fn($($argument),*) $(-> $answer)?,)*
        }

        impl Xlib {
            /// The calls, each found in the library.
            fn found() -> Option<Xlib> {
                let library = library();
                Some(Xlib {
                    // SAFETY: the symbol is Xlib's call of that name, of the C type it is read as.
                    $($field: unsafe {
                        std::mem::transmute::<
                            *mut c_void,
                            unsafe extern "C" fn($($argument),*) $(-> $answer)?,
                        >(symbol(library, $name)?)
                    },)*
                })
            }
        }
    };
}

calls! {
    open_display = c"XOpenDisplay", fn(*const c_char) -> *mut c_void;
    close_display = c"XCloseDisplay", fn(*mut c_void) -> c_int;
    connection_number = c"XConnectionNumber", fn(*mut c_void) -> c_int;
    display_string = c"XDisplayString", fn(*mut c_void) -> *const c_char;
    default_root_window = c"XDefaultRootWindow", fn(*mut c_void) -> c_ulong;
    intern_atom = c"XInternAtom", fn(*mut c_void, *const c_char, c_int) -> c_ulong;
    change_property = c"XChangeProperty",
        fn(*mut c_void, c_ulong, c_ulong, c_ulong, c_int, c_int, *const c_uchar, c_int) -> c_int;
    get_window_property = c"XGetWindowProperty",
        fn(
            *mut c_void, c_ulong, c_ulong, c_long, c_long, c_int, c_ulong, *mut c_ulong, *mut c_int,
            *mut c_ulong, *mut c_ulong, *mut *mut c_uchar,
        ) -> c_int;
    free = c"XFree", fn(*mut c_void) -> c_int;
    send_event = c"XSendEvent", fn(*mut c_void, c_ulong, c_int, c_long, *mut XEvent) -> c_int;
    flush = c"XFlush", fn(*mut c_void) -> c_int;
    sync = c"XSync", fn(*mut c_void, c_int) -> c_int;
    select_input = c"XSelectInput", fn(*mut c_void, c_ulong, c_long) -> c_int;
    convert_selection = c"XConvertSelection",
        fn(*mut c_void, c_ulong, c_ulong, c_ulong, c_ulong, c_ulong) -> c_int;
    set_selection_owner = c"XSetSelectionOwner",
        fn(*mut c_void, c_ulong, c_ulong, c_ulong) -> c_int;
    get_selection_owner = c"XGetSelectionOwner", fn(*mut c_void, c_ulong) -> c_ulong;
    translate_coordinates = c"XTranslateCoordinates",
        fn(
            *mut c_void, c_ulong, c_ulong, c_int, c_int, *mut c_int, *mut c_int, *mut c_ulong,
        ) -> c_int;
    query_pointer = c"XQueryPointer",
        fn(
            *mut c_void, c_ulong, *mut c_ulong, *mut c_ulong, *mut c_int, *mut c_int, *mut c_int,
            *mut c_int, *mut c_uint,
        ) -> c_int;
    pending = c"XPending", fn(*mut c_void) -> c_int;
    next_event = c"XNextEvent", fn(*mut c_void, *mut XEvent) -> c_int;
    window_event = c"XWindowEvent", fn(*mut c_void, c_ulong, c_long, *mut XEvent) -> c_int;
    keysym_to_keycode = c"XKeysymToKeycode", fn(*mut c_void, c_ulong) -> c_uchar;
    query_keymap = c"XQueryKeymap", fn(*mut c_void, *mut [c_char; 32]) -> c_int;
    grab_pointer = c"XGrabPointer",
        fn(
            *mut c_void, c_ulong, c_int, c_uint, c_int, c_int, c_ulong, c_ulong, c_ulong,
        ) -> c_int;
    ungrab_pointer = c"XUngrabPointer", fn(*mut c_void, c_ulong) -> c_int;
    create_simple_window = c"XCreateSimpleWindow",
        fn(
            *mut c_void, c_ulong, c_int, c_int, c_uint, c_uint, c_uint, c_ulong, c_ulong,
        ) -> c_ulong;
    set_error_handler = c"XSetErrorHandler", fn(Option<ErrorHandler>) -> Option<ErrorHandler>;
    alloc_size_hints = c"XAllocSizeHints", fn() -> *mut SizeHints;
    get_normal_hints = c"XGetWMNormalHints",
        fn(*mut c_void, c_ulong, *mut SizeHints, *mut c_long) -> c_int;
    set_normal_hints = c"XSetWMNormalHints", fn(*mut c_void, c_ulong, *mut SizeHints);
}

/// The calls, looked up once: `None` where the library or a call is missing.
pub(super) fn xlib() -> Option<&'static Xlib> {
    static XLIB: OnceLock<Option<Xlib>> = OnceLock::new();
    XLIB.get_or_init(Xlib::found).as_ref()
}

/// An Xlib `XEvent`: a union of this size, whose every member starts with the event's type.
#[repr(C)]
pub(super) struct XEvent([c_long; 24]);

impl XEvent {
    /// An event for Xlib to fill.
    pub(super) fn zeroed() -> XEvent {
        XEvent([0; 24])
    }
}

thread_local! {
    /// The connection this thread takes no X error of now ([`quietly`]).
    static QUIET: Cell<*mut c_void> = const { Cell::new(std::ptr::null_mut()) };
}

/// The handler before [`on_error`].
static BEFORE: OnceLock<Option<ErrorHandler>> = OnceLock::new();

/// Takes the errors of this thread's quiet connection, and hands any other to the handler before.
unsafe extern "C" fn on_error(display: *mut c_void, error: *mut c_void) -> c_int {
    if QUIET
        .try_with(Cell::get)
        .is_ok_and(|quiet| quiet == display)
    {
        return 0;
    }
    match BEFORE.get() {
        // SAFETY: the handler Xlib had, handed what Xlib hands this one.
        Some(Some(before)) => unsafe { before(display, error) },
        _ => 0,
    }
}

/// Runs `call`, whose X errors on `display` are no one's (the module doc). A request's error
/// comes with the connection's later traffic: `call` ends with one that waits for the server
/// ([`Xlib::sync`]) where it made one that does not, but on a connection used under this alone.
pub(super) fn quietly<T>(xlib: &Xlib, display: *mut c_void, call: impl FnOnce() -> T) -> T {
    BEFORE.get_or_init(|| {
        // SAFETY: a handler that lives for the process.
        unsafe { (xlib.set_error_handler)(Some(on_error)) }
    });
    let before = QUIET.replace(display);
    let answer = call();
    QUIET.set(before);
    answer
}

/// The X server's connection and window of SDL's window `sdl`, where it is an X11 one.
///
/// # Safety
///
/// `sdl` is an open window of SDL's, on SDL's thread, which alone uses the connection.
pub(super) unsafe fn x11_window(sdl: *mut SDL_Window) -> Option<(*mut c_void, c_ulong)> {
    // SAFETY: SDL's window, on its thread; the two live while SDL's window does.
    let (display, window) = unsafe {
        let properties = SDL_GetWindowProperties(sdl);
        let display = SDL_PROP_WINDOW_X11_DISPLAY_POINTER;
        (
            SDL_GetPointerProperty(properties, display, std::ptr::null_mut()),
            SDL_GetNumberProperty(properties, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0),
        )
    };
    let window = c_ulong::try_from(window).ok()?;
    (!display.is_null() && window != 0).then_some((display, window))
}
