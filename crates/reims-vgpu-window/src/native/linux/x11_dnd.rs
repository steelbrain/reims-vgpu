//! Native X11 drag and drop (XDND) for guest windows.
//!
//! The drop target is the SDL window itself: [`install`] marks it `XdndAware`, [`event`] intercepts
//! the XDND client messages in SDL's X11 event hook before SDL sees them, and the dragged files'
//! `text/uri-list` is read from the source while the drag is still held, so the launcher gets the
//! same live enter/over/leave/drop events as from Windows' OLE target (`crate::host_drag`). The drag
//! source is a tiny X11 connection of its own ([`source`]), opened while a guest drag is taken over,
//! so its pointer grab and keyboard-state polling cannot disturb SDL's event queue.
//!
//! Xlib is the library SDL opened (`libX11.so.6`), opened again by its name and its calls looked up
//! by name; nothing of Xlib is linked. Where the library or a call is missing, no drag is taken and
//! no drop is accepted.

mod source;
mod target;

pub(crate) use source::{pass, wait};
pub(crate) use target::{event, install, remove};

use std::ffi::{CStr, c_char, c_int, c_long, c_uchar, c_uint, c_ulong, c_void};
use std::sync::OnceLock;

use sdl3_sys::everything::{
    SDL_GetNumberProperty, SDL_GetPointerProperty, SDL_GetWindowProperties,
    SDL_PROP_WINDOW_X11_DISPLAY_POINTER, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, SDL_Window,
};

/// `ClientMessage` (`X11/X.h`).
pub(super) const CLIENT_MESSAGE: c_int = 33;
/// `SelectionRequest` (`X11/X.h`).
pub(super) const SELECTION_REQUEST: c_int = 30;
/// `SelectionNotify` (`X11/X.h`).
pub(super) const SELECTION_NOTIFY: c_int = 31;

/// `PropModeReplace` (`X11/X.h`).
pub(super) const PROP_MODE_REPLACE: c_int = 0;
/// `AnyPropertyType` (`X11/X.h`).
pub(super) const ANY_PROPERTY_TYPE: c_ulong = 0;
/// `XA_ATOM` (`X11/Xatom.h`).
pub(super) const XA_ATOM: c_ulong = 4;
/// `CurrentTime` (`X11/X.h`).
pub(super) const CURRENT_TIME: c_ulong = 0;
/// `GrabModeAsync` (`X11/X.h`).
pub(super) const GRAB_MODE_ASYNC: c_int = 1;
/// `Button1Mask` (`X11/X.h`).
pub(super) const BUTTON1_MASK: c_uint = 1 << 8;
/// `ButtonPressMask` (`X11/X.h`).
pub(super) const BUTTON_PRESS_MASK: c_long = 1 << 2;
/// `ButtonReleaseMask` (`X11/X.h`).
pub(super) const BUTTON_RELEASE_MASK: c_long = 1 << 3;
/// `PointerMotionMask` (`X11/X.h`).
pub(super) const POINTER_MOTION_MASK: c_long = 1 << 6;
/// `XK_Escape` (`X11/keysymdef.h`).
const XK_ESCAPE: c_ulong = 0xff1b;

/// The XDND protocol version this window speaks.
pub(super) const XDND_VERSION: c_ulong = 5;

/// The low 32 bits of an X protocol word, which Xlib keeps in a `long`: XIDs, atoms and packed
/// coordinates all travel as 32-bit values there.
pub(super) fn word(value: c_long) -> u64 {
    (value as u64) & 0xffff_ffff
}

/// The largest `text/uri-list` property read, in 32-bit units (1 MiB).
const MAX_PROPERTY_LONGS: c_long = 262_144;

/// An Xlib `XEvent`, a union of this size (24 `long`s on a 64-bit host).
#[repr(C)]
pub(super) struct XEvent {
    pub(super) pad: [c_long; 24],
}

impl XEvent {
    /// A zeroed event buffer for `XNextEvent` and friends.
    pub(super) fn zeroed() -> XEvent {
        XEvent { pad: [0; 24] }
    }
}

/// An Xlib `XClientMessageEvent`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct XClientMessageEvent {
    pub(super) kind: c_int,
    pub(super) serial: c_ulong,
    pub(super) send_event: c_int,
    pub(super) display: *mut c_void,
    pub(super) window: c_ulong,
    pub(super) message_type: c_ulong,
    pub(super) format: c_int,
    pub(super) data: [c_long; 5],
}

impl XClientMessageEvent {
    /// A client message to `window` with `message_type` and five `long` data words.
    pub(super) fn new(
        window: c_ulong,
        message_type: c_ulong,
        display: *mut c_void,
        data: [c_long; 5],
    ) -> XClientMessageEvent {
        XClientMessageEvent {
            kind: CLIENT_MESSAGE,
            serial: 0,
            send_event: 1,
            display,
            window,
            message_type,
            format: 32,
            data,
        }
    }
}

/// An Xlib `XSelectionRequestEvent`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct XSelectionRequestEvent {
    pub(super) kind: c_int,
    pub(super) serial: c_ulong,
    pub(super) send_event: c_int,
    pub(super) display: *mut c_void,
    pub(super) owner: c_ulong,
    pub(super) requestor: c_ulong,
    pub(super) selection: c_ulong,
    pub(super) target: c_ulong,
    pub(super) property: c_ulong,
    pub(super) time: c_ulong,
}

/// An Xlib `XSelectionEvent` (the `SelectionNotify` event).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct XSelectionEvent {
    pub(super) kind: c_int,
    pub(super) serial: c_ulong,
    pub(super) send_event: c_int,
    pub(super) display: *mut c_void,
    pub(super) requestor: c_ulong,
    pub(super) selection: c_ulong,
    pub(super) target: c_ulong,
    pub(super) property: c_ulong,
    pub(super) time: c_ulong,
}

/// `XOpenDisplay`.
type OpenDisplay = unsafe extern "C" fn(*const c_char) -> *mut c_void;
/// `XCloseDisplay`.
type CloseDisplay = unsafe extern "C" fn(*mut c_void) -> c_int;
/// `XDefaultRootWindow`.
type DefaultRootWindow = unsafe extern "C" fn(*mut c_void) -> c_ulong;
/// `XInternAtom`.
type InternAtom = unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> c_ulong;
/// `XChangeProperty`.
type ChangeProperty = unsafe extern "C" fn(
    *mut c_void,
    c_ulong,
    c_ulong,
    c_ulong,
    c_int,
    c_int,
    *const u8,
    c_int,
) -> c_int;
/// `XGetWindowProperty`.
type GetWindowProperty = unsafe extern "C" fn(
    *mut c_void,
    c_ulong,
    c_ulong,
    c_long,
    c_long,
    c_int,
    c_ulong,
    *mut c_ulong,
    *mut c_int,
    *mut c_ulong,
    *mut c_ulong,
    *mut *mut u8,
) -> c_int;
/// `XDeleteProperty`.
type DeleteProperty = unsafe extern "C" fn(*mut c_void, c_ulong, c_ulong) -> c_int;
/// `XFree`.
type Free = unsafe extern "C" fn(*mut c_void) -> c_int;
/// `XSendEvent`.
type SendEvent = unsafe extern "C" fn(*mut c_void, c_ulong, c_int, c_long, *mut XEvent) -> c_int;
/// `XFlush`.
type Flush = unsafe extern "C" fn(*mut c_void) -> c_int;
/// `XSync`.
type Sync = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
/// `XConvertSelection`.
type ConvertSelection =
    unsafe extern "C" fn(*mut c_void, c_ulong, c_ulong, c_ulong, c_ulong, c_ulong) -> c_int;
/// `XSetSelectionOwner`.
type SetSelectionOwner = unsafe extern "C" fn(*mut c_void, c_ulong, c_ulong, c_ulong) -> c_int;
/// `XTranslateCoordinates`.
type TranslateCoordinates = unsafe extern "C" fn(
    *mut c_void,
    c_ulong,
    c_ulong,
    c_int,
    c_int,
    *mut c_int,
    *mut c_int,
    *mut c_ulong,
) -> c_int;
/// `XQueryPointer`.
type QueryPointer = unsafe extern "C" fn(
    *mut c_void,
    c_ulong,
    *mut c_ulong,
    *mut c_ulong,
    *mut c_int,
    *mut c_int,
    *mut c_int,
    *mut c_int,
    *mut c_uint,
) -> c_int;
/// `XPending`.
type Pending = unsafe extern "C" fn(*mut c_void) -> c_int;
/// `XNextEvent`.
type NextEvent = unsafe extern "C" fn(*mut c_void, *mut XEvent) -> c_int;
/// `XKeysymToKeycode`.
type KeysymToKeycode = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_uchar;
/// `XQueryKeymap`.
type QueryKeymap = unsafe extern "C" fn(*mut c_void, *mut [c_char; 32]) -> c_int;
/// `XGrabPointer`.
type GrabPointer = unsafe extern "C" fn(
    *mut c_void,
    c_ulong,
    c_int,
    c_uint,
    c_int,
    c_int,
    c_ulong,
    c_ulong,
    c_ulong,
) -> c_int;
/// `XUngrabPointer`.
type UngrabPointer = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int;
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
/// `XErrorHandler`.
type ErrorHandler = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
/// `XSetErrorHandler`.
type SetErrorHandler = unsafe extern "C" fn(Option<ErrorHandler>) -> Option<ErrorHandler>;

/// The Xlib calls this module makes.
pub(super) struct Xlib {
    pub(super) open_display: OpenDisplay,
    pub(super) close_display: CloseDisplay,
    pub(super) default_root_window: DefaultRootWindow,
    pub(super) intern_atom: InternAtom,
    pub(super) change_property: ChangeProperty,
    pub(super) get_window_property: GetWindowProperty,
    pub(super) delete_property: DeleteProperty,
    pub(super) free: Free,
    pub(super) send_event: SendEvent,
    pub(super) flush: Flush,
    pub(super) sync: Sync,
    pub(super) convert_selection: ConvertSelection,
    pub(super) set_selection_owner: SetSelectionOwner,
    pub(super) translate_coordinates: TranslateCoordinates,
    pub(super) query_pointer: QueryPointer,
    pub(super) pending: Pending,
    pub(super) next_event: NextEvent,
    pub(super) keysym_to_keycode: KeysymToKeycode,
    pub(super) query_keymap: QueryKeymap,
    pub(super) grab_pointer: GrabPointer,
    pub(super) ungrab_pointer: UngrabPointer,
    pub(super) create_simple_window: CreateSimpleWindow,
    pub(super) destroy_window: DestroyWindow,
    pub(super) set_error_handler: SetErrorHandler,
}

/// The calls, looked up once: `None` where the library or a call is missing.
pub(super) fn xlib() -> Option<&'static Xlib> {
    static XLIB: OnceLock<Option<Xlib>> = OnceLock::new();
    XLIB.get_or_init(|| {
        // SAFETY: libX11 is the library SDL opened; it stays loaded for the process.
        let lib =
            unsafe { libc::dlopen(c"libX11.so.6".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if lib.is_null() {
            return None;
        }
        let sym = |name: &CStr| {
            // SAFETY: a live handle and a NUL-terminated symbol name.
            let p = unsafe { libc::dlsym(lib, name.as_ptr()) };
            (!p.is_null()).then_some(p)
        };
        // SAFETY: each symbol is Xlib's call of that name, of the C signature declared above.
        unsafe {
            Some(Xlib {
                open_display: std::mem::transmute::<*mut c_void, OpenDisplay>(sym(
                    c"XOpenDisplay",
                )?),
                close_display: std::mem::transmute::<*mut c_void, CloseDisplay>(sym(
                    c"XCloseDisplay",
                )?),
                default_root_window: std::mem::transmute::<*mut c_void, DefaultRootWindow>(sym(
                    c"XDefaultRootWindow",
                )?),
                intern_atom: std::mem::transmute::<*mut c_void, InternAtom>(sym(c"XInternAtom")?),
                change_property: std::mem::transmute::<*mut c_void, ChangeProperty>(sym(
                    c"XChangeProperty",
                )?),
                get_window_property: std::mem::transmute::<*mut c_void, GetWindowProperty>(sym(
                    c"XGetWindowProperty",
                )?),
                delete_property: std::mem::transmute::<*mut c_void, DeleteProperty>(sym(
                    c"XDeleteProperty",
                )?),
                free: std::mem::transmute::<*mut c_void, Free>(sym(c"XFree")?),
                send_event: std::mem::transmute::<*mut c_void, SendEvent>(sym(c"XSendEvent")?),
                flush: std::mem::transmute::<*mut c_void, Flush>(sym(c"XFlush")?),
                sync: std::mem::transmute::<*mut c_void, Sync>(sym(c"XSync")?),
                convert_selection: std::mem::transmute::<*mut c_void, ConvertSelection>(sym(
                    c"XConvertSelection",
                )?),
                set_selection_owner: std::mem::transmute::<*mut c_void, SetSelectionOwner>(sym(
                    c"XSetSelectionOwner",
                )?),
                translate_coordinates: std::mem::transmute::<*mut c_void, TranslateCoordinates>(
                    sym(c"XTranslateCoordinates")?,
                ),
                query_pointer: std::mem::transmute::<*mut c_void, QueryPointer>(sym(
                    c"XQueryPointer",
                )?),
                pending: std::mem::transmute::<*mut c_void, Pending>(sym(c"XPending")?),
                next_event: std::mem::transmute::<*mut c_void, NextEvent>(sym(c"XNextEvent")?),
                keysym_to_keycode: std::mem::transmute::<*mut c_void, KeysymToKeycode>(sym(
                    c"XKeysymToKeycode",
                )?),
                query_keymap: std::mem::transmute::<*mut c_void, QueryKeymap>(sym(
                    c"XQueryKeymap",
                )?),
                grab_pointer: std::mem::transmute::<*mut c_void, GrabPointer>(sym(
                    c"XGrabPointer",
                )?),
                ungrab_pointer: std::mem::transmute::<*mut c_void, UngrabPointer>(sym(
                    c"XUngrabPointer",
                )?),
                create_simple_window: std::mem::transmute::<*mut c_void, CreateSimpleWindow>(sym(
                    c"XCreateSimpleWindow",
                )?),
                destroy_window: std::mem::transmute::<*mut c_void, DestroyWindow>(sym(
                    c"XDestroyWindow",
                )?),
                set_error_handler: std::mem::transmute::<*mut c_void, SetErrorHandler>(sym(
                    c"XSetErrorHandler",
                )?),
            })
        }
    })
    .as_ref()
}

/// The XDND atoms, interned once on the first display seen (atoms are the same on every
/// connection to that X server).
pub(super) struct Atoms {
    pub(super) dnd_aware: c_ulong,
    pub(super) dnd_enter: c_ulong,
    pub(super) dnd_position: c_ulong,
    pub(super) dnd_status: c_ulong,
    pub(super) dnd_leave: c_ulong,
    pub(super) dnd_drop: c_ulong,
    pub(super) dnd_finished: c_ulong,
    pub(super) dnd_selection: c_ulong,
    pub(super) dnd_action_copy: c_ulong,
    pub(super) dnd_type_list: c_ulong,
    pub(super) uri_list: c_ulong,
    pub(super) utf8_string: c_ulong,
    pub(super) targets: c_ulong,
    pub(super) data_property: c_ulong,
    pub(super) net_wm_pid: c_ulong,
}

pub(super) fn atoms(display: *mut c_void) -> Option<&'static Atoms> {
    static ATOMS: OnceLock<Option<Atoms>> = OnceLock::new();
    ATOMS
        .get_or_init(|| {
            let xlib = xlib()?;
            // SAFETY: the caller's display, on its thread, with NUL-terminated atom names.
            let atom = |name: &CStr| unsafe { (xlib.intern_atom)(display, name.as_ptr(), 0) };
            let atoms = Atoms {
                dnd_aware: atom(c"XdndAware"),
                dnd_enter: atom(c"XdndEnter"),
                dnd_position: atom(c"XdndPosition"),
                dnd_status: atom(c"XdndStatus"),
                dnd_leave: atom(c"XdndLeave"),
                dnd_drop: atom(c"XdndDrop"),
                dnd_finished: atom(c"XdndFinished"),
                dnd_selection: atom(c"XdndSelection"),
                dnd_action_copy: atom(c"XdndActionCopy"),
                dnd_type_list: atom(c"XdndTypeList"),
                uri_list: atom(c"text/uri-list"),
                utf8_string: atom(c"UTF8_STRING"),
                targets: atom(c"TARGETS"),
                data_property: atom(c"REIMS_VGPU_XDND_DATA"),
                net_wm_pid: atom(c"_NET_WM_PID"),
            };
            (atoms.dnd_aware != 0
                && atoms.dnd_enter != 0
                && atoms.dnd_position != 0
                && atoms.dnd_status != 0
                && atoms.dnd_leave != 0
                && atoms.dnd_drop != 0
                && atoms.dnd_finished != 0
                && atoms.dnd_selection != 0
                && atoms.dnd_action_copy != 0
                && atoms.dnd_type_list != 0
                && atoms.uri_list != 0
                && atoms.utf8_string != 0
                && atoms.targets != 0
                && atoms.data_property != 0
                && atoms.net_wm_pid != 0)
                .then_some(atoms)
        })
        .as_ref()
}

/// Takes X errors for answers, where Xlib's default handler ends the process.
unsafe extern "C" fn no_error(_display: *mut c_void, _error: *mut c_void) -> c_int {
    0
}

/// Runs `call` with Xlib's errors ignored and flushes them, restoring the previous handler.
///
/// # Safety
///
/// `display` is a live Xlib display on the thread that owns it, and `call` uses it on that thread.
pub(super) unsafe fn quietly<T>(xlib: &Xlib, display: *mut c_void, call: impl FnOnce() -> T) -> T {
    // SAFETY: the caller's live display and Xlib's process-wide handler setter.
    let before = unsafe { (xlib.set_error_handler)(Some(no_error)) };
    let result = call();
    // SAFETY: as above; XSync drains requests so errors reach the temporary handler.
    unsafe {
        (xlib.sync)(display, 0);
        (xlib.set_error_handler)(before);
    }
    result
}

/// The X11 display and window of SDL's window `sdl`, where it is an X11 window.
///
/// # Safety
///
/// `sdl` is an open SDL window on the UI thread.
pub(super) unsafe fn x11_window(sdl: *mut SDL_Window) -> Option<(*mut c_void, c_ulong)> {
    // SAFETY: SDL's window, open on this thread; its X11 properties live while it does.
    let (display, window) = unsafe {
        let properties = SDL_GetWindowProperties(sdl);
        (
            SDL_GetPointerProperty(
                properties,
                SDL_PROP_WINDOW_X11_DISPLAY_POINTER,
                std::ptr::null_mut(),
            ),
            SDL_GetNumberProperty(properties, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0),
        )
    };
    if display.is_null() {
        return None;
    }
    let window = c_ulong::try_from(window)
        .ok()
        .filter(|&window| window != 0)?;
    Some((display, window))
}

/// Reads a single `long` (format 32) property of `window`, if it is of `length` words or more and
/// format 32.
///
/// # Safety
///
/// `display` is a live Xlib display on this thread.
pub(super) unsafe fn property_long(
    xlib: &Xlib,
    display: *mut c_void,
    window: c_ulong,
    property: c_ulong,
) -> Option<c_long> {
    let mut actual_type = 0;
    let mut actual_format = 0;
    let mut nitems = 0;
    let mut bytes_after = 0;
    let mut data: *mut u8 = std::ptr::null_mut();
    // SAFETY: the caller's display and a valid window id; Xlib allocates `data`, freed below.
    let status = unsafe {
        quietly(xlib, display, || {
            (xlib.get_window_property)(
                display,
                window,
                property,
                0,
                1,
                0,
                ANY_PROPERTY_TYPE,
                &mut actual_type,
                &mut actual_format,
                &mut nitems,
                &mut bytes_after,
                &mut data,
            )
        })
    };
    let value = (status == 0 && actual_format == 32 && nitems >= 1 && !data.is_null()).then(|| {
        // SAFETY: format 32 returns an array of longs, at least one item.
        unsafe { *data.cast::<c_long>() }
    });
    if !data.is_null() {
        // SAFETY: Xlib's allocation returned by XGetWindowProperty.
        unsafe {
            (xlib.free)(data.cast());
        }
    }
    value
}

/// The largest property read size for URI lists.
pub(super) const PROPERTY_LONGS: c_long = MAX_PROPERTY_LONGS;

/// Sends a client message `event` to `window` with no event mask.
///
/// # Safety
///
/// `display` is a live Xlib display on this thread.
pub(super) unsafe fn send_client_message(
    xlib: &Xlib,
    display: *mut c_void,
    window: c_ulong,
    event: &mut XClientMessageEvent,
) {
    // SAFETY: an XClientMessageEvent is an XEvent union member; the display and window are live.
    unsafe {
        quietly(xlib, display, || {
            (xlib.send_event)(
                display,
                window,
                0,
                c_long::from(0),
                (event as *mut XClientMessageEvent).cast::<XEvent>(),
            );
            (xlib.flush)(display);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The event structures have Xlib's layout on a 64-bit host, with the padding its compiler
    /// gives.
    #[test]
    fn the_dnd_events_are_in_xlib_s_layout() {
        use std::mem::offset_of;
        assert_eq!(size_of::<XEvent>(), 192);
        assert_eq!(offset_of!(XClientMessageEvent, display), 24);
        assert_eq!(offset_of!(XClientMessageEvent, window), 32);
        assert_eq!(offset_of!(XClientMessageEvent, message_type), 40);
        assert_eq!(offset_of!(XClientMessageEvent, format), 48);
        assert_eq!(offset_of!(XClientMessageEvent, data), 56);
        assert_eq!(size_of::<XClientMessageEvent>(), 96);
        assert_eq!(offset_of!(XSelectionRequestEvent, display), 24);
        assert_eq!(offset_of!(XSelectionRequestEvent, owner), 32);
        assert_eq!(offset_of!(XSelectionRequestEvent, requestor), 40);
        assert_eq!(offset_of!(XSelectionRequestEvent, selection), 48);
        assert_eq!(offset_of!(XSelectionRequestEvent, target), 56);
        assert_eq!(offset_of!(XSelectionRequestEvent, property), 64);
        assert_eq!(offset_of!(XSelectionRequestEvent, time), 72);
        assert_eq!(size_of::<XSelectionRequestEvent>(), 80);
        assert_eq!(offset_of!(XSelectionEvent, requestor), 32);
        assert_eq!(offset_of!(XSelectionEvent, selection), 40);
        assert_eq!(offset_of!(XSelectionEvent, target), 48);
        assert_eq!(offset_of!(XSelectionEvent, property), 56);
        assert_eq!(offset_of!(XSelectionEvent, time), 64);
        assert_eq!(size_of::<XSelectionEvent>(), 72);
    }

    /// Xlib keeps 32-bit protocol words in `long`s, sign-extended or not: the low 32 bits are the
    /// value whatever the high ones hold.
    #[test]
    fn a_protocol_word_keeps_its_low_32_bits() {
        assert_eq!(word(0x1234_5678), 0x1234_5678);
        assert_eq!(word(0xffff_fffe_u32 as i32 as c_long), 0xffff_fffe);
        assert_eq!(word(0x0500_0000), 0x0500_0000);
        let message = XClientMessageEvent::new(7, 9, std::ptr::null_mut(), [1, 2, 3, 4, 5]);
        assert_eq!(
            (message.kind, message.send_event, message.format),
            (CLIENT_MESSAGE, 1, 32)
        );
        assert_eq!(message.data, [1, 2, 3, 4, 5]);
    }
}
