//! Files dragged into and out of the windows on an X server, by XDND, the protocol its programs
//! drag by (version 5, <https://freedesktop.org/wiki/Specifications/XDND/>).
//!
//! A window is a drop target ([`target`]) where a launcher names an endpoint
//! (`REIMS_VGPU_WINDOW_HOST_DRAG_URL`): the drag's messages come to SDL's window, and [`event`]
//! takes them in SDL's hook of X11's events, before SDL sees them. A drag out of the guest
//! ([`source`]) runs on a connection of its own to the X server, so that its events and its hold of
//! the pointer are apart from SDL's. With neither variable set nothing is asked of the X server.
//!
//! A person who uses the VM through XWayland gets what its compositor makes of XDND.

mod source;
mod target;
#[cfg(test)]
pub(super) mod tests;

use std::ffi::{CStr, c_int, c_long, c_ulong, c_void};

use super::xlib::{XEvent, Xlib};

pub(crate) use source::{pass, wait};
pub(crate) use target::{event, install, remove};

/// The events' types (`X11/X.h`).
const SELECTION_NOTIFY: c_int = 31;
const CLIENT_MESSAGE: c_int = 33;

/// `PropModeReplace` (`X11/X.h`).
const PROP_MODE_REPLACE: c_int = 0;
/// `AnyPropertyType` (`X11/X.h`).
const ANY_PROPERTY_TYPE: c_ulong = 0;
/// `XA_ATOM` (`X11/Xatom.h`).
const XA_ATOM: c_ulong = 4;

/// The version of XDND the windows speak.
const VERSION: u8 = 5;
/// The oldest version spoken with: the messages have been the same since.
const VERSION_MIN: u8 = 3;

/// Xlib's `XClientMessageEvent`, of five words.
#[repr(C)]
#[derive(Clone, Copy)]
struct ClientMessage {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    window: c_ulong,
    message: c_ulong,
    format: c_int,
    data: [c_long; 5],
}

impl ClientMessage {
    /// Word `at` of the message: an X server's window, atom, time or packed pair of 32 bits, which
    /// Xlib keeps in a long, its sign extended.
    fn word(&self, at: usize) -> c_ulong {
        self.data[at].cast_unsigned() & 0xffff_ffff
    }
}

/// Xlib's `XSelectionEvent`.
#[repr(C)]
struct SelectionNotify {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    requestor: c_ulong,
    selection: c_ulong,
    target: c_ulong,
    property: c_ulong,
    time: c_ulong,
}

/// The two 16-bit halves of a word, the high one first: a point or a size.
fn pair(word: c_ulong) -> (c_int, c_int) {
    let half = |bits: c_ulong| c_int::from((bits & 0xffff) as u16);
    (half(word >> 16), half(word))
}

/// Sends `to`, about `window`, the message `message` of `words`: the two are the same, but for a
/// target that has another window take its messages (`XdndProxy`).
///
/// # Safety
///
/// `display` is a live connection of this thread's.
unsafe fn send(
    xlib: &Xlib,
    display: *mut c_void,
    (to, window): (c_ulong, c_ulong),
    message: c_ulong,
    words: [c_ulong; 5],
) {
    let mut event = XEvent::zeroed();
    // SAFETY: a client message is a member of the union, and the connection is live.
    unsafe {
        (&raw mut event)
            .cast::<ClientMessage>()
            .write(ClientMessage {
                kind: CLIENT_MESSAGE,
                serial: 0,
                send_event: 1,
                display,
                window,
                message,
                format: 32,
                data: words.map(c_ulong::cast_signed),
            });
        (xlib.send_event)(display, to, 0, 0, &mut event);
    }
}

/// XDND's atoms, and those of what it carries.
#[derive(Clone, Copy)]
struct Atoms {
    aware: c_ulong,
    proxy: c_ulong,
    enter: c_ulong,
    position: c_ulong,
    status: c_ulong,
    leave: c_ulong,
    drop: c_ulong,
    finished: c_ulong,
    selection: c_ulong,
    copy: c_ulong,
    types: c_ulong,
    uri_list: c_ulong,
    targets: c_ulong,
    /// The property of a window its files are asked for in, and of a source its time.
    data: c_ulong,
}

impl Atoms {
    /// The atoms of `display`'s X server, each made where the server has none.
    ///
    /// # Safety
    ///
    /// `display` is a live connection of this thread's.
    unsafe fn of(xlib: &Xlib, display: *mut c_void) -> Atoms {
        // SAFETY: the caller's connection, and a name.
        let atom = |name: &CStr| unsafe { (xlib.intern_atom)(display, name.as_ptr(), 0) };
        Atoms {
            aware: atom(c"XdndAware"),
            proxy: atom(c"XdndProxy"),
            enter: atom(c"XdndEnter"),
            position: atom(c"XdndPosition"),
            status: atom(c"XdndStatus"),
            leave: atom(c"XdndLeave"),
            drop: atom(c"XdndDrop"),
            finished: atom(c"XdndFinished"),
            selection: atom(c"XdndSelection"),
            copy: atom(c"XdndActionCopy"),
            types: atom(c"XdndTypeList"),
            uri_list: atom(c"text/uri-list"),
            targets: atom(c"TARGETS"),
            data: atom(c"REIMS_VGPU_XDND_DATA"),
        }
    }
}

/// A window's property as it was read.
enum Property {
    /// Bytes.
    Bytes(Vec<u8>),
    /// Words of 32 bits: atoms, windows and numbers.
    Words(Vec<c_ulong>),
}

/// `window`'s property `name`, all of it, at most `longest` words of 32 bits, taken away once read
/// where `take`; `None` where there is none, or it is longer or of 16-bit items.
///
/// # Safety
///
/// `display` is a live connection of this thread's, whose errors are no one's
/// (`super::xlib::quietly`).
unsafe fn property(
    xlib: &Xlib,
    display: *mut c_void,
    window: c_ulong,
    name: c_ulong,
    longest: c_long,
    take: bool,
) -> Option<Property> {
    let (mut kind, mut format, mut items, mut left) = (0, 0, 0, 0);
    let mut data = std::ptr::null_mut();
    // SAFETY: the caller's connection; the data is Xlib's allocation, read and freed below.
    let status = unsafe {
        (xlib.get_window_property)(
            display,
            window,
            name,
            0,
            longest,
            c_int::from(take),
            ANY_PROPERTY_TYPE,
            &mut kind,
            &mut format,
            &mut items,
            &mut left,
            &mut data,
        )
    };
    if status != 0 || data.is_null() {
        return None;
    }
    let items = usize::try_from(items).unwrap_or(0);
    let read = match format {
        // SAFETY: Xlib gives as many bytes.
        8 => Some(Property::Bytes(unsafe {
            std::slice::from_raw_parts(data, items).to_vec()
        })),
        // SAFETY: Xlib gives as many longs, one for each 32 bits.
        32 => Some(Property::Words(unsafe {
            let words = std::slice::from_raw_parts(data.cast::<c_ulong>(), items);
            words.iter().map(|word| word & 0xffff_ffff).collect()
        })),
        _ => None,
    };
    // SAFETY: Xlib's allocation, read no more.
    unsafe { (xlib.free)(data.cast()) };
    read.filter(|_| left == 0)
}

/// The first word of `window`'s property `name`.
///
/// # Safety
///
/// As [`property`].
unsafe fn word_of(
    xlib: &Xlib,
    display: *mut c_void,
    window: c_ulong,
    name: c_ulong,
) -> Option<c_ulong> {
    // SAFETY: the caller's promise.
    match unsafe { property(xlib, display, window, name, 64, false) }? {
        Property::Words(words) => words.first().copied(),
        Property::Bytes(_) => None,
    }
}
