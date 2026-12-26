//! Where a touchpad's scrolling is in its gesture, on an X server with a driver that tells. The X
//! server's libinput driver posts each scroll of a device as an XInput2 motion whose scroll
//! valuators hold the distance scrolled so far, and one more as the fingers lift, with the
//! distances as they were: libinput ends every scroll of fingers so
//! (`LIBINPUT_EVENT_POINTER_SCROLL_FINGER`), and the driver posts it as it is and posts none for
//! a wheel (read from its code, `xf86libinput_handle_axis`). GTK 3 takes the same event for the
//! end of a scroll. SDL 3.4.22 takes a distance from each of these events and drops one of none.
//!
//! SDL's hook of X11's events (`super::super::sdl_thread::ui`) hands each to [`event`] ahead of
//! SDL, on the UI thread. A device is a touchpad where it has the driver's property for tapping,
//! which the driver gives those alone; asked of the server as each gesture begins, since a device
//! plugged in later can take an earlier one's number. A mouse, a pointing stick and a touchpad on
//! another driver scroll by distance alone, and so does every device through XWayland, which
//! shows them all as one of its own without the property.
//!
//! A driver that never sent the lift would leave the guest with fingers resting on the touchpad
//! for good. So until a device has sent one, its gesture ends after [`REST`] without a scroll; the
//! fingers' next scroll begins another. Once it has, fingers can rest for as long as they like.
//!
//! Xlib and its input extension are the libraries SDL opened, opened again by their names; nothing
//! of theirs is linked. Where one or a call is missing, nothing is known of fingers.

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_long, c_uchar, c_uint, c_ulong, c_void};
use std::sync::OnceLock;

use sdl3_sys::everything::SDL_GetTicksNS;

/// `GenericEvent` (`X11/X.h`).
const GENERIC_EVENT: c_int = 35;
/// `XI_Motion` (`X11/extensions/XI2.h`).
const XI_MOTION: c_int = 6;
/// The driver's scroll valuators, sideways and up and down (`xf86libinput_init_pointer`).
const SCROLLS: [usize; 2] = [2, 3];
/// The property the driver gives a device that can tap, a touchpad (`LIBINPUT_PROP_TAP`).
const TAPPING: &CStr = c"libinput Tapping Enabled";
/// How long a gesture lasts without a scroll on a device that has sent no lift yet, in ns.
const REST: u64 = 1_000_000_000;

/// Xlib's `XGenericEventCookie`, whose data SDL has fetched before its hook is called.
#[repr(C)]
struct Cookie {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    extension: c_int,
    evtype: c_int,
    cookie: c_uint,
    data: *mut c_void,
}

/// `XIButtonState`: a bit each for the buttons down.
#[repr(C)]
struct Buttons {
    mask_len: c_int,
    mask: *const c_uchar,
}

/// `XIValuatorState`: a bit each for the valuators the event has, and their values in order.
#[repr(C)]
struct Valuators {
    mask_len: c_int,
    mask: *const c_uchar,
    values: *const f64,
}

/// `XIDeviceEvent`, as far as its valuators.
#[repr(C)]
struct DeviceEvent {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    extension: c_int,
    evtype: c_int,
    time: c_ulong,
    device: c_int,
    source: c_int,
    detail: c_int,
    root: c_ulong,
    event: c_ulong,
    child: c_ulong,
    root_x: f64,
    root_y: f64,
    event_x: f64,
    event_y: f64,
    flags: c_int,
    buttons: Buttons,
    valuators: Valuators,
}

impl Valuators {
    /// The value of valuator `number`, where the event has it.
    ///
    /// # Safety
    ///
    /// The valuators are a live event's: `mask_len` bytes of mask, and a value for each bit set.
    unsafe fn value(&self, number: usize) -> Option<f64> {
        let bytes = usize::try_from(self.mask_len).unwrap_or(0);
        if number / 8 >= bytes || self.mask.is_null() || self.values.is_null() {
            return None;
        }
        // SAFETY: the byte is within the mask's length.
        let set = |bit: usize| unsafe { *self.mask.add(bit / 8) } & (1 << (bit % 8)) != 0;
        // SAFETY: the values are those of the bits set, in order, and this bit is.
        set(number)
            .then(|| unsafe { *self.values.add((0..number).filter(|&bit| set(bit)).count()) })
    }
}

/// What the scroll valuators say of a touchpad's fingers.
#[derive(Debug, Default)]
struct Fingers {
    /// The device that scrolled last, and the distances it was at, sideways and up and down.
    device: c_int,
    at: [Option<f64>; 2],
    /// When its fingers scrolled last, on SDL's clock in ns, where they are in a gesture.
    scrolling: Option<u64>,
    /// Whether it has sent a lift.
    tells: bool,
    /// Whether the last scroll was a touchpad's fingers'.
    last: bool,
    /// Whether they lifted since it was last asked.
    lifted: bool,
}

impl Fingers {
    /// `device` posted a motion at `now` with these distances of its scroll valuators, each where
    /// the event has it; `touchpad` asks whether it is one.
    fn motion(
        &mut self,
        now: u64,
        device: c_int,
        to: [Option<f64>; 2],
        touchpad: impl FnOnce() -> bool,
    ) {
        if to == [None, None] {
            return;
        }
        if device != self.device {
            // Another device's distances say nothing of this one's, and it ends a gesture.
            *self = Fingers {
                device,
                lifted: self.lifted || self.scrolling.is_some(),
                ..Fingers::default()
            };
        }
        let mut moved = false;
        for (at, to) in self.at.iter_mut().zip(to) {
            if to.is_some() && *at != to {
                *at = to;
                moved = true;
            }
        }
        if moved {
            self.last = self.scrolling.is_some() || touchpad();
            if self.last {
                self.scrolling = Some(now);
                self.lifted = false;
            }
        } else if self.scrolling.take().is_some() {
            self.tells = true;
            self.lifted = true;
        }
    }

    /// Whether the fingers lifted since it was last asked, or are taken to have by `now`, having
    /// scrolled nothing for [`REST`] on a device that has sent no lift.
    fn take_lifted(&mut self, now: u64) -> bool {
        if !self.tells
            && self
                .scrolling
                .is_some_and(|then| now.saturating_sub(then) >= REST)
        {
            self.scrolling = None;
            self.lifted = true;
        }
        std::mem::take(&mut self.lifted)
    }
}

thread_local! {
    /// The UI thread's.
    static FINGERS: RefCell<Fingers> = RefCell::new(Fingers::default());
}

/// `XQueryExtension`.
type QueryExtension =
    unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_int, *mut c_int, *mut c_int) -> c_int;
/// `XInternAtom`.
type InternAtom = unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> c_ulong;
/// `XErrorHandler`.
type ErrorHandler = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
/// `XSetErrorHandler`.
type SetErrorHandler = unsafe extern "C" fn(Option<ErrorHandler>) -> Option<ErrorHandler>;
/// `XFree`.
type Free = unsafe extern "C" fn(*mut c_void) -> c_int;
/// `XIGetProperty`.
type GetProperty = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_ulong,
    c_long,
    c_long,
    c_int,
    c_ulong,
    *mut c_ulong,
    *mut c_int,
    *mut c_ulong,
    *mut c_ulong,
    *mut *mut c_uchar,
) -> c_int;

/// The calls this makes.
struct Calls {
    query_extension: QueryExtension,
    intern_atom: InternAtom,
    set_error_handler: SetErrorHandler,
    free: Free,
    get_property: GetProperty,
}

/// The calls, looked up once: `None` where a library or a call is missing.
fn calls() -> Option<&'static Calls> {
    static CALLS: OnceLock<Option<Calls>> = OnceLock::new();
    CALLS
        .get_or_init(|| {
            let open = |name: &CStr| {
                // SAFETY: a library SDL opened for X11, opened again by its name; it stays loaded
                // for the process, as SDL's own opening keeps it.
                let lib = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                (!lib.is_null()).then_some(lib)
            };
            let sym = |lib: *mut c_void, name: &CStr| {
                // SAFETY: a live handle and a symbol name.
                let p = unsafe { libc::dlsym(lib, name.as_ptr()) };
                (!p.is_null()).then_some(p)
            };
            let (x11, xi) = (open(c"libX11.so.6")?, open(c"libXi.so.6")?);
            // SAFETY: each symbol is the library's call of that name, of the C type it is read as
            // here (`X11/Xlib.h`, `X11/extensions/XInput2.h`).
            unsafe {
                Some(Calls {
                    query_extension: std::mem::transmute::<*mut c_void, QueryExtension>(sym(
                        x11,
                        c"XQueryExtension",
                    )?),
                    intern_atom: std::mem::transmute::<*mut c_void, InternAtom>(sym(
                        x11,
                        c"XInternAtom",
                    )?),
                    set_error_handler: std::mem::transmute::<*mut c_void, SetErrorHandler>(sym(
                        x11,
                        c"XSetErrorHandler",
                    )?),
                    free: std::mem::transmute::<*mut c_void, Free>(sym(x11, c"XFree")?),
                    get_property: std::mem::transmute::<*mut c_void, GetProperty>(sym(
                        xi,
                        c"XIGetProperty",
                    )?),
                })
            }
        })
        .as_ref()
}

/// The input extension's major opcode on SDL's `display`, which its events carry: asked once.
///
/// # Safety
///
/// `display` is SDL's, on its thread.
unsafe fn input_extension(calls: &Calls, display: *mut c_void) -> Option<c_int> {
    static OPCODE: OnceLock<Option<c_int>> = OnceLock::new();
    *OPCODE.get_or_init(|| {
        let (mut opcode, mut event, mut error) = (0, 0, 0);
        let name = c"XInputExtension".as_ptr();
        // SAFETY: the caller's display, a name, and three integers to write.
        let has =
            unsafe { (calls.query_extension)(display, name, &mut opcode, &mut event, &mut error) };
        (has != 0).then_some(opcode)
    })
}

/// Takes an X error for an answer, where Xlib's own handler ends the process.
unsafe extern "C" fn no_error(_display: *mut c_void, _error: *mut c_void) -> c_int {
    0
}

/// Whether `device` is a touchpad: it has the driver's property for tapping (the module doc). A
/// device unplugged since is none.
///
/// # Safety
///
/// `display` is SDL's, on its thread.
unsafe fn is_touchpad(calls: &Calls, display: *mut c_void, device: c_int) -> bool {
    let (mut kind, mut format, mut items, mut left) = (0, 0, 0, 0);
    let mut data = std::ptr::null_mut();
    // SAFETY: the caller's display; the property's data is Xlib's allocation, freed here, unread.
    // The call waits for the server's answer, so its error comes within it.
    unsafe {
        // The atom is not made: a server where no driver has made it has no such device.
        let atom = (calls.intern_atom)(display, TAPPING.as_ptr(), 1);
        if atom == 0 {
            return false;
        }
        let before = (calls.set_error_handler)(Some(no_error));
        (calls.get_property)(
            display,
            device,
            atom,
            0,
            1,
            0,
            0,
            &mut kind,
            &mut format,
            &mut items,
            &mut left,
            &mut data,
        );
        (calls.set_error_handler)(before);
        if !data.is_null() {
            (calls.free)(data.cast());
        }
    }
    kind != 0
}

/// SDL's clock, in ns.
fn now() -> u64 {
    // SAFETY: SDL's clock, read on any thread.
    unsafe { SDL_GetTicksNS() }
}

/// An X11 event on its way to SDL.
///
/// # Safety
///
/// `event` is an Xlib `XEvent` SDL's hook got, with its data where it is a generic one's, on the
/// UI thread.
pub(crate) unsafe fn event(event: *const c_void) {
    // SAFETY: every member of the union starts with the event's type.
    if unsafe { *event.cast::<c_int>() } != GENERIC_EVENT {
        return;
    }
    // SAFETY: a generic event's member of the union.
    let cookie = unsafe { &*event.cast::<Cookie>() };
    if cookie.evtype != XI_MOTION || cookie.data.is_null() {
        return;
    }
    let Some(calls) = calls() else {
        return;
    };
    // SAFETY: the event's display is SDL's, whose thread this is.
    if unsafe { input_extension(calls, cookie.display) } != Some(cookie.extension) {
        return;
    }
    // SAFETY: the input extension's motion has this data.
    let motion = unsafe { &*cookie.data.cast::<DeviceEvent>() };
    // Each comes twice, as the device's own and as the pointer's it moves.
    if motion.device != motion.source {
        return;
    }
    // SAFETY: the live event's valuators.
    let to = SCROLLS.map(|number| unsafe { motion.valuators.value(number) });
    let now = now();
    FINGERS.with_borrow_mut(|fingers| {
        fingers.motion(now, motion.device, to, || {
            // SAFETY: as above.
            unsafe { is_touchpad(calls, cookie.display, motion.device) }
        });
    });
}

/// Whether the last scroll was a touchpad's fingers'.
pub(crate) fn scrolled() -> bool {
    FINGERS.with_borrow(|fingers| fingers.last)
}

/// Whether the fingers lifted since it was last asked.
pub(crate) fn lifted() -> bool {
    FINGERS.with_borrow_mut(|fingers| fingers.take_lifted(now()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scroll up and down to `y`, of device `device`, a touchpad or not.
    fn scroll(fingers: &mut Fingers, device: c_int, y: f64, touchpad: bool) {
        fingers.motion(0, device, [None, Some(y)], || touchpad);
    }

    /// Whether the fingers lifted, asked as the event came.
    fn lifted(fingers: &mut Fingers) -> bool {
        fingers.take_lifted(0)
    }

    /// The structures have Xlib's layout on a 64-bit host, with the padding its compiler gives.
    #[test]
    fn the_events_are_in_xlib_s_layout() {
        use std::mem::offset_of;
        assert_eq!(offset_of!(Cookie, extension), 32);
        assert_eq!(offset_of!(Cookie, evtype), 36);
        assert_eq!(offset_of!(Cookie, data), 48);
        assert_eq!(size_of::<Cookie>(), 56);
        assert_eq!(offset_of!(DeviceEvent, time), 40);
        assert_eq!(offset_of!(DeviceEvent, device), 48);
        assert_eq!(offset_of!(DeviceEvent, source), 52);
        assert_eq!(offset_of!(DeviceEvent, root), 64);
        assert_eq!(offset_of!(DeviceEvent, root_x), 88);
        assert_eq!(offset_of!(DeviceEvent, flags), 120);
        assert_eq!(offset_of!(DeviceEvent, buttons), 128);
        assert_eq!(offset_of!(DeviceEvent, valuators), 144);
        assert_eq!(offset_of!(Valuators, values), 16);
    }

    /// A valuator's value is the one its bit's place among the bits set gives; one the event
    /// lacks, or past its mask, has none.
    #[test]
    fn a_valuator_s_value_is_at_its_place_among_those_the_event_has() {
        let (mask, values) = ([0b1001_u8], [7.0, 120.5]);
        let valuators = Valuators {
            mask_len: 1,
            mask: mask.as_ptr(),
            values: values.as_ptr(),
        };
        // SAFETY: a mask of a byte with two bits set, and two values.
        let value = |number| unsafe { valuators.value(number) };
        assert_eq!(value(0), Some(7.0));
        assert_eq!(value(3), Some(120.5));
        assert_eq!(value(2), None);
        assert_eq!(value(8), None);
    }

    /// The fingers scroll while the distance changes and have lifted at the event that leaves it
    /// as it was, once; motion of the pointer says nothing.
    #[test]
    fn an_event_of_no_distance_is_the_fingers_lift() {
        let mut fingers = Fingers::default();
        scroll(&mut fingers, 12, 10.0, true);
        scroll(&mut fingers, 12, 25.0, true);
        fingers.motion(0, 12, [None, None], || unreachable!());
        assert!(fingers.last && !lifted(&mut fingers));
        scroll(&mut fingers, 12, 25.0, true);
        assert!(lifted(&mut fingers));
        scroll(&mut fingers, 12, 25.0, true);
        assert!(!lifted(&mut fingers));
        // The next gesture's first scroll goes on from where the last one stopped.
        scroll(&mut fingers, 12, 24.0, true);
        assert!(fingers.scrolling.is_some() && !lifted(&mut fingers));
    }

    /// Fingers that scroll one way and rest the other have not lifted.
    #[test]
    fn a_scroll_one_way_is_no_lift_of_the_other() {
        let mut fingers = Fingers::default();
        let mut to = |x, y| {
            fingers.motion(0, 12, [Some(x), Some(y)], || true);
            lifted(&mut fingers)
        };
        assert!(!to(1.0, 1.0) && !to(1.0, 2.0));
        assert!(to(1.0, 2.0));
    }

    /// A device that is no touchpad scrolls with no fingers and never lifts any, and it ends the
    /// gesture of the touchpad it follows.
    #[test]
    fn a_wheel_has_no_fingers_and_ends_a_touchpad_s_gesture() {
        let mut fingers = Fingers::default();
        scroll(&mut fingers, 9, 120.0, false);
        scroll(&mut fingers, 9, 120.0, false);
        assert!(!fingers.last && !lifted(&mut fingers));
        scroll(&mut fingers, 12, 5.0, true);
        assert!(fingers.last);
        scroll(&mut fingers, 9, 240.0, false);
        assert!(!fingers.last && lifted(&mut fingers));
    }

    /// Fingers back before it was asked have not lifted: the scrolling goes on. Whether the device
    /// is a touchpad is asked once a gesture.
    #[test]
    fn fingers_that_scroll_again_have_not_lifted() {
        let mut fingers = Fingers::default();
        let mut asked = 0;
        for y in [1.0, 2.0, 2.0, 3.0, 4.0] {
            fingers.motion(0, 12, [None, Some(y)], || {
                asked += 1;
                true
            });
        }
        assert!(fingers.last && !lifted(&mut fingers));
        assert_eq!(asked, 2);
    }

    /// A device that has sent no lift has its gesture ended by a second without a scroll, and the
    /// next scroll is a gesture's again; one that has sent one lets the fingers rest.
    #[test]
    fn a_gesture_whose_lift_never_comes_ends_by_itself() {
        let mut fingers = Fingers::default();
        let start = 5 * REST;
        let rest = |fingers: &mut Fingers, y, after| {
            fingers.motion(start, 12, [None, Some(y)], || true);
            fingers.take_lifted(start + after)
        };
        assert!(!rest(&mut fingers, 1.0, REST - 1));
        assert!(rest(&mut fingers, 2.0, REST));
        assert!(!fingers.take_lifted(start + REST * 9), "once");
        assert!(!rest(&mut fingers, 3.0, 0));
        assert!(fingers.last);
        assert!(rest(&mut fingers, 3.0, 0), "its first lift");
        assert!(!rest(&mut fingers, 4.0, 60 * REST));
    }

    /// The hook's event, laid out as Xlib's, is read no further than its type where it is no
    /// generic one, or no input motion.
    #[test]
    fn an_event_of_another_kind_is_passed_over() {
        let mut event = [0u64; 24];
        for (kind, evtype) in [
            (4, 0),
            (GENERIC_EVENT, XI_MOTION - 1),
            (GENERIC_EVENT, XI_MOTION),
        ] {
            let cookie = event.as_mut_ptr().cast::<Cookie>();
            // SAFETY: the buffer is an `XEvent`'s size and aligned as one; its data is null.
            unsafe {
                (*cookie).kind = kind;
                (*cookie).evtype = evtype;
                super::event(event.as_ptr().cast());
            }
        }
        assert!(!scrolled() && !super::lifted());
    }
}
