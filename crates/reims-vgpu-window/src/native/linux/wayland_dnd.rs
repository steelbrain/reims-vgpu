//! Native Wayland drag and drop (wl_data_device) for guest windows.
//!
//! The native Wayland counterpart of [`super::x11_dnd`]: the window is a drop target of the
//! compositor's drag-and-drop protocol for files dragged from the host's file manager onto it, and
//! a drag source for files dragged out of the guest past an edge of its desktop. It uses
//! libwayland-client, which SDL opened, through calls and the core protocol's interfaces looked up
//! by name; no protocol binding is linked.
//!
//! The window's data device, seat and pointer live on an event queue of this module's own on SDL's
//! display, as the dma-buf feedback does (`super::feedback`): SDL's thread reads the connection,
//! and this module dispatches its queue without waiting in each UI pass (`pass`), so SDL's own
//! queue sees none of its events. A data device per seat is created by SDL too (to accept its own
//! drops when its drop events are enabled); the compositor gives each client's data devices their
//! own offers. Which of the two a drag comes to is the compositor's choice (read from their code):
//! - every data device of the client: wlroots, and KWin since Plasma 6.7. What the client says last
//!   counts there, and that is this module, as SDL answers a drag's enter alone. SDL's own drop
//!   events are on, as SDL would otherwise end the source as cancelled when it lets its offer of a
//!   drop go;
//! - one of them: on Mutter the one made here, but SDL's where a window of the client had the
//!   keyboard as this one was made, and on KWin before Plasma 6.7 the client's first, SDL's. A drag
//!   that comes to SDL's alone is told to the launcher as it drops (`sdls`).
//!
//! While a drag-out of the guest runs, SDL's drop events are turned off so a drop back onto the
//! VM's own window is refused rather than looped back in.
//!
//! Like X11's XDND target, the drop target reads `text/uri-list` at enter (Wayland lets an offer
//! be received before the drop) over a pipe, without blocking the UI thread, and reports live
//! enter/over/leave/drop events through [`crate::host_drag`]. The drag source offers
//! `text/uri-list` and copies the staged files when a target asks, with a pointer press serial
//! captured from the seat's pointer; its events drive the launcher's exchange
//! (`crate::drag_out`) asynchronously across UI passes.

mod sdls;
mod source;

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::io::ErrorKind;
use std::os::fd::RawFd;
use std::sync::OnceLock;
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::{Clock as _, MonoTime};
use reims_vgpu_vulkan::os::OsClock;
use sdl3_sys::everything::SDL_Window;

use super::feedback::{
    Argument, BIND, Client, Interface, MARSHAL_DESTROY, client, library, own_registry, wayland_of,
};
use crate::drag_uri;
use crate::env::{HostDragToken, settings};
use crate::host_drag::{
    DragPhase, DropSessions, HostDragEvent, HostDragUrl, offered, parse_host_drag_url, post,
};
use crate::sdl::shell;

pub(crate) use sdls::event;

/// The MIME type file managers offer dragged files in.
const URI_LIST: &CStr = c"text/uri-list";
/// The MIME type's bytes, for comparing offers.
const URI_LIST_BYTES: &[u8] = b"text/uri-list";
/// The most host files one drag through the window may carry.
const PATHS_MAX: usize = 64;
/// The largest `text/uri-list` payload read, in bytes.
const URI_LIST_MAX: usize = 1 << 20;
/// The most a host drag's over event is reported to the launcher, in ms.
const OVER_MS: u64 = 40;
/// How long a source has to give its list of files once they are dropped.
const LIST_WAIT: Duration = Duration::from_secs(5);

/// `wl_data_device_manager`'s requests this module makes.
const CREATE_DATA_SOURCE: u32 = 0;
const GET_DATA_DEVICE: u32 = 1;
/// `wl_data_device`'s requests this module makes.
const START_DRAG: u32 = 0;
/// `wl_data_source`'s requests this module makes.
const SOURCE_OFFER: u32 = 0;
const SOURCE_DESTROY: u32 = 1;
const SOURCE_SET_ACTIONS: u32 = 2;
/// `wl_data_offer`'s requests this module makes.
const OFFER_ACCEPT: u32 = 0;
const OFFER_RECEIVE: u32 = 1;
const OFFER_DESTROY: u32 = 2;
const OFFER_FINISH: u32 = 3;
const OFFER_SET_ACTIONS: u32 = 4;
/// `wl_seat`'s request this module makes.
const GET_POINTER: u32 = 0;
/// `wl_data_device_manager.dnd_action`'s copy action.
const ACTION_NONE: u32 = 0;
const ACTION_COPY: u32 = 1;
/// Linux's `BTN_LEFT` (`input-event-codes.h`).
const BTN_LEFT: u32 = 0x110;
/// `wl_pointer.button` states.
const BUTTON_PRESSED: u32 = 1;
/// `wl_seat.capability`'s pointer bit.
const CAP_POINTER: u32 = 1;
/// The newest `wl_data_device_manager` bound: version 3 adds drag actions and `finish`.
const MANAGER_VERSION: u32 = 3;
/// The seat's version bound: 1 has capabilities and `get_pointer`.
const SEAT_VERSION: u32 = 1;

/// libwayland-client's calls beyond the feedback's read, and the core protocol's interfaces, the
/// library's own.
struct Core {
    client: &'static Client,
    dispatch_queue_pending: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    flush: unsafe extern "C" fn(*mut c_void) -> c_int,
    data_device_manager: *const Interface,
    data_device: *const Interface,
    data_source: *const Interface,
    seat: *const Interface,
    pointer: *const Interface,
}

// SAFETY: function pointers and the library's own interface tables, never written.
unsafe impl Send for Core {}
// SAFETY: as above.
unsafe impl Sync for Core {}

/// The calls and interfaces, looked up once: `None` where the library or a symbol is missing.
fn core() -> Option<&'static Core> {
    static CORE: OnceLock<Option<Core>> = OnceLock::new();
    CORE.get_or_init(|| {
        let calls = client()?;
        let lib = library()?;
        let sym = |name: &CStr| lib.symbol(name);
        // SAFETY: each symbol is libwayland-client's call or core interface of that name, read as
        // the C type it has (wayland-client-core.h, wayland-client-protocol.h).
        unsafe {
            Some(Core {
                client: calls,
                dispatch_queue_pending: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
                >(sym(c"wl_display_dispatch_queue_pending")?),
                flush: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut c_void) -> c_int,
                >(sym(c"wl_display_flush")?),
                data_device_manager: sym(c"wl_data_device_manager_interface")?.cast(),
                data_device: sym(c"wl_data_device_interface")?.cast(),
                data_source: sym(c"wl_data_source_interface")?.cast(),
                seat: sym(c"wl_seat_interface")?.cast(),
                pointer: sym(c"wl_pointer_interface")?.cast(),
            })
        }
    })
    .as_ref()
}

/// What the registry's first listing tells: the data device manager's and seat's names/versions.
#[derive(Default)]
struct Globals {
    manager: Option<(u32, u32)>,
    seat: Option<(u32, u32)>,
}

/// The seat's pointer capability, written by its listener on the UI thread.
#[derive(Default)]
struct SeatCaps {
    pointer: bool,
}

/// The pointer press that may start a host drag, with the serial its button event carried and the
/// surface the pointer was over.
#[derive(Clone, Copy)]
struct PointerPress {
    serial: u32,
    surface: *mut c_void,
}

/// One `wl_data_offer` the compositor made, and the MIME types it has advertised.
struct Offer {
    mimes: Vec<Vec<u8>>,
}

impl Offer {
    fn has_uri_list(&self) -> bool {
        self.mimes
            .iter()
            .any(|mime| mime.eq_ignore_ascii_case(URI_LIST_BYTES))
    }
}

/// A guest window's live host-drag endpoint, when one is configured.
struct TargetWindow {
    url: HostDragUrl,
    token: Option<HostDragToken>,
}

/// One of the VM's windows on Wayland.
struct WindowEntry {
    window_id: u64,
    surface: *mut c_void,
    target: Option<TargetWindow>,
}

/// One host drag-in over a guest window.
struct Incoming {
    session: u64,
    window_id: u64,
    url: HostDragUrl,
    token: Option<HostDragToken>,
    offer: *mut c_void,
    enter_serial: u32,
    invalid: bool,
    enter_posted: bool,
    /// Whether the source was last told that it may drop here; `None` before it was told.
    offers: Option<bool>,
    /// When it was let go, where its list of files was still to come.
    dropped_at: Option<MonoTime>,
    paths: Option<Vec<String>>,
    read_fd: Option<RawFd>,
    read_buf: Vec<u8>,
    position: (u32, f64, f64, bool),
    last_over_at: Option<MonoTime>,
}

/// The compositor-facing Wayland drag-and-drop state of the session.
struct WaylandDnd {
    core: &'static Core,
    display: *mut c_void,
    queue: *mut c_void,
    manager: *mut c_void,
    data_device: *mut c_void,
    seat: *mut c_void,
    pointer: *mut c_void,
    caps: Box<SeatCaps>,
    windows: HashMap<*mut c_void, WindowEntry>,
    offers: HashMap<*mut c_void, Offer>,
    drag_offer: Option<*mut c_void>,
    incoming: Option<Incoming>,
    sessions: DropSessions,
    pointer_surface: *mut c_void,
    pointer_down: bool,
    press: Option<PointerPress>,
    outgoing: Option<source::Outgoing>,
    sdls: Option<sdls::SdlsDrag>,
}

thread_local! {
    /// The session's Wayland drag-and-drop state, on the UI thread.
    static DND: RefCell<Option<WaylandDnd>> = const { RefCell::new(None) };
}

/// Runs `f` with the session's state on the UI thread, if a Wayland window has set one up.
fn with_dnd_mut<R>(f: impl FnOnce(&mut WaylandDnd) -> R) -> Option<R> {
    DND.with_borrow_mut(|slot| slot.as_mut().map(f))
}

/// Runs `f` with the session's state on the UI thread.
fn with_dnd<R>(f: impl FnOnce(&WaylandDnd) -> R) -> Option<R> {
    DND.with_borrow(|slot| slot.as_ref().map(f))
}

/// Now, on the monotonic clock the library's platform reads.
fn now() -> MonoTime {
    OsClock::new().now_mono()
}

/// A Wayland fixed-point number (`wl_fixed_t`, signed 24.8) as a floating point value.
fn fixed(value: c_int) -> f64 {
    f64::from(value) / 256.0
}

/// The registry's global callback: keeps the data device manager and the first seat.
unsafe extern "C" fn registry_global(
    data: *mut c_void,
    _registry: *mut c_void,
    name: u32,
    interface: *const c_char,
    version: u32,
) {
    // SAFETY: `data` is the `Globals` the listener was added with, which outlives the roundtrip;
    // `interface` is the event's string.
    let (globals, interface) = unsafe { (&mut *data.cast::<Globals>(), CStr::from_ptr(interface)) };
    if interface == c"wl_data_device_manager" && globals.manager.is_none() {
        globals.manager = Some((name, version));
    } else if interface == c"wl_seat" && globals.seat.is_none() {
        globals.seat = Some((name, version));
    }
}

/// A global gone: nothing to do.
unsafe extern "C" fn registry_remove(_data: *mut c_void, _registry: *mut c_void, _name: u32) {}

#[repr(C)]
struct RegistryListener {
    global: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *const c_char, u32),
    global_remove: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

static REGISTRY_LISTENER: RegistryListener = RegistryListener {
    global: registry_global,
    global_remove: registry_remove,
};

/// The seat's capabilities changed: its pointer bit is kept.
unsafe extern "C" fn seat_capabilities(data: *mut c_void, _seat: *mut c_void, caps: u32) {
    // SAFETY: `data` is the heap `SeatCaps` the listener was added with, which lives in the
    // session's state.
    unsafe {
        (*data.cast::<SeatCaps>()).pointer = caps & CAP_POINTER != 0;
    }
}

#[repr(C)]
struct SeatListener {
    capabilities: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

static SEAT_LISTENER: SeatListener = SeatListener {
    capabilities: seat_capabilities,
};

/// The pointer entered a surface.
unsafe extern "C" fn pointer_enter(
    _data: *mut c_void,
    _pointer: *mut c_void,
    _serial: u32,
    surface: *mut c_void,
    _x: c_int,
    _y: c_int,
) {
    with_dnd_mut(|dnd| dnd.pointer_surface = surface);
}

/// The pointer left a surface.
unsafe extern "C" fn pointer_leave(
    _data: *mut c_void,
    _pointer: *mut c_void,
    _serial: u32,
    surface: *mut c_void,
) {
    with_dnd_mut(|dnd| {
        if dnd.pointer_surface == surface {
            dnd.pointer_surface = std::ptr::null_mut();
        }
    });
}

/// Pointer motion: only the press serial is needed.
unsafe extern "C" fn pointer_motion(
    _data: *mut c_void,
    _pointer: *mut c_void,
    _time: u32,
    _x: c_int,
    _y: c_int,
) {
}

/// A pointer button changed: the left button's press serial and held state are kept.
unsafe extern "C" fn pointer_button(
    _data: *mut c_void,
    _pointer: *mut c_void,
    serial: u32,
    _time: u32,
    button: u32,
    state: u32,
) {
    if button != BTN_LEFT {
        return;
    }
    with_dnd_mut(|dnd| {
        if state == BUTTON_PRESSED {
            dnd.pointer_down = true;
            dnd.press = Some(PointerPress {
                serial,
                surface: dnd.pointer_surface,
            });
        } else {
            dnd.pointer_down = false;
            dnd.press = None;
            source::button_up(dnd);
        }
    });
}

/// Pointer axis: unused.
unsafe extern "C" fn pointer_axis(
    _data: *mut c_void,
    _pointer: *mut c_void,
    _time: u32,
    _axis: u32,
    _value: c_int,
) {
}

#[repr(C)]
struct PointerListener {
    enter: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void, c_int, c_int),
    leave: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void),
    motion: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, c_int, c_int),
    button: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, u32, u32),
    axis: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, c_int),
}

static POINTER_LISTENER: PointerListener = PointerListener {
    enter: pointer_enter,
    leave: pointer_leave,
    motion: pointer_motion,
    button: pointer_button,
    axis: pointer_axis,
};

/// A data offer advertised a MIME type.
unsafe extern "C" fn offer_mime(_data: *mut c_void, offer: *mut c_void, mime: *const c_char) {
    if mime.is_null() {
        return;
    }
    // SAFETY: the event's MIME string lives for the callback.
    let mime = unsafe { CStr::from_ptr(mime) }.to_bytes().to_vec();
    with_dnd_mut(|dnd| {
        if let Some(offer) = dnd.offers.get_mut(&offer) {
            offer.mimes.push(mime);
        }
    });
}

/// A data offer's source actions arrived: the compositor matches them with the offer's.
unsafe extern "C" fn offer_source_actions(_data: *mut c_void, _offer: *mut c_void, _actions: u32) {}

/// A data offer's selected action changed. It is not kept: of a client's several offers of one drag
/// wlroots tells one alone, which may be SDL's, and a drop comes only with an action chosen.
unsafe extern "C" fn offer_action(_data: *mut c_void, _offer: *mut c_void, _action: u32) {}

#[repr(C)]
struct OfferListener {
    offer: unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char),
    source_actions: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
    action: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

static OFFER_LISTENER: OfferListener = OfferListener {
    offer: offer_mime,
    source_actions: offer_source_actions,
    action: offer_action,
};

/// The data device introduced a new offer.
unsafe extern "C" fn device_data_offer(
    _data: *mut c_void,
    _device: *mut c_void,
    offer: *mut c_void,
) {
    with_dnd_mut(|dnd| {
        dnd.offers.insert(offer, Offer { mimes: Vec::new() });
        // SAFETY: the offer is live on this thread; no listener works on it while it is added.
        unsafe {
            (dnd.core.client.set_queue)(offer, dnd.queue);
            (dnd.core.client.add_listener)(
                offer,
                (&raw const OFFER_LISTENER).cast(),
                std::ptr::null_mut(),
            );
        }
    });
}

/// The data device's drag entered a surface.
unsafe extern "C" fn device_enter(
    _data: *mut c_void,
    _device: *mut c_void,
    serial: u32,
    surface: *mut c_void,
    x: c_int,
    y: c_int,
    offer: *mut c_void,
) {
    with_dnd_mut(|dnd| dnd.enter(serial, surface, x, y, offer));
}

/// The data device's drag left the surface.
unsafe extern "C" fn device_leave(_data: *mut c_void, _device: *mut c_void) {
    with_dnd_mut(|dnd| dnd.leave());
}

/// The data device's drag moved over the surface.
unsafe extern "C" fn device_motion(
    _data: *mut c_void,
    _device: *mut c_void,
    _time: u32,
    x: c_int,
    y: c_int,
) {
    with_dnd_mut(|dnd| dnd.motion(x, y));
}

/// The data device's drag dropped.
unsafe extern "C" fn device_drop(_data: *mut c_void, _device: *mut c_void) {
    with_dnd_mut(|dnd| dnd.drop());
}

/// The data device's selection changed: the selection's offer is not needed here.
unsafe extern "C" fn device_selection(
    _data: *mut c_void,
    _device: *mut c_void,
    offer: *mut c_void,
) {
    if !offer.is_null() {
        with_dnd_mut(|dnd| dnd.destroy_offer(offer));
    }
}

#[repr(C)]
struct DeviceListener {
    data_offer: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void),
    enter:
        unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void, c_int, c_int, *mut c_void),
    leave: unsafe extern "C" fn(*mut c_void, *mut c_void),
    motion: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, c_int, c_int),
    drop: unsafe extern "C" fn(*mut c_void, *mut c_void),
    selection: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void),
}

static DEVICE_LISTENER: DeviceListener = DeviceListener {
    data_offer: device_data_offer,
    enter: device_enter,
    leave: device_leave,
    motion: device_motion,
    drop: device_drop,
    selection: device_selection,
};

/// Destroys a proxy this module made, where it is live.
///
/// # Safety
///
/// `proxy` is null or a live proxy on the UI thread.
unsafe fn forget_proxy(client: &Client, proxy: *mut c_void) {
    if !proxy.is_null() {
        // SAFETY: the caller's live proxy, on the UI thread.
        unsafe { (client.proxy_destroy)(proxy) };
    }
}

/// Binds the manager and seat, makes the pointer (if the seat has one) and the data device.
///
/// # Safety
///
/// `display` is a live Wayland display on this thread, and `queue`/`registry` are its live queue
/// and a registry on it.
unsafe fn bind_context(
    core: &'static Core,
    display: *mut c_void,
    queue: *mut c_void,
    registry: *mut c_void,
) -> Option<(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    Box<SeatCaps>,
    *mut c_void,
)> {
    let client = core.client;
    let mut globals = Globals::default();
    // SAFETY: the live registry and a listener whose data outlives the roundtrip.
    unsafe {
        (client.add_listener)(
            registry,
            (&raw const REGISTRY_LISTENER).cast(),
            (&raw mut globals).cast(),
        );
    }
    // SAFETY: the live display and this module's queue, on SDL's thread.
    if unsafe { (client.roundtrip_queue)(display, queue) } < 0 {
        return None;
    }
    let (Some((manager_name, manager_version)), Some((seat_name, _))) =
        (globals.manager, globals.seat)
    else {
        log::debug!("Wayland has no wl_data_device_manager or wl_seat global");
        return None;
    };
    if manager_version < MANAGER_VERSION {
        log::debug!(
            "Wayland's wl_data_device_manager is version {manager_version}, below {MANAGER_VERSION}"
        );
        return None;
    }
    let mut manager_args = [
        Argument { u: manager_name },
        Argument {
            s: c"wl_data_device_manager".as_ptr(),
        },
        Argument { u: MANAGER_VERSION },
        Argument {
            o: std::ptr::null_mut(),
        },
    ];
    // SAFETY: the live registry; the new object inherits this queue.
    let manager = unsafe {
        (client.marshal)(
            registry,
            BIND,
            core.data_device_manager,
            MANAGER_VERSION,
            0,
            manager_args.as_mut_ptr(),
        )
    };
    if manager.is_null() {
        return None;
    }
    // SAFETY: the live manager just made; its events come to this module's queue.
    unsafe { (client.set_queue)(manager, queue) };
    let mut seat_args = [
        Argument { u: seat_name },
        Argument {
            s: c"wl_seat".as_ptr(),
        },
        Argument { u: SEAT_VERSION },
        Argument {
            o: std::ptr::null_mut(),
        },
    ];
    // SAFETY: as above.
    let seat = unsafe {
        (client.marshal)(
            registry,
            BIND,
            core.seat,
            SEAT_VERSION,
            0,
            seat_args.as_mut_ptr(),
        )
    };
    if seat.is_null() {
        // SAFETY: the live manager, used no more.
        unsafe { forget_proxy(client, manager) };
        return None;
    }
    // SAFETY: the live seat just made; its events come to this module's queue.
    unsafe { (client.set_queue)(seat, queue) };
    let mut caps = Box::new(SeatCaps::default());
    // SAFETY: `caps` lives in the session state after this call, so the listener's data stays live.
    unsafe {
        (client.add_listener)(
            seat,
            (&raw const SEAT_LISTENER).cast(),
            (&raw mut *caps).cast(),
        );
    }
    // SAFETY: the live display and this module's queue, on SDL's thread.
    if unsafe { (client.roundtrip_queue)(display, queue) } < 0 {
        // SAFETY: the live proxies just made, used no more.
        unsafe {
            forget_proxy(client, seat);
            forget_proxy(client, manager);
        }
        return None;
    }
    let pointer = if caps.pointer {
        // SAFETY: the live seat just made.
        match unsafe { create_pointer(core, seat, queue) } {
            Some(pointer) => pointer,
            None => {
                // SAFETY: as above, used no more.
                unsafe {
                    forget_proxy(client, seat);
                    forget_proxy(client, manager);
                }
                return None;
            }
        }
    } else {
        std::ptr::null_mut()
    };
    let mut device_args = [
        Argument {
            o: std::ptr::null_mut(),
        },
        Argument { o: seat },
    ];
    // SAFETY: the live manager and seat; the new object inherits this queue.
    let data_device = unsafe {
        (client.marshal)(
            manager,
            GET_DATA_DEVICE,
            core.data_device,
            MANAGER_VERSION,
            0,
            device_args.as_mut_ptr(),
        )
    };
    if data_device.is_null() {
        // SAFETY: the live proxies just made, used no more; the pointer may be null.
        unsafe {
            forget_proxy(client, pointer);
            forget_proxy(client, seat);
            forget_proxy(client, manager);
        }
        return None;
    }
    // SAFETY: the live data device on this thread.
    unsafe {
        (client.set_queue)(data_device, queue);
        (client.add_listener)(
            data_device,
            (&raw const DEVICE_LISTENER).cast(),
            std::ptr::null_mut(),
        );
    }
    Some((manager, seat, pointer, caps, data_device))
}

/// Makes the seat's pointer object, if the seat has the capability.
///
/// # Safety
///
/// `seat` is a live `wl_seat` on this thread.
unsafe fn create_pointer(
    core: &'static Core,
    seat: *mut c_void,
    queue: *mut c_void,
) -> Option<*mut c_void> {
    let mut args = [Argument {
        o: std::ptr::null_mut(),
    }];
    // SAFETY: the live seat; the new proxy inherits its queue.
    let pointer = unsafe {
        (core.client.marshal)(
            seat,
            GET_POINTER,
            core.pointer,
            SEAT_VERSION,
            0,
            args.as_mut_ptr(),
        )
    };
    if pointer.is_null() {
        return None;
    }
    // SAFETY: the live pointer on this thread.
    unsafe {
        (core.client.set_queue)(pointer, queue);
        (core.client.add_listener)(
            pointer,
            (&raw const POINTER_LISTENER).cast(),
            std::ptr::null_mut(),
        );
    }
    Some(pointer)
}

/// Sets up the session's Wayland drag-and-drop state on `display` if it has none.
fn ensure_context(display: *mut c_void) -> bool {
    if DND.with_borrow(|slot| slot.is_some()) {
        return true;
    }
    let Some(core) = core() else {
        return false;
    };
    // SAFETY: SDL's live display on the UI thread; a queue and registry of this call's own.
    let Some((queue, registry)) = (unsafe { own_registry(core.client, display) }) else {
        return false;
    };
    // SAFETY: SDL's live display, and the queue and registry just made.
    let bound = unsafe { bind_context(core, display, queue, registry) };
    // The registry is no longer needed; its globals were bound.
    // SAFETY: the live registry of this call's own.
    unsafe {
        (core.client.proxy_destroy)(registry);
    }
    let Some((manager, seat, pointer, caps, data_device)) = bound else {
        // SAFETY: the queue has no proxies left on failure: `bind_context` destroys what it made.
        unsafe {
            (core.client.queue_destroy)(queue);
        }
        return false;
    };
    DND.with_borrow_mut(|slot| {
        *slot = Some(WaylandDnd {
            core,
            display,
            queue,
            manager,
            data_device,
            seat,
            pointer,
            caps,
            windows: HashMap::new(),
            offers: HashMap::new(),
            drag_offer: None,
            incoming: None,
            sessions: DropSessions::new(),
            pointer_surface: std::ptr::null_mut(),
            pointer_down: false,
            press: None,
            outgoing: None,
            sdls: None,
        });
    });
    // SAFETY: the live display; the requests that made the proxies above are sent now.
    let _ = unsafe { (core.flush)(display) };
    true
}

/// Registers SDL's window as a native Wayland drag target, and for a drag out of it.
///
/// # Safety
///
/// On the UI thread, `sdl` an open SDL window of this thread, after its layout.
pub(crate) unsafe fn install(sdl: *mut SDL_Window, window_id: u64) {
    let drag_url = settings()
        .host_drag_url
        .as_deref()
        .and_then(parse_host_drag_url);
    let wants_in = drag_url.is_some();
    let wants_out = settings().drag_out_dir.is_some();
    if !wants_in && !wants_out {
        return;
    }
    // SAFETY: SDL's live window on this thread.
    let Some((display, surface)) = (unsafe { wayland_of(sdl) }) else {
        return;
    };
    if !ensure_context(display) {
        return;
    }
    if wants_in {
        crate::sdl::set_drop_events(true);
    }
    DND.with_borrow_mut(|slot| {
        if let Some(dnd) = slot.as_mut() {
            dnd.windows.insert(
                surface,
                WindowEntry {
                    window_id,
                    surface,
                    target: drag_url.map(|url| TargetWindow {
                        url,
                        token: settings().host_drag_token.clone(),
                    }),
                },
            );
        }
    });
}

/// Removes SDL's window from the Wayland drag-and-drop state, ending a drag over it.
///
/// # Safety
///
/// On the UI thread, while the window still lives.
pub(crate) unsafe fn remove(sdl: *mut SDL_Window) {
    // SAFETY: SDL's live window on this thread.
    let Some((_, surface)) = (unsafe { wayland_of(sdl) }) else {
        return;
    };
    DND.with_borrow_mut(|slot| {
        let Some(dnd) = slot.as_mut() else {
            return;
        };
        let window_id = dnd.windows.remove(&surface).map(|entry| entry.window_id);
        if dnd.pointer_surface == surface {
            dnd.pointer_surface = std::ptr::null_mut();
        }
        if dnd
            .press
            .as_ref()
            .is_some_and(|press| press.surface == surface)
        {
            dnd.press = None;
        }
        if dnd
            .incoming
            .as_ref()
            .is_some_and(|active| active.window_id == window_id.unwrap_or(u64::MAX))
        {
            dnd.leave_now();
        }
        if let Some(window_id) = window_id {
            source::window_closed(dnd, window_id);
        }
    });
}

/// One pass of the UI thread over the Wayland queue and the drag-out exchange.
pub(crate) fn pass() {
    let Some((core, display, queue)) = with_dnd(|dnd| (dnd.core, dnd.display, dnd.queue)) else {
        return;
    };
    // SAFETY: the live display and queue of this module's own; SDL's thread reads the connection
    // and this dispatches pending events of its own queue.
    let dispatched = unsafe { (core.dispatch_queue_pending)(display, queue) };
    if dispatched < 0 {
        log::debug!("Wayland's drag-and-drop queue could not dispatch: {dispatched}");
    }
    DND.with_borrow_mut(|slot| {
        let Some(dnd) = slot.as_mut() else {
            return;
        };
        dnd.sync_pointer();
        dnd.pump_incoming();
        dnd.take_sdls_drop();
        source::pass(dnd);
    });
    // SAFETY: the live display; requests made above are sent.
    let _ = unsafe { (core.flush)(display) };
}

/// How long the UI thread may wait in SDL, in ms, while a Wayland drag or a drag-out exchange is
/// under way, or a window is open to take a host drag, whose events wake SDL's wait only where they
/// come to SDL's data device too; `None` otherwise.
pub(crate) fn wait() -> Option<i32> {
    let (incoming, takes_drags) = with_dnd(|dnd| {
        (
            dnd.incoming.is_some() || dnd.outgoing.is_some(),
            dnd.windows.values().any(|entry| entry.target.is_some()),
        )
    })?;
    if incoming {
        return Some(5);
    }
    if let Some(timeout) = with_dnd_mut(source::wait_timeout).flatten() {
        return Some(timeout);
    }
    takes_drags.then_some(50)
}

/// Whether a launcher's requests for a drag out are this module's to answer: a window is open here.
pub(super) fn answers_requests() -> bool {
    with_dnd(|dnd| !dnd.windows.is_empty()).unwrap_or(false)
}

impl WaylandDnd {
    /// Sends a request on `proxy` with its own version.
    fn request(&self, proxy: *mut c_void, opcode: u32, args: &mut [Argument]) {
        // SAFETY: a live proxy of this module's, on SDL's thread.
        let version = unsafe { (self.core.client.proxy_version)(proxy) };
        // SAFETY: `proxy` is a live proxy on this thread; `args` are the message's arguments.
        unsafe {
            (self.core.client.marshal)(
                proxy,
                opcode,
                std::ptr::null(),
                version,
                0,
                if args.is_empty() {
                    std::ptr::null_mut()
                } else {
                    args.as_mut_ptr()
                },
            );
        }
    }

    /// Destroys a data offer proxy and forgets it.
    fn destroy_offer(&mut self, offer: *mut c_void) {
        if offer.is_null() {
            return;
        }
        self.offers.remove(&offer);
        if self.drag_offer == Some(offer) {
            self.drag_offer = None;
        }
        // SAFETY: the live offer, on SDL's thread.
        let version = unsafe { (self.core.client.proxy_version)(offer) };
        // SAFETY: the live offer on this thread; the destructor message destroys the proxy.
        unsafe {
            (self.core.client.marshal)(
                offer,
                OFFER_DESTROY,
                std::ptr::null(),
                version,
                MARSHAL_DESTROY,
                std::ptr::null_mut(),
            );
        }
    }

    /// Accepts `mime` on `offer`, or declines it with `None`.
    fn offer_accept(&self, offer: *mut c_void, serial: u32, mime: Option<&CStr>) {
        let mut args = [
            Argument { u: serial },
            Argument {
                s: mime.map_or(std::ptr::null(), CStr::as_ptr),
            },
        ];
        self.request(offer, OFFER_ACCEPT, &mut args);
    }

    /// Sets the offered drag actions.
    fn offer_set_actions(&self, offer: *mut c_void, actions: u32, preferred: u32) {
        let mut args = [Argument { u: actions }, Argument { u: preferred }];
        self.request(offer, OFFER_SET_ACTIONS, &mut args);
    }

    /// Asks the offer's source to write `mime` to `fd`.
    fn offer_receive(&self, offer: *mut c_void, mime: &CStr, fd: RawFd) {
        let mut args = [Argument { s: mime.as_ptr() }, Argument { h: fd }];
        self.request(offer, OFFER_RECEIVE, &mut args);
    }

    /// Tells the offer's source that the drop was taken.
    fn offer_finish(&self, offer: *mut c_void) {
        self.request(offer, OFFER_FINISH, &mut []);
    }

    /// Declines an offer with the serial its drag entered with.
    fn decline(&self, offer: *mut c_void, serial: u32) {
        if offer.is_null() {
            return;
        }
        self.offer_accept(offer, serial, None);
        self.offer_set_actions(offer, ACTION_NONE, ACTION_NONE);
    }

    /// Tells the source of the drag held over a window whether it may drop there, as that changes:
    /// a copy while the pointer is over the image, and nothing where its list is no good or the
    /// launcher refused the drag.
    fn tell_source(&self, active: &mut Incoming) {
        let offers = !active.invalid && offered(active.session, active.position.3);
        if active.offers.replace(offers) == Some(offers) {
            return;
        }
        if offers {
            self.offer_accept(active.offer, active.enter_serial, Some(URI_LIST));
            self.offer_set_actions(active.offer, ACTION_COPY, ACTION_COPY);
        } else {
            self.decline(active.offer, active.enter_serial);
        }
    }

    /// Creates a wayland data source for a drag out of the guest.
    fn create_source(&self) -> Option<*mut c_void> {
        let mut args = [Argument {
            o: std::ptr::null_mut(),
        }];
        // SAFETY: the live manager on this thread; the new source inherits its queue.
        let source = unsafe {
            (self.core.client.marshal)(
                self.manager,
                CREATE_DATA_SOURCE,
                self.core.data_source,
                MANAGER_VERSION,
                0,
                args.as_mut_ptr(),
            )
        };
        if source.is_null() {
            return None;
        }
        // SAFETY: the live source on this thread.
        unsafe {
            (self.core.client.set_queue)(source, self.queue);
            (self.core.client.add_listener)(
                source,
                (&raw const source::SOURCE_LISTENER).cast(),
                std::ptr::null_mut(),
            );
        }
        Some(source)
    }

    /// Offers `text/uri-list` on `source` and allows the copy action.
    fn offer_source(&self, source: *mut c_void) {
        let mut offer_args = [Argument {
            s: URI_LIST.as_ptr(),
        }];
        self.request(source, SOURCE_OFFER, &mut offer_args);
        let mut action_args = [Argument { u: ACTION_COPY }];
        self.request(source, SOURCE_SET_ACTIONS, &mut action_args);
    }

    /// Starts the host drag of `source` from `origin`, with the pointer press `serial`.
    fn start_drag(&self, source: *mut c_void, origin: *mut c_void, serial: u32) {
        let mut args = [
            Argument { o: source },
            Argument { o: origin },
            Argument {
                o: std::ptr::null_mut(),
            },
            Argument { u: serial },
        ];
        self.request(self.data_device, START_DRAG, &mut args);
    }

    /// The press serial for a drag from `surface`, if the left button was pressed on it and is
    /// still held.
    fn press_serial_for(&self, surface: *mut c_void) -> Option<u32> {
        if !self.pointer_down {
            return None;
        }
        let press = self.press?;
        (press.surface == surface || press.surface.is_null()).then_some(press.serial)
    }

    /// Whether a drag out of one of the VM's windows is running, whose own windows take no drop.
    fn drag_out_running(&self) -> bool {
        self.outgoing.is_some()
    }

    /// Makes or forgets the pointer as the seat's capability changes.
    fn sync_pointer(&mut self) {
        if !self.caps.pointer {
            if !self.pointer.is_null() {
                // SAFETY: the live pointer on this thread.
                unsafe { (self.core.client.proxy_destroy)(self.pointer) };
                self.pointer = std::ptr::null_mut();
            }
            self.pointer_down = false;
            self.press = None;
            return;
        }
        if self.pointer.is_null() {
            // SAFETY: the live seat on this thread.
            if let Some(pointer) = unsafe { create_pointer(self.core, self.seat, self.queue) } {
                self.pointer = pointer;
            }
        }
    }

    /// A host drag entered a surface.
    fn enter(&mut self, serial: u32, surface: *mut c_void, x: c_int, y: c_int, offer: *mut c_void) {
        self.leave_now();
        self.drag_offer = (!offer.is_null()).then_some(offer);
        if let Some(drag) = self.sdls.as_mut() {
            drag.ours = true;
        }
        let Some(entry) = self.windows.get(&surface) else {
            self.decline(offer, serial);
            return;
        };
        let Some(target) = entry.target.as_ref() else {
            self.decline(offer, serial);
            return;
        };
        if self.drag_out_running() {
            self.decline(offer, serial);
            return;
        }
        let has_uri = self.offers.get(&offer).is_some_and(Offer::has_uri_list);
        if !has_uri {
            self.decline(offer, serial);
            return;
        }
        let window_id = entry.window_id;
        let url = target.url.clone();
        let token = target.token.clone();
        let Some((read_fd, write_fd)) = pipe_pair() else {
            self.decline(offer, serial);
            return;
        };
        self.offer_receive(offer, URI_LIST, write_fd);
        close_fd(write_fd);
        let position =
            shell::drag_point(window_id, (fixed(x), fixed(y))).unwrap_or((0, 0.0, 0.0, false));
        let (session, _) = self.sessions.enter();
        let mut active = Incoming {
            session,
            window_id,
            url,
            token,
            offer,
            enter_serial: serial,
            invalid: false,
            enter_posted: false,
            offers: None,
            dropped_at: None,
            paths: None,
            read_fd: Some(read_fd),
            read_buf: Vec::new(),
            position,
            last_over_at: None,
        };
        self.tell_source(&mut active);
        self.incoming = Some(active);
    }

    /// A host drag left the surface.
    fn leave(&mut self) {
        // A drop is followed by leave while a URI list still being read is on its way; the
        // session ends when that read completes and finishes the offer.
        if self
            .incoming
            .as_ref()
            .is_some_and(|active| active.dropped_at.is_some())
        {
            return;
        }
        self.leave_now();
    }

    /// Ends the drag over the surface and destroys its offer.
    fn leave_now(&mut self) {
        let Some(mut active) = self.incoming.take() else {
            if let Some(offer) = self.drag_offer.take() {
                self.destroy_offer(offer);
            }
            return;
        };
        if active.enter_posted && active.session != 0 {
            post_phase(&active, active.session, DragPhase::Leave);
        }
        self.sessions.leave();
        close_read(&mut active);
        self.destroy_offer(active.offer);
    }

    /// A host drag moved over the surface.
    fn motion(&mut self, x: c_int, y: c_int) {
        let Some(mut active) = self.incoming.take() else {
            return;
        };
        if let Some(position) = shell::drag_point(active.window_id, (fixed(x), fixed(y))) {
            active.position = position;
            self.tell_source(&mut active);
            Self::report_over(&mut active);
        }
        self.incoming = Some(active);
    }

    /// Reports where a drag the launcher knows of is, every [`OVER_MS`] at most.
    fn report_over(active: &mut Incoming) {
        if active.invalid || !active.enter_posted || active.paths.is_none() {
            return;
        }
        let at = now();
        let due = active.last_over_at.is_none_or(|then| {
            at.saturating_duration_since(then) >= Duration::from_millis(OVER_MS)
        });
        if due {
            active.last_over_at = Some(at);
            let (session, position) = (active.session, active.position);
            post_event(active, session, DragPhase::Over, position, Vec::new());
        }
    }

    /// A host drag dropped on the surface.
    fn drop(&mut self) {
        let Some(mut active) = self.incoming.take() else {
            if let Some(offer) = self.drag_offer.take() {
                self.destroy_offer(offer);
            }
            return;
        };
        // A drop the compositor sent before it heard that the source may not drop here.
        if active.offers != Some(true) {
            self.reject(active);
            return;
        }
        if let Some(paths) = active.paths.clone() {
            self.complete_drop(active, paths);
        } else if active.read_fd.is_some() {
            active.dropped_at = Some(now());
            self.incoming = Some(active);
        } else {
            self.reject(active);
        }
    }

    /// Reads the URI list of a host drag-in as it arrives, without blocking, and tells the source
    /// of a held one where the launcher has refused it since.
    fn pump_incoming(&mut self) {
        let Some(mut active) = self.incoming.take() else {
            return;
        };
        if active.dropped_at.is_none() {
            self.tell_source(&mut active);
        }
        let Some(fd) = active.read_fd else {
            self.incoming = Some(active);
            return;
        };
        let mut eof = false;
        loop {
            let mut buf = [0u8; 4096];
            // SAFETY: the pipe's read end is live and our own; `buf` is a valid buffer.
            let read = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
            if read > 0 {
                active
                    .read_buf
                    .extend_from_slice(&buf[..usize::try_from(read).unwrap_or(0)]);
                if active.read_buf.len() > URI_LIST_MAX {
                    active.invalid = true;
                    break;
                }
            } else if read == 0 {
                eof = true;
                break;
            } else {
                let error = std::io::Error::last_os_error();
                if error.kind() == ErrorKind::Interrupted {
                    continue;
                }
                let late = |at| now().saturating_duration_since(at) >= LIST_WAIT;
                if error.kind() == ErrorKind::WouldBlock && !active.dropped_at.is_some_and(late) {
                    self.incoming = Some(active);
                    return;
                }
                active.invalid = true;
                break;
            }
        }
        active.read_fd = None;
        close_fd(fd);
        if !eof {
            active.invalid = true;
        }
        if active.invalid {
            self.reject_after_read(active);
            return;
        }
        let paths = drag_uri::parse_paths(&active.read_buf, PATHS_MAX);
        if paths.is_empty() {
            active.invalid = true;
            self.reject_after_read(active);
            return;
        }
        active.paths = Some(paths.clone());
        if active.dropped_at.is_some() {
            self.complete_drop(active, paths);
            return;
        }
        if !active.enter_posted {
            active.enter_posted = true;
            let (session, position) = (active.session, active.position);
            post_event(&active, session, DragPhase::Enter, position, paths);
        }
        self.incoming = Some(active);
    }

    /// Refuses a drag whose URI list was invalid after it was read.
    fn reject_after_read(&mut self, mut active: Incoming) {
        if active.dropped_at.is_some() {
            self.reject(active);
        } else {
            self.tell_source(&mut active);
            self.incoming = Some(active);
        }
    }

    /// Refuses a drop that was not offered.
    fn reject(&mut self, mut active: Incoming) {
        close_read(&mut active);
        if active.enter_posted && active.session != 0 {
            post_phase(&active, active.session, DragPhase::Leave);
        }
        self.sessions.drop_active();
        self.destroy_offer(active.offer);
    }

    /// Completes a valid drop of `paths`.
    fn complete_drop(&mut self, mut active: Incoming, paths: Vec<String>) {
        if !offered(active.session, active.position.3) {
            self.reject(active);
            return;
        }
        if !active.enter_posted {
            active.enter_posted = true;
            post_event(
                &active,
                active.session,
                DragPhase::Enter,
                active.position,
                paths,
            );
        }
        post_event(
            &active,
            active.session,
            DragPhase::Drop,
            active.position,
            Vec::new(),
        );
        self.offer_finish(active.offer);
        self.sessions.drop_active();
        self.destroy_offer(active.offer);
    }
}

/// Reports one phase of `active`'s drag to the launcher, with its place and files.
fn post_event(
    active: &Incoming,
    session: u64,
    phase: DragPhase,
    (display_index, norm_x, norm_y, in_image): (u32, f64, f64, bool),
    paths: Vec<String>,
) {
    post(
        active.url.clone(),
        active.token.clone(),
        HostDragEvent {
            session,
            phase,
            display_index,
            norm_x,
            norm_y,
            in_image,
            paths,
        },
    );
}

/// Reports `phase` with no place and no files.
fn post_phase(active: &Incoming, session: u64, phase: DragPhase) {
    post_event(active, session, phase, (0, 0.0, 0.0, false), Vec::new());
}

/// A non-blocking read end and its write end, both close-on-exec.
fn pipe_pair() -> Option<(RawFd, RawFd)> {
    let mut fds = [0 as c_int; 2];
    // SAFETY: two local integers for a live pipe.
    let made = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
    if made != 0 {
        return None;
    }
    // SAFETY: the live read fd just made; its flags are read and set back with O_NONBLOCK.
    let flags = unsafe { libc::fcntl(fds[0], libc::F_GETFL) };
    let set = if flags < 0 {
        -1
    } else {
        // SAFETY: as above.
        unsafe { libc::fcntl(fds[0], libc::F_SETFL, flags | libc::O_NONBLOCK) }
    };
    if set < 0 {
        close_fd(fds[0]);
        close_fd(fds[1]);
        return None;
    }
    Some((fds[0], fds[1]))
}

/// Closes `fd`.
fn close_fd(fd: RawFd) {
    // SAFETY: the caller gives up `fd`.
    unsafe {
        libc::close(fd);
    }
}

/// Closes a drag's read end, if it still has one.
fn close_read(active: &mut Incoming) {
    if let Some(fd) = active.read_fd.take() {
        close_fd(fd);
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read as _, Write as _};
    use std::net::TcpListener;

    use reims_vgpu_vulkan::core::work::spawn_named;
    use reims_vgpu_vulkan::os::OsThreads;

    use super::*;

    /// A loopback endpoint answering every host-drag post with a copy, kept open for the test
    /// binary's life.
    fn host_drag_endpoint() -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").expect("listener");
        let port = listener.local_addr().expect("address").port();
        spawn_named(
            &OsThreads::new(),
            "test-host-drag",
            1024 * 1024,
            move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else {
                        continue;
                    };
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf);
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 17\r\nConnection: close\r\n\r\n{\"effect\":\"copy\"}",
                    );
                }
            },
        );
        port
    }

    /// The requests made of the offers on this thread, a word each.
    pub(super) fn said() -> Vec<&'static str> {
        SAID.take()
    }

    thread_local! {
        static SAID: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
    }

    unsafe extern "C" fn fake_queue(_: *mut c_void) -> *mut c_void {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn fake_nothing(_: *mut c_void) {}
    unsafe extern "C" fn fake_set_queue(_: *mut c_void, _: *mut c_void) {}
    unsafe extern "C" fn fake_marshal(
        _: *mut c_void,
        opcode: u32,
        _: *const Interface,
        _: u32,
        flags: u32,
        args: *mut Argument,
    ) -> *mut c_void {
        let word = match (opcode, flags & MARSHAL_DESTROY) {
            // SAFETY: an accept's two arguments, its serial and its MIME type.
            (OFFER_ACCEPT, 0) => match unsafe { (*args.add(1)).s.is_null() } {
                true => "refuse",
                false => "accept",
            },
            (OFFER_FINISH, 0) => "finish",
            (OFFER_DESTROY, MARSHAL_DESTROY) => "destroy",
            _ => return std::ptr::null_mut(),
        };
        SAID.with_borrow_mut(|said| said.push(word));
        std::ptr::null_mut()
    }
    unsafe extern "C" fn fake_add_listener(
        _: *mut c_void,
        _: *const c_void,
        _: *mut c_void,
    ) -> c_int {
        0
    }
    unsafe extern "C" fn fake_roundtrip(_: *mut c_void, _: *mut c_void) -> c_int {
        0
    }
    unsafe extern "C" fn fake_version(_: *mut c_void) -> u32 {
        MANAGER_VERSION
    }
    unsafe extern "C" fn fake_dispatch(_: *mut c_void, _: *mut c_void) -> c_int {
        0
    }
    unsafe extern "C" fn fake_flush(_: *mut c_void) -> c_int {
        0
    }

    static FAKE_CLIENT: Client = Client {
        create_queue: fake_queue,
        queue_destroy: fake_nothing,
        create_wrapper: fake_queue,
        wrapper_destroy: fake_nothing,
        set_queue: fake_set_queue,
        marshal: fake_marshal,
        add_listener: fake_add_listener,
        roundtrip_queue: fake_roundtrip,
        proxy_destroy: fake_nothing,
        proxy_version: fake_version,
        registry: std::ptr::null(),
    };

    static FAKE_CORE: Core = Core {
        client: &FAKE_CLIENT,
        dispatch_queue_pending: fake_dispatch,
        flush: fake_flush,
        data_device_manager: std::ptr::null(),
        data_device: std::ptr::null(),
        data_source: std::ptr::null(),
        seat: std::ptr::null(),
        pointer: std::ptr::null(),
    };

    pub(super) fn test_dnd() -> (WaylandDnd, *mut c_void, *mut c_void) {
        said();
        let surface = 0x10 as *mut c_void;
        let offer = 0x20 as *mut c_void;
        let mut windows = HashMap::new();
        windows.insert(
            surface,
            WindowEntry {
                window_id: 7,
                surface,
                target: Some(TargetWindow {
                    url: HostDragUrl {
                        port: host_drag_endpoint(),
                        path: "/host-drag".to_owned(),
                    },
                    token: None,
                }),
            },
        );
        let mut offers = HashMap::new();
        offers.insert(
            offer,
            Offer {
                mimes: vec![URI_LIST_BYTES.to_vec()],
            },
        );
        (
            WaylandDnd {
                core: &FAKE_CORE,
                display: std::ptr::null_mut(),
                queue: std::ptr::null_mut(),
                manager: std::ptr::null_mut(),
                data_device: std::ptr::null_mut(),
                seat: std::ptr::null_mut(),
                pointer: std::ptr::null_mut(),
                caps: Box::new(SeatCaps::default()),
                windows,
                offers,
                drag_offer: None,
                incoming: None,
                sessions: DropSessions::new(),
                pointer_surface: std::ptr::null_mut(),
                pointer_down: false,
                press: None,
                outgoing: None,
                sdls: None,
            },
            surface,
            offer,
        )
    }

    fn active_for(
        dnd: &mut WaylandDnd,
        offer: *mut c_void,
        read_fd: RawFd,
        dropped: bool,
    ) -> Incoming {
        let (session, _) = dnd.sessions.enter();
        let port = host_drag_endpoint();
        Incoming {
            session,
            window_id: 7,
            url: HostDragUrl {
                port,
                path: "/host-drag".to_owned(),
            },
            token: None,
            offer,
            enter_serial: 9,
            invalid: false,
            enter_posted: true,
            offers: Some(true),
            dropped_at: dropped.then(now),
            paths: None,
            read_fd: Some(read_fd),
            read_buf: Vec::new(),
            position: (0, 0.5, 0.5, true),
            last_over_at: None,
        }
    }

    fn pipe_with(text: &[u8]) -> RawFd {
        let (read, write) = pipe_pair().expect("pipe");
        // SAFETY: the live write end and a valid slice.
        assert_eq!(
            unsafe { libc::write(write, text.as_ptr().cast(), text.len()) },
            isize::try_from(text.len()).unwrap()
        );
        close_fd(write);
        read
    }

    #[test]
    fn wayland_fixed_point_reads_pixels_and_fractions() {
        assert_eq!(fixed(0), 0.0);
        assert_eq!(fixed(256), 1.0);
        assert_eq!(fixed(512), 2.0);
        assert_eq!(fixed(-256), -1.0);
        assert_eq!(fixed(128), 0.5);
    }

    #[test]
    fn an_offer_carries_uri_list_case_insensitively() {
        let mut offer = Offer {
            mimes: vec![b"text/plain".to_vec()],
        };
        assert!(!offer.has_uri_list());
        offer.mimes.push(b"TEXT/URI-LIST".to_vec());
        assert!(offer.has_uri_list());
    }

    /// A drop whose URI list is still being read is finished once the list comes, even though
    /// the compositor sends leave right after drop; the offer is finished and destroyed. A leave
    /// before any drop, by contrast, ends the drag and destroys the offer unfinished.
    #[test]
    fn a_pending_drop_finishes_after_leave_and_a_leave_before_drop_does_not() {
        let (mut dnd, _, offer) = test_dnd();
        dnd.drag_offer = Some(offer);
        let fd = pipe_with(b"file:///tmp/a.txt\r\n");
        let active = active_for(&mut dnd, offer, fd, true);
        dnd.incoming = Some(active);
        dnd.leave();
        assert!(dnd.incoming.is_some(), "a pending drop ignores leave");
        dnd.pump_incoming();
        assert!(dnd.incoming.is_none());
        assert!(dnd.offers.is_empty());
        assert_eq!(said(), ["finish", "destroy"]);

        let (mut dnd, _, offer) = test_dnd();
        dnd.drag_offer = Some(offer);
        let fd = pipe_with(b"file:///tmp/b.txt\r\n");
        let active = active_for(&mut dnd, offer, fd, false);
        dnd.incoming = Some(active);
        dnd.leave();
        assert!(dnd.incoming.is_none());
        assert!(dnd.offers.is_empty());
        assert_eq!(said(), ["destroy"]);
    }

    /// The source is told that it may drop while the pointer is over the image, once for each
    /// change, and a drop outside the image is not taken.
    #[test]
    fn a_drag_is_offered_a_copy_over_the_image_alone() {
        let (mut dnd, _, offer) = test_dnd();
        let (fd, write) = pipe_pair().expect("pipe");
        let mut active = active_for(&mut dnd, offer, fd, false);
        active.offers = None;
        for (in_image, told) in [
            (true, vec!["accept"]),
            (true, vec![]),
            (false, vec!["refuse"]),
            (false, vec![]),
            (true, vec!["accept"]),
            (false, vec!["refuse"]),
        ] {
            active.position.3 = in_image;
            dnd.tell_source(&mut active);
            assert_eq!(said(), told, "{in_image}");
        }
        dnd.incoming = Some(active);
        dnd.drop();
        assert!(dnd.incoming.is_none());
        assert_eq!(said(), ["destroy"]);
        // The list, which had not come, is waited for no more: its pipe has no reader.
        let mut end = libc::pollfd {
            fd: write,
            events: 0,
            revents: 0,
        };
        // SAFETY: one live descriptor, polled for the call.
        assert_eq!(unsafe { libc::poll(&mut end, 1, 0) }, 1);
        assert_eq!(end.revents, libc::POLLERR);
        close_fd(write);
    }

    /// A drop whose source never gives its list is given up, not waited for without end.
    #[test]
    fn a_drop_whose_list_never_comes_is_given_up() {
        let (mut dnd, _, offer) = test_dnd();
        let (fd, write) = pipe_pair().expect("pipe");
        let active = active_for(&mut dnd, offer, fd, true);
        let let_go = active.dropped_at.unwrap();
        dnd.incoming = Some(active);
        dnd.pump_incoming();
        assert!(dnd.incoming.is_some(), "it has some time");
        assert_eq!(said(), [""; 0]);
        while now().saturating_duration_since(let_go) < LIST_WAIT {
            std::thread::sleep(Duration::from_millis(50));
        }
        dnd.pump_incoming();
        assert!(dnd.incoming.is_none());
        assert_eq!(said(), ["destroy"]);
        close_fd(write);
    }

    /// The press serial is offered only to its own surface while the left button is held.
    #[test]
    fn only_a_left_press_on_a_surface_starts_its_drag() {
        let (mut dnd, surface, _) = test_dnd();
        let other = 0x30 as *mut c_void;
        dnd.pointer_down = true;
        dnd.press = Some(PointerPress {
            serial: 42,
            surface,
        });
        assert_eq!(dnd.press_serial_for(surface), Some(42));
        assert_eq!(dnd.press_serial_for(other), None);
        dnd.press = Some(PointerPress {
            serial: 43,
            surface: std::ptr::null_mut(),
        });
        assert_eq!(dnd.press_serial_for(other), Some(43));
        dnd.pointer_down = false;
        assert_eq!(dnd.press_serial_for(surface), None);
    }
}
