//! The window's plane on Wayland ([`crate::direct`]): a subsurface of SDL's window's surface,
//! over it, that a presented surface's own dma-buf is attached to, with an acquire and a release
//! point at each show (linux-drm-syncobj-v1), scaled to the window by a viewport (viewporter).
//!
//! It is made on the window's render thread, from the first time the sink asks it to be ready
//! ([`DirectPlane::ready`]), on an event queue of its own on SDL's display, as the feedback's
//! read is (`super::feedback`): libwayland-client's calls looked up by name ([`Calls`]), the core
//! protocol's interfaces the library's own, and the other protocols' tables written here; no
//! protocol binding is linked.
//!
//! **It waits for nothing.** Its events are taken at each ask without waiting
//! (`wl_display_dispatch_queue_pending`): SDL's thread reads the connection, which queues each
//! event on its proxy's queue, the plane's among them (SDL 3.4's `Wayland_PumpEvents` and
//! `Wayland_WaitEventTimeout` read it). The first `ready` asks for the registry's globals and a
//! `sync` after them, and answers pending; the first `ready` after the sync's `done` binds the
//! globals and makes the plane's surface. An `import` asks for its buffer and answers at once;
//! the first `imported` after the compositor's `created` or `failed` answers it. An answer that
//! never comes leaves the plane pending, and the window draws its own frames meanwhile, counted
//! (`reims-vgpu`'s `window-direct-path-pending`).
//!
//! **What it binds.** `wl_compositor` (up to version 4, for `damage_buffer`),
//! `wl_subcompositor`, `wp_viewporter`, `zwp_linux_dmabuf_v1` from version 4 (a surface's
//! feedback) and `wp_linux_drm_syncobj_manager_v1`; a compositor that lists any of them not makes
//! no plane, and `ready` names what it lacks. `wp_presentation` (version 1) is bound where the
//! compositor lists it, and a compositor that lists it not makes the plane all the same: each
//! show asks when its commit is presented, once the compositor's presentation clock came, and the
//! time from the commit, read on that clock, to the present it reports goes to the host's summary
//! ([`crate::direct::Presented`]), at most [`PRESENTATIONS_MAX`] asks waiting at once. Nothing
//! decides by it.
//!
//! **The surface's feedback** is the plane surface's own (`get_surface_feedback`): its format
//! table, main device and tranches, each tranche's target device, formats (indices into the
//! table) and flags, published at each `done` with a new serial ([`Feedback`]).
//!
//! **Its unmap.** [`DirectPlane::unmap`] destroys the plane's subsurface, which unmaps its surface
//! at once, then the surface's other objects and the surface; its buffers, its timelines and its
//! globals stay. The next feedback asked makes the surface again, with its subsurface, viewport,
//! syncobj surface and feedback, waiting for nothing.
//!
//! **Its end.** The plane goes with the presenter that holds it, on the render thread, before
//! SDL's window goes (`super::super::sdl_thread::render`): it is unmapped first, its subsurface
//! before anything the compositor shows, then every other proxy of it is destroyed, then its
//! queue, and what it asked is sent at once. An import still asked, its answer not yet come, is
//! handed to the connection's default queue, which SDL's thread dispatches, with its answer marked
//! orphaned: the buffer the compositor's `created` makes is destroyed as it comes, so none is left
//! in the compositor for the connection's life, and the import's params go with the answer.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::fs::File;
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd};
use std::sync::{Arc, OnceLock};
use std::task::Poll;

use super::feedback::{
    Argument, Array, BIND, Client, DESTROY, DMABUF, FEEDBACK, FEEDBACK_VERSION, GET_REGISTRY,
    GET_SURFACE_FEEDBACK, Interface, MARSHAL_DESTROY, Message, NO_TYPES, RegistryListener, Table,
    client, global_remove, library, major_minor,
};
use sdl3_sys::everything::{
    SDL_GetPointerProperty, SDL_GetWindowProperties, SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER,
    SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, SDL_Window,
};

use super::syncobj::{Timeline, render_node_of};
use crate::direct::{
    BufferId, DirectPlane, Feedback, Fourcc, MAX_PLANES, PlaneLayout, Presented, Tranche,
};

/// The calls of libwayland-client the plane makes beyond the feedback's read's ([`Client`], which
/// it reaches through these), and the core protocol's interfaces it makes objects of, the
/// library's own.
struct Calls {
    client: &'static Client,
    dispatch_queue_pending: DispatchQueuePending,
    flush: Flush,
    compositor: *const Interface,
    subcompositor: *const Interface,
    subsurface: *const Interface,
    surface: *const Interface,
    region: *const Interface,
    buffer: *const Interface,
    callback: *const Interface,
}

/// `wl_display_dispatch_queue_pending`.
type DispatchQueuePending = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
/// `wl_display_flush`.
type Flush = unsafe extern "C" fn(*mut c_void) -> c_int;

// SAFETY: function pointers and the library's own interfaces, never written.
unsafe impl Send for Calls {}
// SAFETY: as above.
unsafe impl Sync for Calls {}

impl std::ops::Deref for Calls {
    type Target = Client;

    fn deref(&self) -> &Client {
        self.client
    }
}

/// The plane's calls, looked up once: `None` where the library or any call is missing.
fn calls() -> Option<&'static Calls> {
    static CALLS: OnceLock<Option<Calls>> = OnceLock::new();
    CALLS
        .get_or_init(|| {
            let client = client()?;
            let lib = library()?;
            let sym = |name: &CStr| lib.symbol(name);
            // SAFETY: each symbol is libwayland-client's call or interface of that name, of the C
            // type it is read as here (wayland-client-core.h, wayland-client-protocol.h).
            unsafe {
                Some(Calls {
                    client,
                    dispatch_queue_pending: std::mem::transmute::<
                        *mut c_void,
                        DispatchQueuePending,
                    >(sym(c"wl_display_dispatch_queue_pending")?),
                    flush: std::mem::transmute::<*mut c_void, Flush>(sym(c"wl_display_flush")?),
                    compositor: sym(c"wl_compositor_interface")?.cast(),
                    subcompositor: sym(c"wl_subcompositor_interface")?.cast(),
                    subsurface: sym(c"wl_subsurface_interface")?.cast(),
                    surface: sym(c"wl_surface_interface")?.cast(),
                    region: sym(c"wl_region_interface")?.cast(),
                    buffer: sym(c"wl_buffer_interface")?.cast(),
                    callback: sym(c"wl_callback_interface")?.cast(),
                })
            }
        })
        .as_ref()
}

/// `wl_display.sync`'s opcode.
const SYNC: u32 = 0;

/// The highest version of `wl_compositor` bound: 4 gives the surface's `damage_buffer`.
const COMPOSITOR_VERSION: u32 = 4;

/// `wl_compositor`'s requests: `create_surface`, `create_region`.
const CREATE_SURFACE: u32 = 0;
const CREATE_REGION: u32 = 1;
/// `wl_surface`'s requests.
const ATTACH: u32 = 1;
const DAMAGE: u32 = 2;
const SET_OPAQUE_REGION: u32 = 4;
const SET_INPUT_REGION: u32 = 5;
const COMMIT: u32 = 6;
const DAMAGE_BUFFER: u32 = 9;
/// `wl_region.add`.
const REGION_ADD: u32 = 1;
/// `wl_subcompositor.get_subsurface`.
const GET_SUBSURFACE: u32 = 1;
/// `wl_subsurface.set_sync` and `set_desync`.
const SET_SYNC: u32 = 4;
const SET_DESYNC: u32 = 5;
/// `wp_viewporter.get_viewport`.
const GET_VIEWPORT: u32 = 1;
/// `wp_viewport.set_destination`.
const SET_DESTINATION: u32 = 2;
/// `wp_linux_drm_syncobj_manager_v1`'s `get_surface` and `import_timeline`.
const GET_SYNCOBJ_SURFACE: u32 = 1;
const IMPORT_TIMELINE: u32 = 2;
/// `wp_linux_drm_syncobj_surface_v1`'s `set_acquire_point` and `set_release_point`.
const SET_ACQUIRE_POINT: u32 = 1;
const SET_RELEASE_POINT: u32 = 2;
/// `zwp_linux_dmabuf_v1.create_params`.
const CREATE_PARAMS: u32 = 1;
/// `zwp_linux_buffer_params_v1`'s `add` and `create`.
const PARAMS_ADD: u32 = 1;
const PARAMS_CREATE: u32 = 2;
/// `wp_presentation.feedback`'s opcode.
const PRESENT_FEEDBACK: u32 = 1;

/// The version of `wp_presentation` bound: 1, whose `presented` gives the time the plane reads.
const PRESENTATION_VERSION: u32 = 1;

/// The most presentation feedbacks the plane keeps waiting for their answers: a show past them
/// asks none, so a compositor that answers none holds no more.
const PRESENTATIONS_MAX: usize = 16;

/// `wp_viewporter`'s requests.
static VIEWPORTER_METHODS: Table<[Message; 2]> = Table([
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
    Message {
        name: c"get_viewport".as_ptr(),
        signature: c"no".as_ptr(),
        types: VIEWPORT_TYPES.0.as_ptr(),
    },
]);

/// `get_viewport`'s argument types: the new viewport, and the surface (any).
static VIEWPORT_TYPES: Table<[*const Interface; 2]> =
    Table([&raw const VIEWPORT.0, std::ptr::null()]);

/// `wp_viewporter`.
static VIEWPORTER: Table<Interface> = Table(Interface {
    name: c"wp_viewporter".as_ptr(),
    version: 1,
    method_count: 2,
    methods: VIEWPORTER_METHODS.0.as_ptr(),
    event_count: 0,
    events: std::ptr::null(),
});

/// `wp_viewport`'s requests.
static VIEWPORT_METHODS: Table<[Message; 3]> = Table([
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
    Message {
        name: c"set_source".as_ptr(),
        signature: c"ffff".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
    Message {
        name: c"set_destination".as_ptr(),
        signature: c"ii".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
]);

/// `wp_viewport`.
static VIEWPORT: Table<Interface> = Table(Interface {
    name: c"wp_viewport".as_ptr(),
    version: 1,
    method_count: 3,
    methods: VIEWPORT_METHODS.0.as_ptr(),
    event_count: 0,
    events: std::ptr::null(),
});

/// `wp_linux_drm_syncobj_manager_v1`'s requests.
static SYNCOBJ_MANAGER_METHODS: Table<[Message; 3]> = Table([
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
    Message {
        name: c"get_surface".as_ptr(),
        signature: c"no".as_ptr(),
        types: SYNCOBJ_SURFACE_TYPES.0.as_ptr(),
    },
    Message {
        name: c"import_timeline".as_ptr(),
        signature: c"nh".as_ptr(),
        types: TIMELINE_TYPES.0.as_ptr(),
    },
]);

/// `get_surface`'s argument types: the new surface object, and the surface (any).
static SYNCOBJ_SURFACE_TYPES: Table<[*const Interface; 2]> =
    Table([&raw const SYNCOBJ_SURFACE.0, std::ptr::null()]);

/// `import_timeline`'s argument types, and the points' (a timeline, two numbers).
static TIMELINE_TYPES: Table<[*const Interface; 3]> = Table([
    &raw const SYNCOBJ_TIMELINE.0,
    std::ptr::null(),
    std::ptr::null(),
]);

/// `wp_linux_drm_syncobj_manager_v1`.
static SYNCOBJ_MANAGER: Table<Interface> = Table(Interface {
    name: c"wp_linux_drm_syncobj_manager_v1".as_ptr(),
    version: 1,
    method_count: 3,
    methods: SYNCOBJ_MANAGER_METHODS.0.as_ptr(),
    event_count: 0,
    events: std::ptr::null(),
});

/// `wp_linux_drm_syncobj_timeline_v1`'s one request.
static SYNCOBJ_TIMELINE_METHODS: Table<[Message; 1]> = Table([Message {
    name: c"destroy".as_ptr(),
    signature: c"".as_ptr(),
    types: NO_TYPES.0.as_ptr(),
}]);

/// `wp_linux_drm_syncobj_timeline_v1`.
static SYNCOBJ_TIMELINE: Table<Interface> = Table(Interface {
    name: c"wp_linux_drm_syncobj_timeline_v1".as_ptr(),
    version: 1,
    method_count: 1,
    methods: SYNCOBJ_TIMELINE_METHODS.0.as_ptr(),
    event_count: 0,
    events: std::ptr::null(),
});

/// `wp_linux_drm_syncobj_surface_v1`'s requests.
static SYNCOBJ_SURFACE_METHODS: Table<[Message; 3]> = Table([
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
    Message {
        name: c"set_acquire_point".as_ptr(),
        signature: c"ouu".as_ptr(),
        types: TIMELINE_TYPES.0.as_ptr(),
    },
    Message {
        name: c"set_release_point".as_ptr(),
        signature: c"ouu".as_ptr(),
        types: TIMELINE_TYPES.0.as_ptr(),
    },
]);

/// `wp_linux_drm_syncobj_surface_v1`.
static SYNCOBJ_SURFACE: Table<Interface> = Table(Interface {
    name: c"wp_linux_drm_syncobj_surface_v1".as_ptr(),
    version: 1,
    method_count: 3,
    methods: SYNCOBJ_SURFACE_METHODS.0.as_ptr(),
    event_count: 0,
    events: std::ptr::null(),
});

/// `wp_presentation`'s requests.
static PRESENTATION_METHODS: Table<[Message; 2]> = Table([
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
    Message {
        name: c"feedback".as_ptr(),
        signature: c"on".as_ptr(),
        types: PRESENT_FEEDBACK_TYPES.0.as_ptr(),
    },
]);

/// `feedback`'s argument types: the surface (any), and the new feedback.
static PRESENT_FEEDBACK_TYPES: Table<[*const Interface; 2]> =
    Table([std::ptr::null(), &raw const PRESENTATION_FEEDBACK.0]);

/// `wp_presentation`'s one event.
static PRESENTATION_EVENTS: Table<[Message; 1]> = Table([Message {
    name: c"clock_id".as_ptr(),
    signature: c"u".as_ptr(),
    types: NO_TYPES.0.as_ptr(),
}]);

/// `wp_presentation`.
static PRESENTATION: Table<Interface> = Table(Interface {
    name: c"wp_presentation".as_ptr(),
    version: PRESENTATION_VERSION as c_int,
    method_count: 2,
    methods: PRESENTATION_METHODS.0.as_ptr(),
    event_count: 1,
    events: PRESENTATION_EVENTS.0.as_ptr(),
});

/// `wp_presentation_feedback`'s events.
static PRESENTATION_FEEDBACK_EVENTS: Table<[Message; 3]> = Table([
    Message {
        name: c"sync_output".as_ptr(),
        signature: c"o".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
    Message {
        name: c"presented".as_ptr(),
        signature: c"uuuuuuu".as_ptr(),
        types: PRESENTED_TYPES.0.as_ptr(),
    },
    Message {
        name: c"discarded".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
]);

/// `presented`'s argument types: seven numbers.
static PRESENTED_TYPES: Table<[*const Interface; 7]> = Table([std::ptr::null(); 7]);

/// `wp_presentation_feedback`, which has no request.
static PRESENTATION_FEEDBACK: Table<Interface> = Table(Interface {
    name: c"wp_presentation_feedback".as_ptr(),
    version: PRESENTATION_VERSION as c_int,
    method_count: 0,
    methods: std::ptr::null(),
    event_count: 3,
    events: PRESENTATION_FEEDBACK_EVENTS.0.as_ptr(),
});

/// `zwp_linux_buffer_params_v1`'s requests made: `destroy`, `add` and `create`.
static PARAMS_METHODS: Table<[Message; 3]> = Table([
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
    Message {
        name: c"add".as_ptr(),
        signature: c"huuuuu".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
    Message {
        name: c"create".as_ptr(),
        signature: c"iiuu".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
]);

/// `zwp_linux_buffer_params_v1`, whose `created` event makes a `wl_buffer`: its table names the
/// library's own `wl_buffer_interface`, so it is made once, at the first plane, and kept.
fn params_interface(client: &Calls) -> &'static Interface {
    static PARAMS: OnceLock<&'static Table<Interface>> = OnceLock::new();
    let made = PARAMS.get_or_init(|| {
        let types: &'static Table<[*const Interface; 1]> =
            Box::leak(Box::new(Table([client.buffer])));
        let events: &'static Table<[Message; 2]> = Box::leak(Box::new(Table([
            Message {
                name: c"created".as_ptr(),
                signature: c"n".as_ptr(),
                types: types.0.as_ptr(),
            },
            Message {
                name: c"failed".as_ptr(),
                signature: c"".as_ptr(),
                types: NO_TYPES.0.as_ptr(),
            },
        ])));
        Box::leak(Box::new(Table(Interface {
            name: c"zwp_linux_buffer_params_v1".as_ptr(),
            version: FEEDBACK_VERSION as i32,
            method_count: 3,
            methods: PARAMS_METHODS.0.as_ptr(),
            event_count: 2,
            events: events.0.as_ptr(),
        })))
    });
    &made.0
}

/// The globals the plane binds, as the registry lists them: name and version.
#[derive(Default)]
struct Globals {
    compositor: Option<(u32, u32)>,
    subcompositor: Option<(u32, u32)>,
    viewporter: Option<(u32, u32)>,
    dmabuf: Option<(u32, u32)>,
    syncobj: Option<(u32, u32)>,
    presentation: Option<(u32, u32)>,
    /// The `sync` asked after the registry is done: every global the registry had is listed.
    listed: bool,
}

/// `wl_callback_listener`.
#[repr(C)]
struct CallbackListener {
    done: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

/// The `sync` asked after the registry is done.
unsafe extern "C" fn listed(data: *mut c_void, _callback: *mut c_void, _serial: u32) {
    // SAFETY: `data` is the plane's `Globals`, which outlives its queue's dispatches.
    unsafe { (*data.cast::<Globals>()).listed = true };
}

static CALLBACK_LISTENER: CallbackListener = CallbackListener { done: listed };

/// A global listed.
unsafe extern "C" fn global(
    data: *mut c_void,
    _registry: *mut c_void,
    name: u32,
    interface: *const c_char,
    version: u32,
) {
    // SAFETY: `data` is the plane's `Globals`, which outlives its queue's dispatches; `interface`
    // is the event's string.
    let (globals, interface) = unsafe { (&mut *data.cast::<Globals>(), CStr::from_ptr(interface)) };
    let slot = match interface.to_bytes() {
        b"wl_compositor" => &mut globals.compositor,
        b"wl_subcompositor" => &mut globals.subcompositor,
        b"wp_viewporter" => &mut globals.viewporter,
        b"zwp_linux_dmabuf_v1" => &mut globals.dmabuf,
        b"wp_linux_drm_syncobj_manager_v1" => &mut globals.syncobj,
        b"wp_presentation" => &mut globals.presentation,
        _ => return,
    };
    *slot = Some((name, version));
}

static REGISTRY_LISTENER: RegistryListener = RegistryListener {
    global,
    global_remove,
};

/// What the plane's feedback's listener gathers.
#[derive(Default)]
struct Events {
    /// The feedback's format table: each entry's format and modifier.
    table: Vec<(Fourcc, u64)>,
    /// The feedback being sent, until its `done`.
    pending: Feedback,
    /// The tranche being sent, until its `tranche_done`.
    tranche: Tranche,
    /// The feedback as of its last `done`.
    feedback: Option<Feedback>,
    /// The format tables read since the last take of the plane's events
    /// ([`DirectPlane::take_events`]).
    tables: u64,
    /// The plane's surface was unmapped since the last feedback: the next is the remade
    /// surface's first.
    remapped: bool,
    /// The compositor's presentation clock (`wp_presentation.clock_id`), once it came.
    clock: Option<u32>,
    /// The presentation feedbacks asked and not yet answered: each proxy, and its commit's time
    /// on the presentation clock, in nanoseconds.
    presentations: Vec<(*mut c_void, u64)>,
    /// The commits presented since the last take of the plane's events.
    presented: Presented,
}

impl Events {
    /// Presentation `feedback` is answered: presented at `at` on the presentation clock, its time
    /// after its commit counted, or discarded (`None`), counting nothing. Held no more.
    fn answered(&mut self, feedback: *mut c_void, at: Option<u64>) {
        let Some(i) = (self.presentations.iter()).position(|(p, _)| *p == feedback) else {
            return;
        };
        let (_, committed) = self.presentations.swap_remove(i);
        if let Some(at) = at {
            self.presented.add(at.saturating_sub(committed));
        }
    }
}

/// The time `presented` gives, in nanoseconds: its seconds' high and low words, and its
/// nanoseconds.
fn presented_at(sec_hi: u32, sec_lo: u32, nsec: u32) -> u64 {
    let seconds = (u64::from(sec_hi) << 32) | u64::from(sec_lo);
    (seconds.saturating_mul(1_000_000_000)).saturating_add(u64::from(nsec))
}

/// The time on `clock`, a `clockid_t` the compositor named, in nanoseconds; `None` where it cannot
/// be read.
fn clock_now(clock: u32) -> Option<u64> {
    let id = libc::clockid_t::try_from(clock).ok()?;
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: a timespec of our own, written by the call.
    if unsafe { libc::clock_gettime(id, &mut now) } != 0 {
        return None;
    }
    let (seconds, nanos) = (
        u64::try_from(now.tv_sec).ok()?,
        u64::try_from(now.tv_nsec).ok()?,
    );
    Some(seconds.saturating_mul(1_000_000_000).saturating_add(nanos))
}

/// The compositor's answer to an import, which its params' listener writes.
#[derive(Default)]
struct Answer {
    /// The buffer its `created` made.
    created: Option<*mut c_void>,
    /// Its `failed` came.
    failed: bool,
    /// Its plane ended before it came ([`Made::orphan`]): the answer's listener destroys what it
    /// made, and the params and the answer with it.
    orphaned: bool,
}

/// `zwp_linux_dmabuf_feedback_v1_listener`.
#[repr(C)]
struct FeedbackListener {
    done: unsafe extern "C" fn(*mut c_void, *mut c_void),
    format_table: unsafe extern "C" fn(*mut c_void, *mut c_void, i32, u32),
    main_device: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut Array),
    tranche_done: unsafe extern "C" fn(*mut c_void, *mut c_void),
    tranche_target_device: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut Array),
    tranche_formats: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut Array),
    tranche_flags: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

/// `wp_presentation_listener`.
#[repr(C)]
struct PresentationListener {
    clock_id: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

/// `wp_presentation_feedback_listener`.
#[repr(C)]
struct PresentedListener {
    sync_output: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void),
    presented: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, u32, u32, u32, u32, u32),
    discarded: unsafe extern "C" fn(*mut c_void, *mut c_void),
}

/// `zwp_linux_buffer_params_v1_listener`.
#[repr(C)]
struct ParamsListener {
    created: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void),
    failed: unsafe extern "C" fn(*mut c_void, *mut c_void),
}

/// The plane's `Events` behind a listener's `data`.
///
/// # Safety
///
/// `data` is the plane's `Events`, which outlives its queue's dispatches, and no other reference
/// to it is live during the event.
unsafe fn events<'a>(data: *mut c_void) -> &'a mut Events {
    // SAFETY: the caller's.
    unsafe { &mut *data.cast::<Events>() }
}

/// The bytes of an event's array.
///
/// # Safety
///
/// `array` is the event's, of `size` bytes at `data`.
unsafe fn bytes<'a>(array: *mut Array) -> &'a [u8] {
    // SAFETY: the caller's.
    unsafe {
        let array = &*array;
        if array.data.is_null() || array.size == 0 {
            return &[];
        }
        std::slice::from_raw_parts(array.data.cast::<u8>(), array.size)
    }
}

/// A `dev_t` array's DRM node.
fn device_of(bytes: &[u8]) -> Option<(u32, u32)> {
    let raw: [u8; 8] = bytes.get(..8)?.try_into().ok()?;
    Some(major_minor(u64::from_ne_bytes(raw)))
}

/// The feedback is complete: published with the next serial, its tranches sent again at the
/// next. The first feedback of a surface made again after an unmap ([`DirectPlane::unmap`]) is
/// the compositor's answer to the plane's own new surface, no change of what it takes: it keeps
/// the serial where it lists what the last did, so the plane's own remap never passes for the
/// compositor's next feedback (`reims-vgpu`'s `graphics/direct.rs`, "A release that comes
/// late").
unsafe extern "C" fn feedback_done(data: *mut c_void, _feedback: *mut c_void) {
    // SAFETY: as `events`'.
    let events = unsafe { events(data) };
    let mut feedback = std::mem::take(&mut events.pending);
    if feedback.main_device == (0, 0)
        && let Some(last) = &events.feedback
    {
        feedback.main_device = last.main_device;
    }
    let remapped = std::mem::take(&mut events.remapped);
    feedback.serial = match &events.feedback {
        None => 1,
        Some(last)
            if remapped
                && last.main_device == feedback.main_device
                && last.tranches == feedback.tranches =>
        {
            last.serial
        }
        Some(last) => last.serial + 1,
    };
    events.feedback = Some(feedback);
}

/// The format table: `size` bytes of 16-byte entries, each a format, 4 bytes of padding and a
/// modifier, read from its file, which is ours to close.
unsafe extern "C" fn format_table(data: *mut c_void, _feedback: *mut c_void, fd: i32, size: u32) {
    if fd < 0 {
        return;
    }
    // SAFETY: as `events'`; the event hands the file over.
    let (events, file) = unsafe { (events(data), File::from_raw_fd(fd)) };
    events.table = read_table(&file, size as usize).unwrap_or_default();
    events.tables += 1;
}

/// The most entries of a format table read: a tranche names entries by 16-bit indices, so no
/// more can be named.
const TABLE_ENTRIES_MAX: usize = 1 << 16;

/// The entries of a format table of `size` bytes in `file`, read and copied. What the compositor
/// sends is not trusted: the file is read, not mapped, so a file shorter than `size`, or one cut
/// short while it is read, gives its own entries and no fault (a mapping read past a file's end
/// faults, `SIGBUS`), and no more is read than [`TABLE_ENTRIES_MAX`] entries.
fn read_table(file: &File, size: usize) -> Option<Vec<(Fourcc, u64)>> {
    use std::os::unix::fs::FileExt as _;
    let size = size.min(TABLE_ENTRIES_MAX * 16);
    let mut bytes = vec![0; size];
    let mut read = 0;
    while read < size {
        match file.read_at(&mut bytes[read..], read as u64) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
    Some(parse_table(&bytes[..read]))
}

/// Why the compositor would end the connection at an import of `layout` from a dma-buf of
/// `size` bytes, where `listed` says whether the plane's feedback lists its format with its
/// modifier; `None` where it would not. linux-dmabuf-v1 raises a protocol error, which ends SDL's
/// connection and the window with it, at a format and modifier the compositor did not advertise
/// (`add`'s `invalid_format`, from version 4), a plane index past its four (`plane_idx`), a width
/// or height under 1 (`create`'s `invalid_dimensions`) and a plane out of the dma-buf's bounds
/// (`out_of_bounds`, "offset + stride * height goes out of dmabuf bounds"). The first memory
/// plane is checked to its last row; the others to their first, as they may be subsampled, or
/// hold a modifier's metadata, whose rows the format does not count. Each plane's end is checked
/// against 32 bits as well as the dma-buf's size: `add` takes a plane's offset and stride as
/// 32-bit `uint`s, and a compositor checks the sum in 32 bits (**inferred**, from compositors'
/// code as remembered, not read here); a refusal wider than a compositor's own check only sends
/// the frame to the window's own pass. A plane of no stride is refused too: no layout of pixels
/// has one.
fn import_refusal(layout: &PlaneLayout, size: u64, listed: bool) -> Option<String> {
    if !listed {
        return Some(format!(
            "the compositor lists no format {:#x} with modifier {:#x}",
            layout.format, layout.modifier
        ));
    }
    let planes = usize::try_from(layout.planes).ok();
    if !planes.is_some_and(|n| (1..=MAX_PLANES).contains(&n)) {
        return Some(format!("{} memory planes", layout.planes));
    }
    let side = |n: u32| i32::try_from(n).is_ok_and(|n| n >= 1);
    if !side(layout.width) || !side(layout.height) {
        return Some(format!("a size of {} x {}", layout.width, layout.height));
    }
    for (index, &(offset, stride)) in layout.parts().iter().enumerate() {
        let rows = if index == 0 { layout.height } else { 1 };
        let end = (u64::from(stride).checked_mul(u64::from(rows)))
            .and_then(|bytes| bytes.checked_add(u64::from(offset)));
        if stride == 0 || end.is_none_or(|end| end > size || end > u64::from(u32::MAX)) {
            return Some(format!(
                "memory plane {index} at {offset} with a stride of {stride} is out of a \
                 dma-buf of {size} bytes, or past 32 bits"
            ));
        }
    }
    None
}

/// The viewport's destination for a size in points, where the compositor takes it: viewporter's
/// `set_destination` raises `bad_value`, which ends SDL's connection, at a side of zero or less
/// (bar -1 x -1, which unsets the destination). `None` at a side of 0 or past an `int`.
fn destination((width, height): (u32, u32)) -> Option<(i32, i32)> {
    let side = |n: u32| i32::try_from(n).ok().filter(|n| *n >= 1);
    Some((side(width)?, side(height)?))
}

/// The size of the dma-buf `fd` is a file of, in bytes: a dma-buf's file seeks to its end to
/// answer it, and back to its start, the one other seek it takes.
fn dma_buf_size(fd: BorrowedFd<'_>) -> Result<u64, String> {
    use std::io::{Seek as _, SeekFrom};
    let mut file = File::from(
        fd.try_clone_to_owned()
            .map_err(|e| format!("the dma-buf's file was not duplicated: {e}"))?,
    );
    let size = (file.seek(SeekFrom::End(0)))
        .map_err(|e| format!("the dma-buf's size is not known: {e}"))?;
    let _ = file.seek(SeekFrom::Start(0));
    Ok(size)
}

/// The entries of a format table's bytes (`read_table`).
fn parse_table(bytes: &[u8]) -> Vec<(Fourcc, u64)> {
    let (entries, _) = bytes.as_chunks::<16>();
    (entries.iter())
        .map(|e| {
            let format = u32::from_ne_bytes([e[0], e[1], e[2], e[3]]);
            let modifier =
                u64::from_ne_bytes([e[8], e[9], e[10], e[11], e[12], e[13], e[14], e[15]]);
            (format, modifier)
        })
        .collect()
}

/// The main device.
unsafe extern "C" fn main_device(data: *mut c_void, _feedback: *mut c_void, device: *mut Array) {
    // SAFETY: as `events`' and `bytes`'.
    let (events, bytes) = unsafe { (events(data), bytes(device)) };
    if let Some(device) = device_of(bytes) {
        events.pending.main_device = device;
    }
}

/// A tranche's end.
unsafe extern "C" fn tranche_done(data: *mut c_void, _feedback: *mut c_void) {
    // SAFETY: as `events`'.
    let events = unsafe { events(data) };
    let tranche = std::mem::take(&mut events.tranche);
    add_tranche(&mut events.pending, tranche);
}

/// The most tranches a feedback keeps.
const TRANCHES_MAX: usize = 64;

/// The most formats a tranche keeps: as many as a format table's entries.
const FORMATS_MAX: usize = TABLE_ENTRIES_MAX;

/// Adds `tranche` to `feedback`, where it has fewer than [`TRANCHES_MAX`]: what the compositor
/// sends is not trusted, and a feedback of more is kept to its first.
fn add_tranche(feedback: &mut Feedback, tranche: Tranche) {
    if feedback.tranches.len() < TRANCHES_MAX {
        feedback.tranches.push(tranche);
    }
}

/// Adds the table's entries `indices` name to `tranche`, up to [`FORMATS_MAX`] in all: a
/// tranche's formats may come in more than one event, and the first kept.
fn add_formats(tranche: &mut Tranche, table: &[(Fourcc, u64)], indices: &[u8]) {
    let room = FORMATS_MAX.saturating_sub(tranche.formats.len());
    let (indices, _) = indices.as_chunks::<2>();
    let indices = indices.get(..room).unwrap_or(indices);
    tranche
        .formats
        .extend(tranche_entries(table, indices.as_flattened()));
}

/// The slot `item` takes in `slots`: the first empty one, or a new one at the end, so `slots`
/// are no more than the most items held at once.
fn take_slot<T>(slots: &mut Vec<Option<T>>, item: T) -> usize {
    match slots.iter().position(Option::is_none) {
        Some(slot) => {
            slots[slot] = Some(item);
            slot
        }
        None => {
            slots.push(Some(item));
            slots.len() - 1
        }
    }
}

/// A tranche's target device.
unsafe extern "C" fn tranche_target_device(
    data: *mut c_void,
    _feedback: *mut c_void,
    device: *mut Array,
) {
    // SAFETY: as `events`' and `bytes`'.
    let (events, bytes) = unsafe { (events(data), bytes(device)) };
    if let Some(device) = device_of(bytes) {
        events.tranche.device = device;
    }
}

/// A tranche's formats: 16-bit indices into the format table.
unsafe extern "C" fn tranche_formats(
    data: *mut c_void,
    _feedback: *mut c_void,
    indices: *mut Array,
) {
    // SAFETY: as `events`' and `bytes`'.
    let (events, bytes) = unsafe { (events(data), bytes(indices)) };
    add_formats(&mut events.tranche, &events.table, bytes);
}

/// The table's entries a tranche's indices name, an index past the table naming none.
fn tranche_entries(table: &[(Fourcc, u64)], indices: &[u8]) -> Vec<(Fourcc, u64)> {
    let (indices, _) = indices.as_chunks::<2>();
    (indices.iter())
        .filter_map(|&i| table.get(usize::from(u16::from_ne_bytes(i))).copied())
        .collect()
}

/// A tranche's flags.
unsafe extern "C" fn tranche_flags(data: *mut c_void, _feedback: *mut c_void, flags: u32) {
    // SAFETY: as `events`'.
    let events = unsafe { events(data) };
    events.tranche.scanout = flags & TRANCHE_SCANOUT != 0;
}

/// `zwp_linux_dmabuf_feedback_v1`'s `tranche_flags.scanout`.
const TRANCHE_SCANOUT: u32 = 1;

static FEEDBACK_LISTENER: FeedbackListener = FeedbackListener {
    done: feedback_done,
    format_table,
    main_device,
    tranche_done,
    tranche_target_device,
    tranche_formats,
    tranche_flags,
};

/// An import's buffer is made; destroyed at once, with the import's params and answer, where its
/// plane ended before the answer came.
unsafe extern "C" fn created(data: *mut c_void, params: *mut c_void, buffer: *mut c_void) {
    let answer = data.cast::<Answer>();
    // SAFETY: `data` is the import's `Answer`, which outlives its params, and no other reference
    // to it is live during the event.
    if unsafe { (*answer).orphaned } {
        // SAFETY: an import its plane left unanswered at its end: what the answer made, the
        // params and the answer are this event's alone.
        unsafe { orphan_answered(answer, params, buffer) };
        return;
    }
    // SAFETY: as above.
    unsafe { (*answer).created = Some(buffer) };
}

/// An import is refused; its params and answer go at once where its plane ended before the
/// answer came.
unsafe extern "C" fn failed(data: *mut c_void, params: *mut c_void) {
    let answer = data.cast::<Answer>();
    // SAFETY: as `created`'s.
    if unsafe { (*answer).orphaned } {
        // SAFETY: as `created`'s.
        unsafe { orphan_answered(answer, params, std::ptr::null_mut()) };
        return;
    }
    // SAFETY: as `created`'s.
    unsafe { (*answer).failed = true };
}

/// Destroys what the answer to an import orphaned at its plane's end made, `buffer` where it made
/// one, then the import's `params`, and frees its `answer`.
///
/// # Safety
///
/// `answer` is the orphaned import's, from `Box::into_raw`, and `params` and `buffer` its proxies,
/// none used again.
unsafe fn orphan_answered(answer: *mut Answer, params: *mut c_void, buffer: *mut c_void) {
    if let Some(client) = calls() {
        for proxy in [buffer, params] {
            if proxy.is_null() {
                continue;
            }
            // SAFETY: the caller's; `destroy` of `wl_buffer` and of the params is opcode 0.
            unsafe {
                let version = (client.proxy_version)(proxy);
                (client.marshal)(
                    proxy,
                    DESTROY,
                    std::ptr::null(),
                    version,
                    MARSHAL_DESTROY,
                    std::ptr::null_mut(),
                );
            }
        }
    }
    // SAFETY: the caller's.
    drop(unsafe { Box::from_raw(answer) });
}

static PARAMS_LISTENER: ParamsListener = ParamsListener { created, failed };

/// The compositor's presentation clock.
unsafe extern "C" fn clock_id(data: *mut c_void, _presentation: *mut c_void, clock: u32) {
    // SAFETY: `data` is the plane's `Events` (`events`).
    unsafe { events(data) }.clock = Some(clock);
}

static PRESENTATION_LISTENER: PresentationListener = PresentationListener { clock_id };

/// The output a commit of the plane's is presented on: not read.
unsafe extern "C" fn sync_output(_: *mut c_void, _: *mut c_void, _: *mut c_void) {}

/// A commit of the plane's is presented at the time given, on the presentation clock: its time
/// after the commit is counted, and its feedback goes, as the event ends it.
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn presented(
    data: *mut c_void,
    feedback: *mut c_void,
    sec_hi: u32,
    sec_lo: u32,
    nsec: u32,
    _refresh: u32,
    _seq_hi: u32,
    _seq_lo: u32,
    _flags: u32,
) {
    // SAFETY: `data` is the plane's `Events`, and `feedback` its proxy, which the event ends.
    unsafe { answered(data, feedback, Some(presented_at(sec_hi, sec_lo, nsec))) };
}

/// A commit of the plane's is not presented: its feedback goes, as the event ends it, counting
/// nothing.
unsafe extern "C" fn discarded(data: *mut c_void, feedback: *mut c_void) {
    // SAFETY: as `presented`'s.
    unsafe { answered(data, feedback, None) };
}

/// Presentation `feedback` is answered, presented at `at` or discarded: counted
/// ([`Events::answered`]), and its proxy destroyed.
///
/// # Safety
///
/// `data` is the plane's `Events` (`events`), and `feedback` a proxy of the plane's whose answer
/// this is, used no more.
unsafe fn answered(data: *mut c_void, feedback: *mut c_void, at: Option<u64>) {
    // SAFETY: the caller's.
    unsafe { events(data) }.answered(feedback, at);
    if let Some(client) = calls() {
        // SAFETY: the caller's; `wp_presentation_feedback` has no destructor request.
        unsafe { (client.proxy_destroy)(feedback) };
    }
}

static PRESENTED_LISTENER: PresentedListener = PresentedListener {
    sync_output,
    presented,
    discarded,
};

/// The window's plane on Wayland (the module doc), over SDL's window's surface.
pub(crate) struct WaylandPlane {
    /// SDL's display.
    display: *mut c_void,
    /// SDL's window's surface, the plane's parent.
    parent: *mut c_void,
    /// The plane, once asked for; why not, where its making failed.
    made: Option<Result<Made, String>>,
}

// SAFETY: the plane is made and used on the window's render thread alone, and dropped there
// before SDL's window goes (the module doc, "Its end"); libwayland-client's proxies may be used
// from any thread.
unsafe impl Send for WaylandPlane {}

/// Where a buffer's import stands.
#[derive(Clone, Copy)]
enum Import {
    /// Asked: its params, and the answer their listener writes, an allocation of the plane's own,
    /// freed with the params, reached only through this pointer.
    Asked(*mut c_void, *mut Answer),
    /// Made (`created`): its `wl_buffer`.
    Made(*mut c_void),
    /// Refused (`failed`).
    Failed,
}

/// A buffer the plane imported.
struct Buffer {
    /// Where its import stands.
    import: Import,
    /// Let go of before its import was answered: it goes once the answer comes, as a buffer the
    /// compositor makes after its params went would be one the plane never learns of.
    forgotten: bool,
    /// Its release timeline.
    release: Timeline,
    /// The timeline's `wp_linux_drm_syncobj_timeline_v1`.
    timeline: *mut c_void,
    /// The last release point handed out.
    point: u64,
}

/// The plane, asked for and, once its globals came, made.
struct Made {
    client: &'static Calls,
    queue: *mut c_void,
    wrapper: *mut c_void,
    registry: *mut c_void,
    /// The `sync` asked after the registry, until its `done` is taken.
    sync: *mut c_void,
    /// Its globals are bound and its surface made.
    made: bool,
    /// What the registry's listener gathers: an allocation of the plane's own, freed at its drop,
    /// reached only through this pointer, the listener's `data`.
    globals: *mut Globals,
    compositor: *mut c_void,
    compositor_version: u32,
    subcompositor: *mut c_void,
    viewporter: *mut c_void,
    dmabuf: *mut c_void,
    syncobj: *mut c_void,
    /// `wp_presentation`, where the compositor lists it; null where not.
    presentation: *mut c_void,
    /// The plane's own surface, its subsurface, viewport, syncobj surface and feedback.
    surface: *mut c_void,
    subsurface: *mut c_void,
    viewport: *mut c_void,
    syncobj_surface: *mut c_void,
    feedback: *mut c_void,
    /// What the feedback's and imports' listeners gather: an allocation of the plane's own, freed
    /// at its drop, reached only through this pointer, the listeners' `data` ([`Made::events`]).
    events: *mut Events,
    /// The render node its timelines are on, and the acquire timeline with its proxy and last
    /// point, made at the first import.
    acquire: Option<(Arc<File>, Timeline, *mut c_void, u64)>,
    buffers: Vec<Option<Buffer>>,
    /// The size the viewport and the opaque region were last set to.
    size: Option<(u32, u32)>,
    /// A buffer is attached.
    attached: bool,
    /// The subsurface is synchronized, after a detach.
    synced: bool,
}

impl WaylandPlane {
    /// A plane over `parent`, a `wl_surface` of `display`, asked for at its first `ready`.
    ///
    /// # Safety
    ///
    /// `display` and `parent` are SDL's, live until the plane drops.
    pub(crate) unsafe fn new(display: *mut c_void, parent: *mut c_void) -> WaylandPlane {
        WaylandPlane {
            display,
            parent,
            made: None,
        }
    }

    /// The plane, made.
    fn made(&mut self) -> Option<&mut Made> {
        (self.made.as_mut())
            .and_then(|m| m.as_mut().ok())
            .filter(|m| m.made)
    }
}

/// A plane over SDL's `window`'s Wayland surface, asked for at its first ready; `None` where the
/// window is not on Wayland.
///
/// # Safety
///
/// `window` is SDL's live window, which outlives the plane.
pub(crate) unsafe fn plane_of(window: *mut SDL_Window) -> Option<Box<dyn DirectPlane>> {
    // SAFETY: SDL's live window; its properties are read only.
    let (display, surface) = unsafe {
        let props = SDL_GetWindowProperties(window);
        (
            SDL_GetPointerProperty(
                props,
                SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER,
                std::ptr::null_mut(),
            ),
            SDL_GetPointerProperty(
                props,
                SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER,
                std::ptr::null_mut(),
            ),
        )
    };
    if display.is_null() || surface.is_null() {
        return None;
    }
    // SAFETY: SDL's display and its window's surface, which outlive the plane (the caller's).
    Some(Box::new(unsafe { WaylandPlane::new(display, surface) }))
}

impl Made {
    /// The plane's events: its listeners write them only inside the plane's own dispatches, none
    /// of which runs while the reference lives.
    fn events(&mut self) -> &mut Events {
        // SAFETY: the plane's own allocation, live until its drop, and no listener runs while the
        // reference lives (above).
        unsafe { &mut *self.events }
    }

    /// `marshal` of `proxy`'s request `opcode` with `args`, making a proxy of `interface` of
    /// `version` where it names one.
    ///
    /// # Safety
    ///
    /// `proxy` is a live proxy of the plane's queue, and `args` are the request's.
    unsafe fn call(
        &self,
        proxy: *mut c_void,
        opcode: u32,
        interface: *const Interface,
        version: u32,
        args: &mut [Argument],
    ) -> *mut c_void {
        // SAFETY: the caller's.
        unsafe { (self.client.marshal)(proxy, opcode, interface, version, 0, args.as_mut_ptr()) }
    }

    /// `proxy`'s destructor request `opcode`.
    ///
    /// # Safety
    ///
    /// `proxy` is a live proxy of the plane's queue, never used again.
    unsafe fn destroy(&self, proxy: *mut c_void, opcode: u32) {
        if proxy.is_null() {
            return;
        }
        // SAFETY: the caller's.
        unsafe {
            let version = (self.client.proxy_version)(proxy);
            (self.client.marshal)(
                proxy,
                opcode,
                std::ptr::null(),
                version,
                MARSHAL_DESTROY,
                std::ptr::null_mut(),
            );
        }
    }

    /// Takes the compositor's events read so far, waiting for none, and the imports' answers
    /// among them: how many it took, `None` where the connection no longer answers.
    fn dispatch(&mut self, display: *mut c_void) -> Option<u64> {
        // SAFETY: SDL's live display and the plane's queue.
        let taken = unsafe { (self.client.dispatch_queue_pending)(display, self.queue) };
        let taken = u64::try_from(taken).ok();
        for slot in 0..self.buffers.len() {
            let Some(Buffer {
                import: Import::Asked(params, answer),
                forgotten,
                ..
            }) = self.buffers[slot]
            else {
                continue;
            };
            // SAFETY: the import's answer, live while its params are, written only by their
            // listener inside the plane's dispatches.
            let (created, failed) = unsafe { ((*answer).created, (*answer).failed) };
            if created.is_none() && !failed {
                continue;
            }
            // SAFETY: the import's params, answered, used no more, and their answer with them.
            unsafe {
                self.destroy(params, DESTROY);
                drop(Box::from_raw(answer));
            }
            if let Some(buffer) = self.buffers[slot].as_mut() {
                buffer.import = created.map_or(Import::Failed, Import::Made);
            }
            if forgotten {
                self.let_go(slot);
            }
        }
        taken
    }

    /// Takes the plane's surface off the screen at once: its subsurface first, which unmaps it
    /// (wayland's `wl_subsurface.destroy`: "The wl_surface is unmapped immediately"), then the
    /// surface's viewport, syncobj surface and feedback, then the surface. The buffers and their
    /// timelines stay ([`DirectPlane::unmap`]).
    fn unmap(&mut self) {
        let proxies = [
            self.subsurface,
            self.viewport,
            self.syncobj_surface,
            self.feedback,
            self.surface,
        ];
        for proxy in proxies {
            // SAFETY: the plane's own proxies, each destroyed once, used no more.
            unsafe { self.destroy(proxy, DESTROY) };
        }
        self.subsurface = std::ptr::null_mut();
        self.viewport = std::ptr::null_mut();
        self.syncobj_surface = std::ptr::null_mut();
        self.feedback = std::ptr::null_mut();
        self.surface = std::ptr::null_mut();
        self.size = None;
        self.attached = false;
        self.synced = false;
        // A feedback half sent to the surface gone is the new surface's no more, and the new
        // surface's first is no change (`feedback_done`).
        let events = self.events();
        events.pending = Feedback::default();
        events.tranche = Tranche::default();
        events.remapped = true;
    }

    /// Lets go of the buffer in `slot`: each of its proxies is destroyed, and its slot freed.
    fn let_go(&mut self, slot: usize) {
        let Some(buffer) = self.buffers.get_mut(slot).and_then(Option::take) else {
            return;
        };
        // SAFETY: the buffer's own proxies, used no more, and its params' answer with them.
        unsafe {
            match buffer.import {
                Import::Asked(params, answer) => {
                    self.destroy(params, DESTROY);
                    drop(Box::from_raw(answer));
                }
                Import::Made(proxy) => self.destroy(proxy, DESTROY),
                Import::Failed => {}
            }
            self.destroy(buffer.timeline, DESTROY);
        }
    }

    /// Lets go of the buffer in `slot` at the plane's end: as [`Made::let_go`], but an import still
    /// asked is handed to the connection's default queue, its answer marked orphaned, so its
    /// listener destroys what the compositor's answer makes (the module doc, "Its end").
    fn orphan(&mut self, slot: usize) {
        let asked = match self.buffers.get(slot) {
            Some(Some(Buffer {
                import: Import::Asked(params, answer),
                ..
            })) => Some((*params, *answer)),
            _ => None,
        };
        let Some((params, answer)) = asked else {
            self.let_go(slot);
            return;
        };
        let Some(buffer) = self.buffers.get_mut(slot).and_then(Option::take) else {
            return;
        };
        // SAFETY: the import's answer, written only inside dispatches, none of which runs now;
        // its params, moved to the default queue before the plane's goes; its timeline, used no
        // more.
        unsafe {
            (*answer).orphaned = true;
            (self.client.set_queue)(params, std::ptr::null_mut());
            self.destroy(buffer.timeline, DESTROY);
        }
    }

    /// Asks the compositor when the commit about to be made is presented, where it lists
    /// `wp_presentation` and its clock came, and fewer than [`PRESENTATIONS_MAX`] asks wait: for
    /// the host's summary alone (the module doc, "What it binds").
    fn ask_presented(&mut self) {
        let surface = self.surface;
        let presentation = self.presentation;
        let events = self.events();
        let Some(clock) = events.clock.filter(|_| !presentation.is_null()) else {
            return;
        };
        if events.presentations.len() >= PRESENTATIONS_MAX {
            return;
        }
        let Some(committed) = clock_now(clock) else {
            return;
        };
        let mut args = [
            Argument { o: surface },
            Argument {
                o: std::ptr::null_mut(),
            },
        ];
        // SAFETY: the plane's bound presentation and live surface; the feedback is of the plane's
        // queue, destroyed at its answer or at the plane's drop.
        let feedback = unsafe {
            self.call(
                presentation,
                PRESENT_FEEDBACK,
                &raw const PRESENTATION_FEEDBACK.0,
                PRESENTATION_VERSION,
                &mut args,
            )
        };
        if feedback.is_null() {
            return;
        }
        let data = self.events.cast::<c_void>();
        // SAFETY: the new feedback, and the plane's events, which outlive its queue's dispatches.
        unsafe {
            (self.client.add_listener)(feedback, (&raw const PRESENTED_LISTENER).cast(), data)
        };
        self.events().presentations.push((feedback, committed));
    }

    /// Sends what was asked.
    fn flush(&self, display: *mut c_void) {
        // SAFETY: SDL's live display.
        unsafe { (self.client.flush)(display) };
    }

    /// A region of the plane's compositor, with `rect` added where given.
    ///
    /// # Safety
    ///
    /// The plane's compositor is live.
    unsafe fn region(&self, rect: Option<(u32, u32)>) -> *mut c_void {
        // SAFETY: the caller's.
        unsafe {
            let mut args = [Argument {
                o: std::ptr::null_mut(),
            }];
            let region = self.call(
                self.compositor,
                CREATE_REGION,
                self.client.region,
                self.compositor_version,
                &mut args,
            );
            if let Some((w, h)) = rect
                && !region.is_null()
            {
                let mut add = [
                    Argument { i: 0 },
                    Argument { i: 0 },
                    Argument {
                        i: i32::try_from(w).unwrap_or(i32::MAX),
                    },
                    Argument {
                        i: i32::try_from(h).unwrap_or(i32::MAX),
                    },
                ];
                self.call(region, REGION_ADD, std::ptr::null(), 1, &mut add);
            }
            region
        }
    }

    /// The plane surface's request `opcode`, with `region`, destroyed after.
    ///
    /// # Safety
    ///
    /// `region` is a live region of the plane's queue.
    unsafe fn set_region(&self, opcode: u32, region: *mut c_void) {
        if region.is_null() {
            return;
        }
        // SAFETY: the caller's; the surface is live.
        unsafe {
            let version = (self.client.proxy_version)(self.surface);
            let mut args = [Argument { o: region }];
            self.call(self.surface, opcode, std::ptr::null(), version, &mut args);
            self.destroy(region, DESTROY);
        }
    }

    /// The plane surface's request `opcode` with no arguments, or the subsurface's.
    fn plain(&self, proxy: *mut c_void, opcode: u32) {
        // SAFETY: the plane's live proxy; the request takes no arguments.
        unsafe {
            let version = (self.client.proxy_version)(proxy);
            self.call(proxy, opcode, std::ptr::null(), version, &mut []);
        }
    }

    /// The syncobj surface's point request `opcode`, of `timeline` at `point`.
    fn point(&self, opcode: u32, timeline: *mut c_void, point: u64) {
        let mut args = [
            Argument { o: timeline },
            Argument {
                u: (point >> 32) as u32,
            },
            Argument {
                u: (point & 0xffff_ffff) as u32,
            },
        ];
        // SAFETY: the plane's live syncobj surface and a timeline of its queue.
        unsafe { self.call(self.syncobj_surface, opcode, std::ptr::null(), 1, &mut args) };
    }

    /// A timeline the compositor imports, of `timeline`'s syncobj; null where it was not made.
    fn import_timeline(&self, timeline: &Timeline) -> *mut c_void {
        let Some(file) = timeline.file() else {
            return std::ptr::null_mut();
        };
        let mut args = [
            Argument {
                o: std::ptr::null_mut(),
            },
            Argument {
                h: file.as_raw_fd(),
            },
        ];
        // SAFETY: the plane's live manager; libwayland-client sends a copy of the file, which is
        // closed as it drops after.
        unsafe {
            self.call(
                self.syncobj,
                IMPORT_TIMELINE,
                &raw const SYNCOBJ_TIMELINE.0,
                1,
                &mut args,
            )
        }
    }
}

/// The plane asked for on `display`: its queue, the registry and a `sync` after it, sent, the
/// plane made at the first [`finish`] after the sync's `done`; why not, where a step fails.
///
/// # Safety
///
/// `display` is SDL's, live.
unsafe fn ask(display: *mut c_void) -> Result<Made, String> {
    let client = calls().ok_or("libwayland-client lacks a call the plane makes")?;
    // SAFETY: SDL's live display; every proxy below is of the plane's queue and is destroyed by
    // `Made`'s drop.
    unsafe {
        let queue = (client.create_queue)(display);
        if queue.is_null() {
            return Err("no event queue".into());
        }
        let wrapper = (client.create_wrapper)(display);
        if wrapper.is_null() {
            (client.queue_destroy)(queue);
            return Err("no display wrapper".into());
        }
        (client.set_queue)(wrapper, queue);
        let mut made = Made {
            client,
            queue,
            wrapper,
            registry: std::ptr::null_mut(),
            sync: std::ptr::null_mut(),
            made: false,
            globals: Box::into_raw(Box::default()),
            compositor: std::ptr::null_mut(),
            compositor_version: 1,
            subcompositor: std::ptr::null_mut(),
            viewporter: std::ptr::null_mut(),
            dmabuf: std::ptr::null_mut(),
            syncobj: std::ptr::null_mut(),
            presentation: std::ptr::null_mut(),
            surface: std::ptr::null_mut(),
            subsurface: std::ptr::null_mut(),
            viewport: std::ptr::null_mut(),
            syncobj_surface: std::ptr::null_mut(),
            feedback: std::ptr::null_mut(),
            events: Box::into_raw(Box::default()),
            acquire: None,
            buffers: Vec::new(),
            size: None,
            attached: false,
            synced: false,
        };
        let mut args = [Argument {
            o: std::ptr::null_mut(),
        }];
        made.registry = (client.marshal)(
            wrapper,
            GET_REGISTRY,
            client.registry,
            (client.proxy_version)(wrapper),
            0,
            args.as_mut_ptr(),
        );
        if made.registry.is_null() {
            return Err("no registry".into());
        }
        let globals = made.globals.cast::<c_void>();
        (client.add_listener)(
            made.registry,
            (&raw const REGISTRY_LISTENER).cast(),
            globals,
        );
        let mut args = [Argument {
            o: std::ptr::null_mut(),
        }];
        made.sync = (client.marshal)(
            wrapper,
            SYNC,
            client.callback,
            (client.proxy_version)(wrapper),
            0,
            args.as_mut_ptr(),
        );
        if made.sync.is_null() {
            return Err("no sync".into());
        }
        (client.add_listener)(made.sync, (&raw const CALLBACK_LISTENER).cast(), globals);
        made.flush(display);
        Ok(made)
    }
}

/// Makes the plane `made` over `parent` once its globals came: binds them, and makes its
/// surface, subsurface, viewport, syncobj surface and feedback, sent. Why not, where a global is
/// missing or a step fails.
///
/// # Safety
///
/// `display` and `parent` are SDL's, live, and the sync's `done` came.
unsafe fn finish(made: &mut Made, display: *mut c_void, parent: *mut c_void) -> Result<(), String> {
    let client = made.client;
    // SAFETY: the sync's own proxy, answered and used no more; the plane's own allocation of its
    // globals, which no listener writes while it is read; every proxy below is of the plane's
    // queue and is destroyed by `Made`'s drop.
    unsafe {
        (client.proxy_destroy)(made.sync);
        made.sync = std::ptr::null_mut();
        let g = &*made.globals;
        let wanted = [
            ("wl_compositor", g.compositor, 1),
            ("wl_subcompositor", g.subcompositor, 1),
            ("wp_viewporter", g.viewporter, 1),
            ("zwp_linux_dmabuf_v1 version 4", g.dmabuf, FEEDBACK_VERSION),
            ("wp_linux_drm_syncobj_manager_v1", g.syncobj, 1),
        ];
        let missing: Vec<&str> = (wanted.iter())
            .filter(|(_, listed, least)| listed.is_none_or(|(_, v)| v < *least))
            .map(|(name, _, _)| *name)
            .collect();
        if !missing.is_empty() {
            return Err(format!("the compositor lists no {}", missing.join(", ")));
        }
        let bind = |(name, version): (u32, u32), interface: *const Interface, want: u32| {
            let version = version.min(want);
            // SAFETY: the interface's name, a static string of its table or the library's.
            let iname = (*interface).name;
            let mut args = [
                Argument { u: name },
                Argument { s: iname },
                Argument { u: version },
                Argument {
                    o: std::ptr::null_mut(),
                },
            ];
            (
                (client.marshal)(
                    made.registry,
                    BIND,
                    interface,
                    version,
                    0,
                    args.as_mut_ptr(),
                ),
                version,
            )
        };
        let (compositor, compositor_version) = bind(
            g.compositor.unwrap_or_default(),
            client.compositor,
            COMPOSITOR_VERSION,
        );
        let (subcompositor, _) = bind(g.subcompositor.unwrap_or_default(), client.subcompositor, 1);
        let (viewporter, _) = bind(g.viewporter.unwrap_or_default(), &raw const VIEWPORTER.0, 1);
        let (dmabuf, _) = bind(
            g.dmabuf.unwrap_or_default(),
            &raw const DMABUF.0,
            FEEDBACK_VERSION,
        );
        let (syncobj, _) = bind(
            g.syncobj.unwrap_or_default(),
            &raw const SYNCOBJ_MANAGER.0,
            1,
        );
        made.compositor = compositor;
        made.compositor_version = compositor_version;
        made.subcompositor = subcompositor;
        made.viewporter = viewporter;
        made.dmabuf = dmabuf;
        made.syncobj = syncobj;
        if [compositor, subcompositor, viewporter, dmabuf, syncobj].contains(&std::ptr::null_mut())
        {
            return Err("a global's binding failed".into());
        }
        // For the host's summary alone: a compositor that lists it not, or a binding that fails,
        // makes the plane all the same (the module doc, "What it binds").
        if let Some(listed) = g.presentation {
            let (presentation, _) = bind(listed, &raw const PRESENTATION.0, PRESENTATION_VERSION);
            if !presentation.is_null() {
                let events = made.events.cast::<c_void>();
                (client.add_listener)(
                    presentation,
                    (&raw const PRESENTATION_LISTENER).cast(),
                    events,
                );
            }
            made.presentation = presentation;
        }
        map_surface(made, display, parent)?;
        made.made = true;
        Ok(())
    }
}

/// Makes the plane's surface over `parent`, above SDL's, taking no input (the module doc), with
/// its subsurface, viewport, syncobj surface and feedback, sent: at the plane's making, and at the
/// first feedback asked after an unmap ([`DirectPlane::unmap`]). Why not, where a step fails.
///
/// # Safety
///
/// `display` and `parent` are SDL's, live, and the plane's globals are bound.
unsafe fn map_surface(
    made: &mut Made,
    display: *mut c_void,
    parent: *mut c_void,
) -> Result<(), String> {
    let client = made.client;
    let compositor = made.compositor;
    let compositor_version = made.compositor_version;
    let subcompositor = made.subcompositor;
    let viewporter = made.viewporter;
    let dmabuf = made.dmabuf;
    let syncobj = made.syncobj;
    // SAFETY: the plane's bound globals; every proxy below is of the plane's queue, and is
    // destroyed by its unmap or its drop.
    unsafe {
        // The plane's surface, above SDL's, taking no input (the module doc).
        let mut args = [Argument {
            o: std::ptr::null_mut(),
        }];
        made.surface = made.call(
            compositor,
            CREATE_SURFACE,
            client.surface,
            compositor_version,
            &mut args,
        );
        if made.surface.is_null() {
            return Err("no surface".into());
        }
        let empty = made.region(None);
        made.set_region(SET_INPUT_REGION, empty);
        let mut args = [
            Argument {
                o: std::ptr::null_mut(),
            },
            Argument { o: made.surface },
            Argument { o: parent },
        ];
        made.subsurface = made.call(
            subcompositor,
            GET_SUBSURFACE,
            client.subsurface,
            1,
            &mut args,
        );
        if made.subsurface.is_null() {
            return Err("no subsurface".into());
        }
        made.plain(made.subsurface, SET_DESYNC);
        let mut args = [
            Argument {
                o: std::ptr::null_mut(),
            },
            Argument { o: made.surface },
        ];
        made.viewport = made.call(
            viewporter,
            GET_VIEWPORT,
            &raw const VIEWPORT.0,
            1,
            &mut args,
        );
        let mut args = [
            Argument {
                o: std::ptr::null_mut(),
            },
            Argument { o: made.surface },
        ];
        made.syncobj_surface = made.call(
            syncobj,
            GET_SYNCOBJ_SURFACE,
            &raw const SYNCOBJ_SURFACE.0,
            1,
            &mut args,
        );
        let mut args = [
            Argument {
                o: std::ptr::null_mut(),
            },
            Argument { o: made.surface },
        ];
        made.feedback = made.call(
            dmabuf,
            GET_SURFACE_FEEDBACK,
            &raw const FEEDBACK.0,
            FEEDBACK_VERSION,
            &mut args,
        );
        if made.viewport.is_null() || made.syncobj_surface.is_null() || made.feedback.is_null() {
            return Err("no viewport, syncobj surface or feedback".into());
        }
        let events = made.events.cast::<c_void>();
        (client.add_listener)(made.feedback, (&raw const FEEDBACK_LISTENER).cast(), events);
        made.flush(display);
        Ok(())
    }
}

impl DirectPlane for WaylandPlane {
    fn ready(&mut self) -> Poll<Result<(), String>> {
        let (display, parent) = (self.display, self.parent);
        // SAFETY: SDL's live display (`new`).
        let asked = self.made.get_or_insert_with(|| unsafe { ask(display) });
        let answer = match &mut *asked {
            Err(why) => return Poll::Ready(Err(why.clone())),
            Ok(made) if made.made => return Poll::Ready(Ok(())),
            Ok(made) => {
                let alive = made.dispatch(display).is_some();
                // SAFETY: the plane's own allocation, which no listener writes while it is read.
                let listed = unsafe { (*made.globals).listed };
                if !alive {
                    Err("the connection failed".to_owned())
                } else if !listed {
                    return Poll::Pending;
                } else {
                    // SAFETY: SDL's live display and window surface (`new`); the sync is done.
                    unsafe { finish(made, display, parent) }
                }
            }
        };
        if let Err(why) = &answer {
            *asked = Err(why.clone());
        }
        Poll::Ready(answer)
    }

    fn feedback(&mut self) -> Option<&Feedback> {
        let (display, parent) = (self.display, self.parent);
        let made = self.made()?;
        // SAFETY: SDL's live display and window surface (`new`); the plane's globals are bound.
        if made.surface.is_null() && unsafe { map_surface(made, display, parent) }.is_err() {
            made.unmap();
        }
        made.dispatch(display);
        made.events().feedback.as_ref()
    }

    fn take_events(&mut self) -> crate::direct::Taken {
        let display = self.display;
        // Asked for, made or not: before its making the plane's queue holds the registry's.
        let Some(Ok(made)) = self.made.as_mut() else {
            return crate::direct::Taken::default();
        };
        let events = made.dispatch(display).unwrap_or(0);
        crate::direct::Taken {
            events,
            tables: std::mem::take(&mut made.events().tables),
            presented: std::mem::take(&mut made.events().presented),
        }
    }

    fn imported(&mut self, id: BufferId) -> Poll<Result<(), String>> {
        let display = self.display;
        let Some(made) = self.made() else {
            return Poll::Ready(Err("the plane is not made".into()));
        };
        made.dispatch(display);
        let import = (made.buffers.get(id as usize))
            .and_then(Option::as_ref)
            .map(|b| b.import);
        match import {
            None => Poll::Ready(Err(format!("no buffer {id}"))),
            Some(Import::Asked(..)) => Poll::Pending,
            Some(Import::Made(_)) => Poll::Ready(Ok(())),
            Some(Import::Failed) => {
                made.let_go(id as usize);
                made.flush(display);
                Poll::Ready(Err("the compositor refused the import (failed)".into()))
            }
        }
    }

    fn import(&mut self, fd: BorrowedFd<'_>, layout: &PlaneLayout) -> Result<BufferId, String> {
        let display = self.display;
        let made = self.made().ok_or("the plane is not made")?;
        let listed = (made.events().feedback.as_ref())
            .is_some_and(|f| f.listing(layout.format, layout.modifier).next().is_some());
        if let Some(why) = import_refusal(layout, dma_buf_size(fd)?, listed) {
            return Err(why);
        }
        if made.acquire.is_none() {
            let device = (made.events().feedback.as_ref())
                .map(|f| f.main_device)
                .ok_or("no feedback")?;
            let node = render_node_of(device)
                .ok_or_else(|| format!("no render node of DRM node {}:{}", device.0, device.1))?;
            let timeline = Timeline::new(&node).ok_or("the kernel refused a syncobj")?;
            let proxy = made.import_timeline(&timeline);
            if proxy.is_null() {
                return Err("the acquire timeline was not imported".into());
            }
            made.acquire = Some((node, timeline, proxy, 0));
        }
        let node = made
            .acquire
            .as_ref()
            .map(|a| Arc::clone(&a.0))
            .ok_or("no node")?;
        let release = Timeline::new(&node).ok_or("the kernel refused a syncobj")?;
        let timeline = made.import_timeline(&release);
        if timeline.is_null() {
            return Err("the release timeline was not imported".into());
        }
        let client = made.client;
        // SAFETY: the plane's live dmabuf global; the params proxy and its listener's data, the
        // import's answer, go together once it is answered, or with the buffer's slot.
        let (params, answer) = unsafe {
            let mut args = [Argument {
                o: std::ptr::null_mut(),
            }];
            let params = made.call(
                made.dmabuf,
                CREATE_PARAMS,
                params_interface(client),
                FEEDBACK_VERSION,
                &mut args,
            );
            if params.is_null() {
                made.destroy(timeline, DESTROY);
                return Err("no buffer params".into());
            }
            let answer = Box::into_raw(Box::<Answer>::default());
            (client.add_listener)(params, (&raw const PARAMS_LISTENER).cast(), answer.cast());
            // One `add` a memory plane, each with the dma-buf's file, which libwayland
            // duplicates as it sends it.
            for (index, &(offset, stride)) in (0_u32..).zip(layout.parts()) {
                let mut add = [
                    Argument { h: fd.as_raw_fd() },
                    Argument { u: index },
                    Argument { u: offset },
                    Argument { u: stride },
                    Argument {
                        u: (layout.modifier >> 32) as u32,
                    },
                    Argument {
                        u: (layout.modifier & 0xffff_ffff) as u32,
                    },
                ];
                made.call(
                    params,
                    PARAMS_ADD,
                    std::ptr::null(),
                    FEEDBACK_VERSION,
                    &mut add,
                );
            }
            let mut create = [
                Argument {
                    i: i32::try_from(layout.width).unwrap_or(i32::MAX),
                },
                Argument {
                    i: i32::try_from(layout.height).unwrap_or(i32::MAX),
                },
                Argument { u: layout.format },
                Argument { u: 0 },
            ];
            made.call(
                params,
                PARAMS_CREATE,
                std::ptr::null(),
                FEEDBACK_VERSION,
                &mut create,
            );
            (params, answer)
        };
        let slot = take_slot(
            &mut made.buffers,
            Buffer {
                import: Import::Asked(params, answer),
                forgotten: false,
                release,
                timeline,
                point: 0,
            },
        );
        // Never past a `u32`: a slot is taken again once let go of, and the route holds a few.
        let id = BufferId::try_from(slot).map_err(|_| "too many buffers")?;
        made.flush(display);
        Ok(id)
    }

    fn show(&mut self, id: BufferId, size: (u32, u32)) -> Option<u64> {
        let display = self.display;
        let (width, height) = destination(size)?;
        let made = self.made().filter(|m| !m.surface.is_null())?;
        let Import::Made(proxy) = made.buffers.get(id as usize)?.as_ref()?.import else {
            return None;
        };
        if made.size != Some(size) {
            let mut args = [Argument { i: width }, Argument { i: height }];
            // SAFETY: the plane's live viewport and surface; a region of its own queue.
            unsafe {
                made.call(
                    made.viewport,
                    SET_DESTINATION,
                    std::ptr::null(),
                    1,
                    &mut args,
                );
                let opaque = made.region(Some(size));
                made.set_region(SET_OPAQUE_REGION, opaque);
            }
            made.size = Some(size);
        }
        if made.synced {
            made.plain(made.subsurface, SET_DESYNC);
            made.synced = false;
        }
        let (acquire_proxy, acquire_point) = {
            let acquire = made.acquire.as_mut()?;
            acquire.3 += 1;
            acquire.1.signal(acquire.3)?;
            (acquire.2, acquire.3)
        };
        let buffer = made.buffers.get_mut(id as usize)?.as_mut()?;
        buffer.point += 1;
        let (timeline, point) = (buffer.timeline, buffer.point);
        // SAFETY: the plane's live surface and a buffer of its queue.
        unsafe {
            let version = (made.client.proxy_version)(made.surface);
            let mut attach = [Argument { o: proxy }, Argument { i: 0 }, Argument { i: 0 }];
            made.call(made.surface, ATTACH, std::ptr::null(), version, &mut attach);
            let mut damage = [
                Argument { i: 0 },
                Argument { i: 0 },
                Argument { i: i32::MAX },
                Argument { i: i32::MAX },
            ];
            let opcode = if made.compositor_version >= 4 {
                DAMAGE_BUFFER
            } else {
                DAMAGE
            };
            made.call(made.surface, opcode, std::ptr::null(), version, &mut damage);
        }
        made.point(SET_ACQUIRE_POINT, acquire_proxy, acquire_point);
        made.point(SET_RELEASE_POINT, timeline, point);
        made.ask_presented();
        made.plain(made.surface, COMMIT);
        made.flush(display);
        made.attached = true;
        Some(point)
    }

    fn released(&mut self, id: BufferId, point: u64) -> bool {
        (self.made())
            .and_then(|m| m.buffers.get(id as usize)?.as_ref())
            .is_some_and(|b| b.release.reached(point))
    }

    fn force_release(&mut self, id: BufferId, point: u64) {
        if let Some(buffer) = (self.made()).and_then(|m| m.buffers.get(id as usize)?.as_ref()) {
            let _ = buffer.release.signal(point);
        }
    }

    fn detach(&mut self) {
        let display = self.display;
        let Some(made) = self.made() else { return };
        if !made.attached {
            return;
        }
        // Applied with the window surface's next commit (the module doc of `crate::direct`).
        made.plain(made.subsurface, SET_SYNC);
        made.synced = true;
        // SAFETY: the plane's live surface; a null buffer.
        unsafe {
            let version = (made.client.proxy_version)(made.surface);
            let mut attach = [
                Argument {
                    o: std::ptr::null_mut(),
                },
                Argument { i: 0 },
                Argument { i: 0 },
            ];
            made.call(made.surface, ATTACH, std::ptr::null(), version, &mut attach);
        }
        made.plain(made.surface, COMMIT);
        made.flush(display);
        made.attached = false;
    }

    fn unmap(&mut self) {
        let display = self.display;
        let Some(made) = self.made() else { return };
        made.unmap();
        made.flush(display);
    }

    fn forget(&mut self, id: BufferId) {
        let display = self.display;
        let Some(made) = self.made() else { return };
        let Some(buffer) = made.buffers.get_mut(id as usize).and_then(Option::as_mut) else {
            return;
        };
        if matches!(buffer.import, Import::Asked(..)) {
            buffer.forgotten = true;
        } else {
            made.let_go(id as usize);
        }
        made.flush(display);
    }
}

impl Drop for WaylandPlane {
    fn drop(&mut self) {
        // What the plane's end asks is sent at once (the module doc, "Its end"), after the
        // answers already read are taken, so only those not yet come are orphaned.
        if let Some(Ok(mut made)) = self.made.take() {
            made.dispatch(self.display);
            let client = made.client;
            drop(made);
            // SAFETY: SDL's live display (`new`).
            unsafe { (client.flush)(self.display) };
        }
    }
}

impl Drop for Made {
    fn drop(&mut self) {
        // Unmapped first: the plane's surface leaves the screen before anything it shows goes.
        self.unmap();
        // SAFETY: every proxy is the plane's own, destroyed once, the queue last.
        unsafe {
            for slot in 0..self.buffers.len() {
                self.orphan(slot);
            }
            if !self.sync.is_null() {
                (self.client.proxy_destroy)(self.sync);
            }
            if let Some((_, _, proxy, _)) = self.acquire.take() {
                self.destroy(proxy, DESTROY);
            }
            // The presentation feedbacks still waiting, which have no destructor request.
            for (feedback, _) in std::mem::take(&mut (*self.events).presentations) {
                (self.client.proxy_destroy)(feedback);
            }
            self.destroy(self.presentation, DESTROY);
            self.destroy(self.syncobj, DESTROY);
            self.destroy(self.dmabuf, DESTROY);
            self.destroy(self.viewporter, DESTROY);
            self.destroy(self.subcompositor, DESTROY);
            if !self.compositor.is_null() {
                (self.client.proxy_destroy)(self.compositor);
            }
            if !self.registry.is_null() {
                (self.client.proxy_destroy)(self.registry);
            }
            (self.client.wrapper_destroy)(self.wrapper);
            (self.client.queue_destroy)(self.queue);
            // The listeners' data, now that no proxy or queue of the plane is left to dispatch.
            drop(Box::from_raw(self.events));
            drop(Box::from_raw(self.globals));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The name of a message.
    fn name(m: &Message) -> &CStr {
        // SAFETY: static strings.
        unsafe { CStr::from_ptr(m.name) }
    }

    /// The signature of a message.
    fn signature(m: &Message) -> &CStr {
        // SAFETY: static strings.
        unsafe { CStr::from_ptr(m.signature) }
    }

    /// The tables name the protocols' requests as viewporter, linux-drm-syncobj-v1 and
    /// linux-dmabuf-v1 do, at the opcodes the plane makes them by, with their arguments' types
    #[test]
    fn the_tables_follow_the_protocols() {
        let v = &VIEWPORTER_METHODS.0;
        assert_eq!(name(&v[GET_VIEWPORT as usize]), c"get_viewport");
        assert_eq!(signature(&v[GET_VIEWPORT as usize]), c"no");
        let v = &VIEWPORT_METHODS.0;
        assert_eq!(name(&v[SET_DESTINATION as usize]), c"set_destination");
        assert_eq!(signature(&v[SET_DESTINATION as usize]), c"ii");
        let m = &SYNCOBJ_MANAGER_METHODS.0;
        assert_eq!(name(&m[GET_SYNCOBJ_SURFACE as usize]), c"get_surface");
        assert_eq!(name(&m[IMPORT_TIMELINE as usize]), c"import_timeline");
        assert_eq!(signature(&m[IMPORT_TIMELINE as usize]), c"nh");
        let s = &SYNCOBJ_SURFACE_METHODS.0;
        assert_eq!(name(&s[SET_ACQUIRE_POINT as usize]), c"set_acquire_point");
        assert_eq!(name(&s[SET_RELEASE_POINT as usize]), c"set_release_point");
        assert_eq!(signature(&s[SET_RELEASE_POINT as usize]), c"ouu");
        let p = &PARAMS_METHODS.0;
        assert_eq!(name(&p[PARAMS_ADD as usize]), c"add");
        assert_eq!(signature(&p[PARAMS_ADD as usize]), c"huuuuu");
        assert_eq!(name(&p[PARAMS_CREATE as usize]), c"create");
        assert_eq!(signature(&p[PARAMS_CREATE as usize]), c"iiuu");
        let d = &super::super::feedback::DMABUF_METHODS.0;
        assert_eq!(name(&d[CREATE_PARAMS as usize]), c"create_params");
        let r = &PRESENTATION_METHODS.0;
        assert_eq!(name(&r[PRESENT_FEEDBACK as usize]), c"feedback");
        assert_eq!(signature(&r[PRESENT_FEEDBACK as usize]), c"on");
        let e = &PRESENTATION_EVENTS.0;
        assert_eq!((name(&e[0]), signature(&e[0])), (c"clock_id", c"u"));
        let f = &PRESENTATION_FEEDBACK_EVENTS.0;
        let events: Vec<_> = f.iter().map(|m| (name(m), signature(m))).collect();
        assert_eq!(
            events,
            [
                (c"sync_output", c"o"),
                (c"presented", c"uuuuuuu"),
                (c"discarded", c"")
            ]
        );
        for table in [&v[..], &m[..], &s[..], &p[..], &r[..]] {
            assert_eq!(name(&table[DESTROY as usize]), c"destroy");
        }
        // SAFETY: static tables.
        let made = unsafe { &*VIEWPORT_TYPES.0[0] };
        assert_eq!(made.method_count, 3);
    }

    /// A format table's entries are a format, four bytes of padding and a modifier, 16 bytes each,
    /// and a tranche's indices name them, one past the table naming none
    #[test]
    fn a_tranche_lists_the_table_s_entries_its_indices_name() {
        let mut bytes = Vec::new();
        for (format, modifier) in [
            (0x3432_5258_u32, 0_u64),
            (0x4834_4258, 0x0300_0000_0060_6010),
        ] {
            bytes.extend_from_slice(&format.to_ne_bytes());
            bytes.extend_from_slice(&[0xee; 4]);
            bytes.extend_from_slice(&modifier.to_ne_bytes());
        }
        let table = parse_table(&bytes);
        assert_eq!(
            table,
            [(0x3432_5258, 0), (0x4834_4258, 0x0300_0000_0060_6010)]
        );
        let indices: Vec<u8> = [1_u16, 0, 7].iter().flat_map(|i| i.to_ne_bytes()).collect();
        assert_eq!(
            tranche_entries(&table, &indices),
            [(0x4834_4258, 0x0300_0000_0060_6010), (0x3432_5258, 0)]
        );
    }

    /// A file of `bytes`, as a compositor's format table is sent.
    fn memfd(bytes: &[u8]) -> File {
        // SAFETY: a name and no flags.
        let fd = unsafe { libc::memfd_create(c"format-table".as_ptr(), 0) };
        assert!(fd >= 0, "memfd_create");
        // SAFETY: the new file, ours alone.
        let mut file = unsafe { File::from_raw_fd(fd) };
        std::io::Write::write_all(&mut file, bytes).expect("written");
        file
    }

    /// `n` table entries: format `i` with modifier `i`.
    fn entries(n: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(n * 16);
        for i in 0..n {
            let i = u32::try_from(i).expect("small");
            bytes.extend_from_slice(&i.to_ne_bytes());
            bytes.extend_from_slice(&[0; 4]);
            bytes.extend_from_slice(&u64::from(i).to_ne_bytes());
        }
        bytes
    }

    /// The table's size the compositor names is not trusted: a file shorter than it gives its own
    /// entries, with no fault, and a table longer than a tranche's 16-bit indices can name gives
    /// only the entries they can
    #[test]
    fn a_format_table_is_read_no_further_than_its_file_or_its_indices_reach() {
        let short = memfd(&entries(3));
        let table = read_table(&short, 1 << 20).expect("read");
        assert_eq!(table, [(0, 0), (1, 1), (2, 2)]);
        let long = memfd(&entries(65536 + 2));
        let table = read_table(&long, (65536 + 2) * 16).expect("read");
        assert_eq!(table.len(), 65536);
        assert_eq!(table.last(), Some(&(65535, 65535)));
    }

    /// A feedback is published at its `done`, with its tranches, their devices, formats and
    /// scanout flags, and a serial that counts the feedbacks; the next starts afresh, keeping the
    /// main device where it sends none
    #[test]
    fn a_feedback_is_published_at_its_done_with_its_tranches() {
        let makedev = |major: u64, minor: u64| ((major & 0x0fff) << 8) | (minor & 0xff);
        let mut events = Events {
            table: vec![(1, 0), (1, 5), (2, 0)],
            ..Events::default()
        };
        let data = (&raw mut events).cast::<c_void>();
        let mut device = makedev(226, 128).to_ne_bytes();
        let mut device_array = Array {
            size: 8,
            alloc: 8,
            data: device.as_mut_ptr().cast(),
        };
        let mut indices: Vec<u8> = [0_u16, 1].iter().flat_map(|i| i.to_ne_bytes()).collect();
        let mut index_array = Array {
            size: indices.len(),
            alloc: indices.len(),
            data: indices.as_mut_ptr().cast(),
        };
        let mut scanout_indices: Vec<u8> = 2_u16.to_ne_bytes().to_vec();
        let mut scanout_array = Array {
            size: 2,
            alloc: 2,
            data: scanout_indices.as_mut_ptr().cast(),
        };
        // SAFETY: the events and arrays above, live for the calls.
        unsafe {
            main_device(data, std::ptr::null_mut(), &raw mut device_array);
            tranche_target_device(data, std::ptr::null_mut(), &raw mut device_array);
            tranche_flags(data, std::ptr::null_mut(), TRANCHE_SCANOUT);
            tranche_formats(data, std::ptr::null_mut(), &raw mut scanout_array);
            tranche_done(data, std::ptr::null_mut());
            tranche_target_device(data, std::ptr::null_mut(), &raw mut device_array);
            tranche_formats(data, std::ptr::null_mut(), &raw mut index_array);
            tranche_done(data, std::ptr::null_mut());
            feedback_done(data, std::ptr::null_mut());
        }
        let first = events.feedback.clone().expect("published");
        assert_eq!(first.serial, 1);
        assert_eq!(first.main_device, (226, 128));
        assert_eq!(
            first.tranches,
            [
                Tranche {
                    device: (226, 128),
                    formats: vec![(2, 0)],
                    scanout: true
                },
                Tranche {
                    device: (226, 128),
                    formats: vec![(1, 0), (1, 5)],
                    scanout: false
                },
            ]
        );
        assert_eq!(first.listing(1, 5).count(), 1);
        let data = (&raw mut events).cast::<c_void>();
        // SAFETY: as above.
        unsafe {
            tranche_formats(data, std::ptr::null_mut(), &raw mut index_array);
            tranche_done(data, std::ptr::null_mut());
            feedback_done(data, std::ptr::null_mut());
        }
        let second = events.feedback.expect("published");
        assert_eq!(second.serial, 2);
        assert_eq!(second.main_device, (226, 128), "kept");
        assert_eq!(second.tranches.len(), 1, "afresh");
    }

    /// libwayland-client's calls a far end's test makes of the plane's connection beyond the
    /// plane's own: the connection's making over a socket and its end, and the read of its
    /// socket into its queues that SDL makes for the plane in a window.
    struct FarCalls {
        connect_to_fd: unsafe extern "C" fn(c_int) -> *mut c_void,
        disconnect: unsafe extern "C" fn(*mut c_void),
        prepare_read: unsafe extern "C" fn(*mut c_void) -> c_int,
        read_events: unsafe extern "C" fn(*mut c_void) -> c_int,
    }

    impl FarCalls {
        /// The calls, of the library every Linux host of the tests has.
        fn new() -> FarCalls {
            let lib = library().expect("libwayland-client.so.0");
            let sym = |name: &CStr| lib.symbol(name).unwrap_or_else(|| panic!("{name:?}"));
            // SAFETY: libwayland-client's calls of these names, of these C types
            // (wayland-client-core.h).
            unsafe {
                FarCalls {
                    connect_to_fd: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(c_int) -> *mut c_void,
                    >(sym(c"wl_display_connect_to_fd")),
                    disconnect: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void)>(
                        sym(c"wl_display_disconnect"),
                    ),
                    prepare_read: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(*mut c_void) -> c_int,
                    >(sym(c"wl_display_prepare_read")),
                    read_events: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(*mut c_void) -> c_int,
                    >(sym(c"wl_display_read_events")),
                }
            }
        }
    }

    /// An argument of an event the far end writes.
    enum Wire<'a> {
        /// A `uint`.
        U(u32),
        /// A `string`.
        S(&'a str),
        /// An `array`.
        A(&'a [u8]),
    }

    /// The far end of a Wayland connection the plane is made on, in-process: the test stands for
    /// the compositor, reading the plane's requests off a socket and writing its events by hand.
    /// It passes no file, so a format table, a dma-buf's import and a syncobj's are out of its
    /// reach.
    struct FarEnd {
        /// The compositor's end of the socket pair.
        end: std::os::unix::net::UnixStream,
        /// The connection over the other end.
        display: *mut c_void,
        calls: FarCalls,
        /// The objects the requests made, by id, as the test names them.
        names: std::collections::HashMap<u32, String>,
        /// Bytes read and not yet a whole request.
        read: Vec<u8>,
    }

    impl FarEnd {
        /// A connection over a socket pair, nothing sent on it yet.
        fn new() -> FarEnd {
            use std::os::fd::IntoRawFd as _;
            let (near, end) = std::os::unix::net::UnixStream::pair().expect("a socket pair");
            end.set_nonblocking(true).expect("non-blocking");
            let calls = FarCalls::new();
            // SAFETY: a connected socket, which the connection takes.
            let display = unsafe { (calls.connect_to_fd)(near.into_raw_fd()) };
            assert!(!display.is_null(), "no connection");
            FarEnd {
                end,
                display,
                calls,
                names: std::collections::HashMap::from([(1, "display".to_owned())]),
                read: Vec::new(),
            }
        }

        /// An object of the connection's own to stand for SDL's window's surface as the plane's
        /// parent: a request carries only its object's id. It is a sync's callback, never
        /// answered, on the connection's default queue.
        fn parent(&mut self) -> *mut c_void {
            let client = calls().expect("libwayland-client's calls");
            let mut args = [Argument {
                o: std::ptr::null_mut(),
            }];
            // SAFETY: the live connection; a sync, whose callback is never answered.
            let parent = unsafe {
                let version = (client.proxy_version)(self.display);
                let parent = (client.marshal)(
                    self.display,
                    SYNC,
                    client.callback,
                    version,
                    0,
                    args.as_mut_ptr(),
                );
                (client.flush)(self.display);
                parent
            };
            assert!(!parent.is_null());
            assert_eq!(self.requests(), [("display".to_owned(), SYNC)]);
            let id = self.id("sync");
            self.names.insert(id, "parent".to_owned());
            parent
        }

        /// The requests sent so far, each as its object's name and its opcode; each object a
        /// request makes is named as the test knows it, a global by its interface.
        fn requests(&mut self) -> Vec<(String, u32)> {
            use std::io::Read as _;
            let mut buf = [0_u8; 4096];
            loop {
                match self.end.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => self.read.extend_from_slice(&buf[..n]),
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(e) => panic!("{e}"),
                }
            }
            let word = |b: &[u8], i: usize| {
                u32::from_ne_bytes(b[i * 4..i * 4 + 4].try_into().expect("a word"))
            };
            let mut out = Vec::new();
            while self.read.len() >= 8 {
                let (object, head) = (word(&self.read, 0), word(&self.read, 1));
                let (size, opcode) = ((head >> 16) as usize, head & 0xffff);
                if self.read.len() < size {
                    break;
                }
                let message: Vec<u8> = self.read.drain(..size).collect();
                let args: Vec<u32> = (2..size / 4).map(|i| word(&message, i)).collect();
                let name =
                    (self.names.get(&object).cloned()).unwrap_or_else(|| format!("#{object}"));
                let made = match (name.as_str(), opcode) {
                    ("display", GET_REGISTRY) => Some((args[0], "registry".to_owned())),
                    ("display", SYNC) => Some((args[0], "sync".to_owned())),
                    ("registry", BIND) => {
                        let len = args[1] as usize;
                        let bytes: Vec<u8> = (args[2..].iter())
                            .flat_map(|w| w.to_ne_bytes())
                            .take(len.saturating_sub(1))
                            .collect();
                        let interface = String::from_utf8(bytes).expect("an interface's name");
                        Some((*args.last().expect("a new id"), interface))
                    }
                    ("wl_compositor", CREATE_SURFACE) => Some((args[0], "surface".to_owned())),
                    ("wl_compositor", CREATE_REGION) => Some((args[0], "region".to_owned())),
                    ("wl_subcompositor", GET_SUBSURFACE) => {
                        Some((args[0], "subsurface".to_owned()))
                    }
                    ("wp_viewporter", GET_VIEWPORT) => Some((args[0], "viewport".to_owned())),
                    ("wp_linux_drm_syncobj_manager_v1", GET_SYNCOBJ_SURFACE) => {
                        Some((args[0], "syncobj_surface".to_owned()))
                    }
                    ("zwp_linux_dmabuf_v1", GET_SURFACE_FEEDBACK) => {
                        Some((args[0], "feedback".to_owned()))
                    }
                    _ => None,
                };
                if let Some((id, made)) = made {
                    self.names.insert(id, made);
                }
                out.push((name, opcode));
            }
            out
        }

        /// The id of the object the test names `name`.
        fn id(&self, name: &str) -> u32 {
            (self.names.iter())
                .find(|(_, n)| n.as_str() == name)
                .map(|(id, _)| *id)
                .unwrap_or_else(|| panic!("no {name}"))
        }

        /// Writes event `opcode` of object `object` with `args`.
        fn event(&mut self, object: u32, opcode: u32, args: &[Wire<'_>]) {
            use std::io::Write as _;
            let mut body = Vec::new();
            let pad = |body: &mut Vec<u8>| body.resize(body.len().next_multiple_of(4), 0);
            for arg in args {
                match arg {
                    Wire::U(u) => body.extend(u.to_ne_bytes()),
                    Wire::S(s) => {
                        body.extend(u32::try_from(s.len() + 1).expect("short").to_ne_bytes());
                        body.extend(s.as_bytes());
                        body.push(0);
                        pad(&mut body);
                    }
                    Wire::A(a) => {
                        body.extend(u32::try_from(a.len()).expect("short").to_ne_bytes());
                        body.extend(*a);
                        pad(&mut body);
                    }
                }
            }
            let size = u32::try_from(8 + body.len()).expect("short");
            let mut message = object.to_ne_bytes().to_vec();
            message.extend(((size << 16) | opcode).to_ne_bytes());
            message.extend(body);
            self.end.write_all(&message).expect("written");
        }

        /// Reads what the far end wrote into the connection's queues, as SDL's reads do for the
        /// plane in a window; the plane's own calls dispatch its queue.
        fn pump(&self) {
            // SAFETY: the live connection; its default queue holds nothing, and the events were
            // written before, so the read does not wait.
            unsafe {
                assert_eq!((self.calls.prepare_read)(self.display), 0);
                assert!((self.calls.read_events)(self.display) >= 0);
            }
        }
    }

    impl Drop for FarEnd {
        fn drop(&mut self) {
            // SAFETY: the connection, whose plane went before it.
            unsafe { (self.calls.disconnect)(self.display) };
        }
    }

    /// A plane made over `far`: asked, its globals listed by the far end, and made at the ready
    /// after their sync's `done`.
    fn made_plane(far: &mut FarEnd) -> WaylandPlane {
        made_plane_listing(far, &[])
    }

    /// A plane made over `far` as `made_plane`'s, the far end listing `more` globals too.
    fn made_plane_listing(far: &mut FarEnd, more: &[(u32, &str, u32)]) -> WaylandPlane {
        let parent = far.parent();
        // SAFETY: the far end's live connection and an object of it, which outlive the plane.
        let mut plane = unsafe { WaylandPlane::new(far.display, parent) };
        assert_eq!(plane.ready(), Poll::Pending);
        assert_eq!(
            far.requests(),
            [
                ("display".to_owned(), GET_REGISTRY),
                ("display".to_owned(), SYNC)
            ]
        );
        assert_eq!(plane.ready(), Poll::Pending, "nothing listed yet");
        let (registry, sync) = (far.id("registry"), far.id("sync"));
        let globals = [
            (1, "wl_compositor", 4),
            (2, "wl_subcompositor", 1),
            (3, "wp_viewporter", 1),
            (4, "zwp_linux_dmabuf_v1", 4),
            (5, "wp_linux_drm_syncobj_manager_v1", 1),
        ];
        for &(name, interface, version) in globals.iter().chain(more) {
            far.event(
                registry,
                0,
                &[Wire::U(name), Wire::S(interface), Wire::U(version)],
            );
        }
        far.event(sync, 0, &[Wire::U(1)]);
        far.pump();
        assert_eq!(plane.ready(), Poll::Ready(Ok(())));
        plane
    }

    /// The plane binds the globals the far end lists once their sync's `done` came (its
    /// registry's and callback's listeners reached through the plane's own pointers, through its
    /// queue's dispatch), and makes its surface over the parent: an empty input region, its
    /// subsurface, desynchronized, its viewport, syncobj surface and feedback, in that order
    #[test]
    fn a_plane_binds_what_the_far_end_lists_and_maps_its_surface() {
        let mut far = FarEnd::new();
        let plane = made_plane(&mut far);
        let named = |n: &str, opcode: u32| (n.to_owned(), opcode);
        assert_eq!(
            far.requests(),
            [
                named("registry", BIND),
                named("registry", BIND),
                named("registry", BIND),
                named("registry", BIND),
                named("registry", BIND),
                named("wl_compositor", CREATE_SURFACE),
                named("wl_compositor", CREATE_REGION),
                named("surface", SET_INPUT_REGION),
                named("region", DESTROY),
                named("wl_subcompositor", GET_SUBSURFACE),
                named("subsurface", SET_DESYNC),
                named("wp_viewporter", GET_VIEWPORT),
                named("wp_linux_drm_syncobj_manager_v1", GET_SYNCOBJ_SURFACE),
                named("zwp_linux_dmabuf_v1", GET_SURFACE_FEEDBACK),
            ]
        );
        drop(plane);
    }

    /// The compositor's feedback for the plane's surface reaches the plane through its queue,
    /// and an import of a format and modifier it does not list is refused at the import's own
    /// call, with no request sent: with no format table, a tranche names no entry
    #[test]
    fn an_import_unlisted_is_refused_at_its_call_site_with_no_request() {
        use std::os::fd::AsFd as _;

        use crate::direct::XRGB8888;
        let mut far = FarEnd::new();
        let mut plane = made_plane(&mut far);
        far.requests();
        let feedback = far.id("feedback");
        let device = ((226_u64 << 8) | 128).to_ne_bytes();
        far.event(feedback, 2, &[Wire::A(&device)]);
        far.event(feedback, 4, &[Wire::A(&device)]);
        far.event(feedback, 5, &[Wire::A(&0_u16.to_ne_bytes())]);
        far.event(feedback, 6, &[Wire::U(0)]);
        far.event(feedback, 3, &[]);
        far.event(feedback, 0, &[]);
        far.pump();
        let published = plane.feedback().cloned().expect("the feedback");
        assert_eq!(published.main_device, (226, 128));
        assert_eq!(published.serial, 1);
        assert_eq!(published.tranches.len(), 1);
        assert!(
            published.tranches[0].formats.is_empty(),
            "no table, no entry"
        );
        let file = memfd(&[0; 8192]);
        let layout = PlaneLayout::single(XRGB8888, 0, (64, 32), (0, 256));
        let refused = plane.import(file.as_fd(), &layout);
        assert!(
            refused
                .as_ref()
                .is_err_and(|why| why.contains("lists no format")),
            "{refused:?}"
        );
        let asked = far.requests();
        assert!(
            asked.is_empty(),
            "nothing asked of the compositor: {asked:?}"
        );
    }

    /// The plane's unmap destroys its subsurface first, which takes its surface off the screen
    /// at once, then its viewport, syncobj surface and feedback, then its surface, sent at once
    #[test]
    fn an_unmap_destroys_the_subsurface_first() {
        let mut far = FarEnd::new();
        let mut plane = made_plane(&mut far);
        far.requests();
        plane.unmap();
        let named = |n: &str| (n.to_owned(), DESTROY);
        assert_eq!(
            far.requests(),
            [
                named("subsurface"),
                named("viewport"),
                named("syncobj_surface"),
                named("feedback"),
                named("surface"),
            ]
        );
    }

    /// The plane's end is sent to the compositor at once: its unmap first, its subsurface before
    /// anything the compositor shows, then the globals it bound that have a destructor, none left
    /// in the client's buffer for SDL's next send
    #[test]
    fn a_dropped_plane_s_unmap_reaches_the_far_end() {
        let mut far = FarEnd::new();
        let plane = made_plane(&mut far);
        far.requests();
        drop(plane);
        let named = |n: &str| (n.to_owned(), DESTROY);
        assert_eq!(
            far.requests(),
            [
                named("subsurface"),
                named("viewport"),
                named("syncobj_surface"),
                named("feedback"),
                named("surface"),
                named("wp_linux_drm_syncobj_manager_v1"),
                named("zwp_linux_dmabuf_v1"),
                named("wp_viewporter"),
                named("wl_subcompositor"),
            ]
        );
    }

    /// A compositor that lists `wp_presentation` has it bound, version 1, its clock taken with the
    /// plane's events, and destroyed at the plane's end; one that lists it not makes the plane
    /// all the same (`made_plane`)
    #[test]
    fn a_listed_presentation_is_bound_its_clock_taken_and_destroyed_at_the_end() {
        let mut far = FarEnd::new();
        let mut plane = made_plane_listing(&mut far, &[(6, "wp_presentation", 2)]);
        let binds = (far.requests().iter())
            .filter(|r| *r == &("registry".to_owned(), BIND))
            .count();
        assert_eq!(binds, 6);
        let presentation = far.id("wp_presentation");
        far.event(presentation, 0, &[Wire::U(1)]);
        far.pump();
        let taken = plane.take_events();
        assert_eq!(taken.events, 1);
        let made = plane.made().expect("made");
        assert!(!made.presentation.is_null());
        assert_eq!(made.events().clock, Some(1));
        drop(plane);
        let ended = far.requests();
        assert!(
            ended.contains(&("wp_presentation".to_owned(), DESTROY)),
            "{ended:?}"
        );
    }

    /// A presented commit counts its time from its commit on the presentation clock; a
    /// discarded one, and an answer of a feedback the plane does not hold, count nothing; an
    /// answered feedback is held no more. The time `presented` gives is its seconds' words and
    /// its nanoseconds, and a clock the compositor names is read where it is one
    #[test]
    fn a_present_counts_its_time_from_its_commit_and_a_discard_counts_nothing() {
        let [a, b, c] = [8, 16, 24].map(std::ptr::without_provenance_mut::<c_void>);
        let mut events = Events {
            presentations: vec![(a, 1_000), (b, 2_000)],
            ..Events::default()
        };
        events.answered(b, None);
        events.answered(a, Some(5_000));
        events.answered(c, Some(9_000));
        events.answered(a, Some(9_000));
        assert!(events.presentations.is_empty());
        assert_eq!(
            events.presented,
            Presented {
                count: 1,
                nanos: 4_000,
                longest: 4_000,
            }
        );
        assert_eq!(presented_at(1, 2, 3), ((1 << 32) | 2) * 1_000_000_000 + 3);
        assert_eq!(presented_at(u32::MAX, u32::MAX, 5), u64::MAX);
        assert!(clock_now(libc::CLOCK_MONOTONIC as u32).is_some());
        assert_eq!(clock_now(u32::MAX), None);
    }

    /// The feedback events of a feedback listing the table's entries `indices`, on the GPU at
    /// (226, 128), then its `done`.
    fn feed(events: &mut Events, indices: &[u16]) {
        let mut device = ((226_u64 << 8) | 128).to_ne_bytes();
        let mut device_array = Array {
            size: 8,
            alloc: 8,
            data: device.as_mut_ptr().cast(),
        };
        let mut bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_ne_bytes()).collect();
        let mut index_array = Array {
            size: bytes.len(),
            alloc: bytes.len(),
            data: bytes.as_mut_ptr().cast(),
        };
        let data = std::ptr::from_mut(events).cast::<c_void>();
        // SAFETY: the events and arrays above, live for the calls.
        unsafe {
            main_device(data, std::ptr::null_mut(), &raw mut device_array);
            tranche_target_device(data, std::ptr::null_mut(), &raw mut device_array);
            tranche_formats(data, std::ptr::null_mut(), &raw mut index_array);
            tranche_done(data, std::ptr::null_mut());
            feedback_done(data, std::ptr::null_mut());
        }
    }

    /// A surface the plane made again after an unmap gets the compositor's feedback afresh,
    /// which is no change of what it takes: its first feedback keeps the serial where it lists
    /// what the last did, and takes the next where it differs; each feedback after it takes the
    /// next, as the compositor sends one again only where what it takes changed
    #[test]
    fn a_remade_surface_s_first_feedback_is_no_change() {
        let mut events = Events {
            table: vec![(1, 0), (1, 5)],
            ..Events::default()
        };
        let serial = |events: &Events| events.feedback.as_ref().map(|f| f.serial);
        feed(&mut events, &[0]);
        assert_eq!(serial(&events), Some(1));
        events.remapped = true;
        feed(&mut events, &[0]);
        assert_eq!(
            serial(&events),
            Some(1),
            "the remade surface's first, the same"
        );
        feed(&mut events, &[0]);
        assert_eq!(serial(&events), Some(2), "sent again: a change");
        events.remapped = true;
        feed(&mut events, &[0, 1]);
        assert_eq!(
            serial(&events),
            Some(3),
            "the remade surface's first, a change"
        );
    }

    /// An import whose memory plane ends past 32 bits is refused, whatever the dma-buf's size:
    /// linux-dmabuf-v1's `add` takes a plane's offset and stride as 32-bit `uint`s, and
    /// `out_of_bounds` is "offset + stride * height goes out of dmabuf bounds"; the first plane
    /// through its last row, the others through their first
    #[test]
    fn an_import_whose_plane_ends_past_32_bits_is_refused() {
        use crate::direct::XRGB8888;
        let big = 8 << 30;
        let tall = PlaneLayout::single(XRGB8888, 0, (16_384, 70_000), (0, 65_536));
        assert!(
            import_refusal(&tall, big, true).is_some(),
            "the first plane's rows"
        );
        let mut far = PlaneLayout::single(XRGB8888, 0, (64, 32), (0, 256));
        far.planes = 2;
        far.parts[1] = (u32::MAX - 10, 100);
        assert!(
            import_refusal(&far, big, true).is_some(),
            "another plane's first row"
        );
        let mut near = far;
        near.parts[1] = (u32::MAX - 100, 100);
        assert_eq!(import_refusal(&near, big, true), None, "up to 32 bits");
    }

    /// An import the compositor would end the connection at is refused before any request:
    /// a format and modifier its feedback does not list (linux-dmabuf-v1's `invalid_format`),
    /// a width or height under 1 or past an `int` (`invalid_dimensions`), no memory plane or
    /// more than four, and a memory plane out of the dma-buf's bounds (`out_of_bounds`): its
    /// offset or one row past the dma-buf, or the first plane's rows past it. One that fits is
    /// not refused
    #[test]
    fn an_import_that_would_end_the_connection_is_refused_before_any_request() {
        use crate::direct::XRGB8888;
        let good = PlaneLayout::single(XRGB8888, 7, (64, 32), (0, 256));
        let size = 256 * 32;
        assert_eq!(import_refusal(&good, size, true), None);
        let two = PlaneLayout {
            planes: 2,
            parts: [(0, 256), (256 * 32, 64), (0, 0), (0, 0)],
            ..good
        };
        assert_eq!(import_refusal(&two, size + 64, true), None);
        let refused = |layout: PlaneLayout, size: u64, listed: bool, what: &str| {
            assert!(import_refusal(&layout, size, listed).is_some(), "{what}");
        };
        refused(good, size, false, "a pair the feedback does not list");
        refused(
            good,
            size - 1,
            true,
            "the first plane's rows one byte past the dma-buf",
        );
        refused(good, 0, true, "an empty dma-buf");
        refused(PlaneLayout { width: 0, ..good }, size, true, "no width");
        refused(PlaneLayout { height: 0, ..good }, size, true, "no height");
        refused(
            PlaneLayout {
                width: 1 << 31,
                ..good
            },
            u64::MAX,
            true,
            "a width past an int",
        );
        refused(
            PlaneLayout {
                height: 1 << 31,
                ..good
            },
            u64::MAX,
            true,
            "a height past an int",
        );
        refused(
            PlaneLayout::single(XRGB8888, 7, (64, 32), (0, 0)),
            size,
            true,
            "no stride",
        );
        refused(
            PlaneLayout::single(XRGB8888, 7, (64, 32), (u32::MAX, 256)),
            size,
            true,
            "an offset past the dma-buf",
        );
        refused(
            PlaneLayout { planes: 0, ..good },
            size,
            true,
            "no memory plane",
        );
        refused(
            PlaneLayout { planes: 5, ..good },
            size,
            true,
            "five memory planes",
        );
        refused(
            two,
            size + 63,
            true,
            "the second plane's row one byte past the dma-buf",
        );
        refused(
            PlaneLayout {
                parts: [(0, 256), (u32::MAX, 64), (0, 0), (0, 0)],
                ..two
            },
            size + 64,
            true,
            "the second plane's offset past the dma-buf",
        );
    }

    /// The viewport's destination is a size the compositor takes: each of its sides 1 to an
    /// `int`'s most, as viewporter's `set_destination` raises `bad_value`, fatal to SDL's
    /// display, at zero or a negative side; another is never set
    #[test]
    fn a_viewport_destination_a_compositor_refuses_is_never_set() {
        assert_eq!(destination((64, 32)), Some((64, 32)));
        assert_eq!(
            destination((1, i32::MAX.unsigned_abs())),
            Some((1, i32::MAX))
        );
        assert_eq!(destination((0, 32)), None);
        assert_eq!(destination((64, 0)), None);
        assert_eq!(destination((1 << 31, 32)), None);
        assert_eq!(destination((64, u32::MAX)), None);
    }

    /// A buffer takes the first slot a forgotten one left, so the plane's slots are no more than
    /// the most buffers it held at once
    #[test]
    fn a_buffer_takes_the_first_slot_a_forgotten_one_left() {
        let mut slots = Vec::new();
        let taken: Vec<usize> = ['a', 'b', 'c'].map(|c| take_slot(&mut slots, c)).to_vec();
        assert_eq!(taken, [0, 1, 2]);
        slots[1] = None;
        slots[0] = None;
        assert_eq!(take_slot(&mut slots, 'd'), 0);
        assert_eq!(take_slot(&mut slots, 'e'), 1);
        assert_eq!(take_slot(&mut slots, 'f'), 3);
        assert_eq!(slots, [Some('d'), Some('e'), Some('c'), Some('f')]);
        for _ in 0..100 {
            let slot = take_slot(&mut slots, 'g');
            slots[slot] = None;
        }
        assert_eq!(slots.len(), 5);
    }

    /// A feedback keeps its first [`TRANCHES_MAX`] tranches, and a tranche its first
    /// [`FORMATS_MAX`] formats however many times they are sent: what the compositor sends is not
    /// trusted, and no more is kept than it could name
    #[test]
    fn a_feedback_keeps_no_more_tranches_or_formats_than_its_bounds() {
        let mut feedback = Feedback::default();
        for n in 0..TRANCHES_MAX + 6 {
            let device = (u32::try_from(n).unwrap(), 0);
            add_tranche(
                &mut feedback,
                Tranche {
                    device,
                    ..Tranche::default()
                },
            );
        }
        assert_eq!(feedback.tranches.len(), TRANCHES_MAX);
        let last = u32::try_from(TRANCHES_MAX - 1).unwrap();
        assert_eq!(feedback.tranches.last().map(|t| t.device), Some((last, 0)));
        let table: Vec<(Fourcc, u64)> = (0..=u16::MAX).map(|i| (u32::from(i), 0)).collect();
        let indices: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_ne_bytes).collect();
        let mut tranche = Tranche::default();
        add_formats(&mut tranche, &table, &indices[..8]);
        add_formats(&mut tranche, &table, &indices);
        add_formats(&mut tranche, &table, &indices);
        assert_eq!(tranche.formats.len(), FORMATS_MAX);
        assert_eq!(
            tranche.formats[..5],
            [(0, 0), (1, 0), (2, 0), (3, 0), (0, 0)]
        );
        assert_eq!(tranche.formats.last(), Some(&(65531, 0)));
    }
}
