//! The X11 XDND drop target of each guest window: live drag events to the launcher's bridge.
//!
//! The target keeps the same shape as Windows' OLE one (`native/windows/drop.rs`): files enter,
//! move over the window, leave or drop, each reported through `crate::host_drag`, and the source is
//! told a copy while the pointer is over the guest image. On X11 the dragged paths are read at
//! enter through the `XdndSelection` selection, so the guest's native drag can begin before the host
//! lets go, exactly as Windows' `CF_HDROP` target does.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_int, c_long, c_ulong, c_void};

use sdl3_sys::everything::SDL_Window;

use super::{
    ANY_PROPERTY_TYPE, Atoms, CURRENT_TIME, PROP_MODE_REPLACE, SELECTION_NOTIFY, XA_ATOM,
    XClientMessageEvent, XSelectionEvent, Xlib, atoms, quietly, send_client_message, word,
    x11_window, xlib,
};
use crate::drag_uri;
use crate::env::{HostDragToken, settings};
use crate::host_drag::{
    DragPhase, DropSessions, HostDragEvent, HostDragUrl, offered, parse_host_drag_url, post,
};
use crate::sdl::shell;

/// The most host files one XDND drag may carry.
const PATHS_MAX: usize = 64;

/// One live host drag over a guest window.
struct Active {
    /// The drag's session number; 0 for a drag that carries no accepted URI list.
    session: u64,
    /// The source's window id, to address XDND replies to.
    source: c_ulong,
    /// The source's XDND version.
    version: c_ulong,
    /// Whether the source offers `text/uri-list` and the drag is still acceptable.
    accepted: bool,
    /// Whether the drag turned out invalid (unreadable or malformed selection).
    invalid: bool,
    /// Whether a `SelectionNotify` for this drag's selection request is still pending.
    selection_pending: bool,
    /// The dragged host paths, once read from the selection.
    paths: Option<Vec<String>>,
    /// The last position reported by `XdndPosition`: `(display_index, norm_x, norm_y, in_image)`.
    position: (u32, f64, f64, bool),
    /// Whether the enter event was posted to the launcher.
    enter_posted: bool,
    /// The source dropped while its selection was still being read: finish once the paths come.
    drop_pending: bool,
}

/// One guest window's XDND drop target.
struct Target {
    window_id: u64,
    xid: c_ulong,
    display: *mut c_void,
    url: HostDragUrl,
    token: Option<HostDragToken>,
    sessions: DropSessions,
    active: Option<Active>,
}

thread_local! {
    /// The guest windows' targets, on the UI thread, by their X11 window ids.
    static TARGETS: RefCell<HashMap<c_ulong, Target>> = RefCell::new(HashMap::new());
}

/// Registers SDL's window as an XDND drop target when a live host-drag endpoint is configured.
///
/// # Safety
///
/// On the UI thread, `sdl` an open SDL window of this thread.
pub(crate) unsafe fn install(sdl: *mut SDL_Window, window_id: u64) {
    let Some(url) = settings()
        .host_drag_url
        .as_deref()
        .and_then(parse_host_drag_url)
    else {
        return;
    };
    let Some(xlib) = xlib() else {
        return;
    };
    // SAFETY: SDL's window on this thread (the caller's promise).
    let Some((display, xid)) = (unsafe { x11_window(sdl) }) else {
        return;
    };
    let Some(atoms) = atoms(display) else {
        return;
    };
    let version: c_ulong = super::XDND_VERSION;
    // SAFETY: a live display and window; XdndAware is an atom property of one 32-bit item.
    unsafe {
        quietly(xlib, display, || {
            (xlib.change_property)(
                display,
                xid,
                atoms.dnd_aware,
                XA_ATOM,
                32,
                PROP_MODE_REPLACE,
                (&version as *const c_ulong).cast::<u8>(),
                1,
            );
            (xlib.flush)(display);
        });
    }
    TARGETS.with_borrow_mut(|targets| {
        targets.insert(
            xid,
            Target {
                window_id,
                xid,
                display,
                url,
                token: settings().host_drag_token.clone(),
                sessions: DropSessions::new(),
                active: None,
            },
        );
    });
}

/// Removes SDL's window's drop target and ends any drag over it with a leave.
///
/// # Safety
///
/// On the UI thread, while the window still lives.
pub(crate) unsafe fn remove(sdl: *mut SDL_Window) {
    // SAFETY: SDL's window on this thread (the caller's promise).
    let Some((display, xid)) = (unsafe { x11_window(sdl) }) else {
        return;
    };
    let Some(mut target) = TARGETS.with_borrow_mut(|targets| targets.remove(&xid)) else {
        return;
    };
    if let Some(active) = target.active.take()
        && active.enter_posted
        && active.session != 0
    {
        post_phase(&target, active.session, DragPhase::Leave);
    }
    if let (Some(xlib), Some(atoms)) = (xlib(), atoms(display)) {
        // SAFETY: the window still lives on this thread; delete our awareness property.
        unsafe {
            quietly(xlib, display, || {
                (xlib.delete_property)(display, xid, atoms.dnd_aware);
                (xlib.flush)(display);
            });
        }
    }
}

/// Five client-message data words from signed values.
fn words(values: [i64; 5]) -> [c_long; 5] {
    values.map(|value| c_long::try_from(value).unwrap_or(0))
}

/// The events of an XDND source on a target window; whether this hook consumed the event.
///
/// # Safety
///
/// `event` is an Xlib `XEvent` SDL's X11 hook received on the UI thread.
pub(crate) unsafe fn event(event: *const c_void) -> bool {
    // SAFETY: every XEvent member starts with its type.
    let kind = unsafe { *event.cast::<c_int>() };
    if kind != super::CLIENT_MESSAGE && kind != SELECTION_NOTIFY {
        return false;
    }
    // SAFETY: both ClientMessage and SelectionNotify start with type, serial, send_event and
    // display at the same offsets.
    let display = unsafe { (*event.cast::<XClientMessageEvent>()).display };
    let Some(xlib) = xlib() else {
        return false;
    };
    let Some(atoms) = atoms(display) else {
        return false;
    };
    if kind == SELECTION_NOTIFY {
        // SAFETY: SelectionNotify's layout, for an event whose type is SELECTION_NOTIFY.
        let notify = unsafe { &*event.cast::<XSelectionEvent>() };
        if notify.selection != atoms.dnd_selection || notify.target != atoms.uri_list {
            return false;
        }
        return TARGETS.with_borrow_mut(|targets| {
            let Some(target) = targets.get_mut(&notify.requestor) else {
                return false;
            };
            if target
                .active
                .as_ref()
                .is_none_or(|active| !active.selection_pending || active.source == 0)
            {
                return false;
            }
            read_selection(xlib, target, atoms, notify.property == 0);
            true
        });
    }
    // SAFETY: ClientMessage's layout, for an event whose type is CLIENT_MESSAGE.
    let message = unsafe { &*event.cast::<XClientMessageEvent>() };
    if message.format != 32
        || (message.message_type != atoms.dnd_enter
            && message.message_type != atoms.dnd_position
            && message.message_type != atoms.dnd_leave
            && message.message_type != atoms.dnd_drop)
    {
        return false;
    }
    TARGETS.with_borrow_mut(|targets| {
        let Some(target) = targets.get_mut(&message.window) else {
            return false;
        };
        let source = c_ulong::try_from(word(message.data[0])).unwrap_or(0);
        if message.message_type == atoms.dnd_enter {
            on_enter(xlib, atoms, target, source, message);
        } else if message.message_type == atoms.dnd_position {
            on_position(xlib, atoms, target, source, message);
        } else if message.message_type == atoms.dnd_leave {
            on_leave(target, source);
        } else {
            on_drop(xlib, atoms, target, source);
        }
        true
    })
}

/// Reports one phase of `session` to the launcher, with its place and files.
fn post_event(
    target: &Target,
    session: u64,
    phase: DragPhase,
    (display_index, norm_x, norm_y, in_image): (u32, f64, f64, bool),
    paths: Vec<String>,
) {
    post(
        target.url.clone(),
        target.token.clone(),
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

/// Reports `phase` with an empty place and no files.
fn post_phase(target: &Target, session: u64, phase: DragPhase) {
    post_event(target, session, phase, (0, 0.0, 0.0, false), Vec::new());
}

/// Reads atom words from `window`'s property `atom`.
///
/// # Safety
///
/// `display` is a live Xlib display on this thread.
unsafe fn atom_list(
    xlib: &Xlib,
    display: *mut c_void,
    window: c_ulong,
    atom: c_ulong,
) -> Vec<c_ulong> {
    let mut actual_type = 0;
    let mut actual_format = 0;
    let mut nitems = 0;
    let mut bytes_after = 0;
    let mut data: *mut u8 = std::ptr::null_mut();
    // SAFETY: a live display and a source window id; Xlib allocates `data`, freed below.
    let status = unsafe {
        quietly(xlib, display, || {
            (xlib.get_window_property)(
                display,
                window,
                atom,
                0,
                64,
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
    let mut out = Vec::new();
    if status == 0 && actual_format == 32 && !data.is_null() {
        let count = usize::try_from(nitems).unwrap_or(0).min(64);
        // SAFETY: format 32 returns an array of `long`s of `nitems` entries.
        let values = unsafe { std::slice::from_raw_parts(data.cast::<c_long>(), count) };
        out.extend(
            values
                .iter()
                .filter_map(|&value| c_ulong::try_from(word(value)).ok()),
        );
    }
    if !data.is_null() {
        // SAFETY: Xlib's allocation returned by XGetWindowProperty.
        unsafe {
            (xlib.free)(data.cast());
        }
    }
    out
}

/// Whether a drag source's advertised types include `text/uri-list`.
///
/// # Safety
///
/// `display` is a live Xlib display on this thread.
unsafe fn accepts_uri_list(
    xlib: &Xlib,
    display: *mut c_void,
    source: c_ulong,
    message: &XClientMessageEvent,
    atoms: &Atoms,
) -> bool {
    if word(message.data[1]) & 1 != 0 {
        return unsafe { atom_list(xlib, display, source, atoms.dnd_type_list) }
            .contains(&atoms.uri_list);
    }
    (2..5).any(|index| c_ulong::try_from(word(message.data[index])).ok() == Some(atoms.uri_list))
}

/// The pointer's normalized place over `target`'s image for root coordinates `(root_x, root_y)`.
///
/// # Safety
///
/// `display` is a live Xlib display on this thread; the target window is still alive.
unsafe fn pointer_place(
    xlib: &Xlib,
    display: *mut c_void,
    target: &Target,
    root_x: c_int,
    root_y: c_int,
) -> (u32, f64, f64, bool) {
    // SAFETY: a live display; the root window belongs to the server.
    let root = unsafe { (xlib.default_root_window)(display) };
    let (mut x, mut y, mut child) = (0, 0, 0);
    // SAFETY: a live display and window; XTranslateCoordinates writes only these locals.
    let mapped = unsafe {
        quietly(xlib, display, || {
            (xlib.translate_coordinates)(
                display, root, target.xid, root_x, root_y, &mut x, &mut y, &mut child,
            )
        })
    };
    if mapped == 0 {
        return (0, 0.0, 0.0, false);
    }
    shell::drag_point(target.window_id, (f64::from(x), f64::from(y)))
        .unwrap_or((0, 0.0, 0.0, false))
}

/// Sends `XdndFinished` to `source`, with whether the drop was accepted.
fn finish(
    xlib: &Xlib,
    display: *mut c_void,
    atoms: &Atoms,
    target_xid: c_ulong,
    source: c_ulong,
    version: c_ulong,
    accepted: bool,
) {
    let action = if accepted { atoms.dnd_action_copy } else { 0 };
    let mut reply = XClientMessageEvent::new(
        source,
        atoms.dnd_finished,
        display,
        words([
            i64::try_from(target_xid).unwrap_or(0),
            i64::from(accepted),
            i64::try_from(action).unwrap_or(0),
            0,
            0,
        ]),
    );
    if version < 5 {
        reply.data[1] = 0;
        reply.data[2] = 0;
    }
    // SAFETY: live display and the source window that sent us the drag.
    unsafe { send_client_message(xlib, display, source, &mut reply) };
}

/// An `XdndEnter` from `source`.
fn on_enter(
    xlib: &Xlib,
    atoms: &Atoms,
    target: &mut Target,
    source: c_ulong,
    message: &XClientMessageEvent,
) {
    if let Some(active) = target.active.take() {
        if active.enter_posted && active.session != 0 {
            post_phase(target, active.session, DragPhase::Leave);
        }
        if active.session != 0 {
            target.sessions.leave();
        }
    }
    let version = c_ulong::try_from(word(message.data[1]) >> 24).unwrap_or(1);
    let accepted = !super::source::is_our_source(source)
        && unsafe { accepts_uri_list(xlib, target.display, source, message, atoms) };
    if !accepted {
        target.active = Some(Active {
            session: 0,
            source,
            version,
            accepted: false,
            invalid: true,
            selection_pending: false,
            paths: None,
            position: (0, 0.0, 0.0, false),
            enter_posted: false,
            drop_pending: false,
        });
        return;
    }
    let (session, replaced) = target.sessions.enter();
    if let Some(old) = replaced {
        post_phase(target, old, DragPhase::Leave);
    }
    target.active = Some(Active {
        session,
        source,
        version,
        accepted: true,
        invalid: false,
        selection_pending: true,
        paths: None,
        position: (0, 0.0, 0.0, false),
        enter_posted: false,
        drop_pending: false,
    });
    // SAFETY: live display, the source owns XdndSelection, and the requestor window lives.
    unsafe {
        quietly(xlib, target.display, || {
            (xlib.convert_selection)(
                target.display,
                atoms.dnd_selection,
                atoms.uri_list,
                atoms.data_property,
                target.xid,
                CURRENT_TIME,
            );
            (xlib.flush)(target.display);
        });
    }
}

/// An `XdndPosition` from `source`.
fn on_position(
    xlib: &Xlib,
    atoms: &Atoms,
    target: &mut Target,
    source: c_ulong,
    message: &XClientMessageEvent,
) {
    let packed = word(message.data[2]);
    let root_x = c_int::try_from((packed >> 16) & 0xffff).unwrap_or(0);
    let root_y = c_int::try_from(packed & 0xffff).unwrap_or(0);
    let place = unsafe { pointer_place(xlib, target.display, target, root_x, root_y) };
    let Some(active) = target.active.as_mut() else {
        return;
    };
    if active.source != source {
        return;
    }
    active.position = place;
    let (_, _, _, in_image) = place;
    let offer = active.accepted
        && !active.invalid
        && active.session != 0
        && offered(active.session, in_image);
    let mut report = None;
    if active.accepted && !active.invalid && !active.enter_posted {
        if let Some(paths) = active.paths.clone() {
            active.enter_posted = true;
            report = Some((active.session, DragPhase::Enter, place, paths));
        }
    } else if active.enter_posted {
        report = Some((active.session, DragPhase::Over, place, Vec::new()));
    }
    if let Some((session, phase, place, paths)) = report {
        post_event(target, session, phase, place, paths);
    }
    let mut reply = XClientMessageEvent::new(
        source,
        atoms.dnd_status,
        target.display,
        words([
            i64::try_from(target.xid).unwrap_or(0),
            i64::from(offer),
            0,
            0,
            i64::try_from(if offer { atoms.dnd_action_copy } else { 0 }).unwrap_or(0),
        ]),
    );
    // SAFETY: live display and the source window that sent us this drag.
    unsafe { send_client_message(xlib, target.display, source, &mut reply) };
}

/// An `XdndLeave` from `source`.
fn on_leave(target: &mut Target, source: c_ulong) {
    if target
        .active
        .as_ref()
        .is_none_or(|active| active.source != source)
    {
        return;
    }
    let active = target.active.take();
    if let Some(active) = active
        && active.enter_posted
        && active.session != 0
    {
        post_phase(target, active.session, DragPhase::Leave);
    }
    target.sessions.leave();
}

/// An `XdndDrop` from `source`.
fn on_drop(xlib: &Xlib, atoms: &Atoms, target: &mut Target, source: c_ulong) {
    let Some(active) = target.active.take() else {
        finish(xlib, target.display, atoms, target.xid, source, 1, false);
        return;
    };
    if active.source != source {
        target.active = Some(active);
        return;
    }
    if !active.accepted || active.invalid {
        target.sessions.drop_active();
        finish(
            xlib,
            target.display,
            atoms,
            target.xid,
            source,
            active.version,
            false,
        );
        return;
    }
    if active.paths.is_none() && active.selection_pending {
        // The selection answer is still on its way; finish once it arrives (or fails).
        let mut pending = active;
        pending.drop_pending = true;
        target.active = Some(pending);
        return;
    }
    let Some(paths) = active.paths else {
        target.sessions.drop_active();
        finish(
            xlib,
            target.display,
            atoms,
            target.xid,
            source,
            active.version,
            false,
        );
        return;
    };
    if active.session == 0 || !offered(active.session, active.position.3) {
        if active.enter_posted {
            post_phase(target, active.session, DragPhase::Leave);
        }
        target.sessions.drop_active();
        finish(
            xlib,
            target.display,
            atoms,
            target.xid,
            source,
            active.version,
            false,
        );
        return;
    }
    if !active.enter_posted {
        post_event(
            target,
            active.session,
            DragPhase::Enter,
            active.position,
            paths,
        );
    }
    post_event(
        target,
        active.session,
        DragPhase::Drop,
        active.position,
        Vec::new(),
    );
    target.sessions.drop_active();
    finish(
        xlib,
        target.display,
        atoms,
        target.xid,
        source,
        active.version,
        true,
    );
}

/// Reads the dragged `text/uri-list` after `SelectionNotify` and advances the drag: reports enter
/// (and a pending drop) on success, or refuses the drag on failure.
fn read_selection(xlib: &Xlib, target: &mut Target, atoms: &Atoms, property_absent: bool) {
    let mut actual_type = 0;
    let mut actual_format = 0;
    let mut nitems = 0;
    let mut bytes_after = 0;
    let mut data: *mut u8 = std::ptr::null_mut();
    let status = if property_absent {
        1
    } else {
        // SAFETY: live display, the requestor window, and Xlib allocates `data`.
        unsafe {
            quietly(xlib, target.display, || {
                (xlib.get_window_property)(
                    target.display,
                    target.xid,
                    atoms.data_property,
                    0,
                    super::PROPERTY_LONGS,
                    1,
                    ANY_PROPERTY_TYPE,
                    &mut actual_type,
                    &mut actual_format,
                    &mut nitems,
                    &mut bytes_after,
                    &mut data,
                )
            })
        }
    };
    let paths = if status == 0 && actual_format == 8 && !data.is_null() && bytes_after == 0 {
        let len = usize::try_from(nitems).unwrap_or(0);
        // SAFETY: format 8 returns `nitems` bytes in Xlib's allocation.
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        let paths = drag_uri::parse_paths(bytes, PATHS_MAX);
        (!paths.is_empty()).then_some(paths)
    } else {
        None
    };
    if !data.is_null() {
        // SAFETY: Xlib's allocation returned by XGetWindowProperty.
        unsafe {
            (xlib.free)(data.cast());
        }
    }
    let mut enter = None;
    let mut leave = None;
    let mut drop_ready = false;
    let mut drop_failed = false;
    {
        let Some(active) = target.active.as_mut() else {
            return;
        };
        active.selection_pending = false;
        match paths {
            Some(paths) => {
                active.paths = Some(paths.clone());
                if !active.enter_posted {
                    active.enter_posted = true;
                    enter = Some((active.session, active.position, paths));
                }
                drop_ready = active.drop_pending;
            }
            None => {
                active.invalid = true;
                if active.enter_posted && active.session != 0 {
                    active.enter_posted = false;
                    leave = Some(active.session);
                }
                drop_failed = active.drop_pending;
            }
        }
    }
    if let Some((session, position, paths)) = enter {
        post_event(target, session, DragPhase::Enter, position, paths);
    }
    if let Some(session) = leave {
        post_phase(target, session, DragPhase::Leave);
    }
    if drop_ready {
        let Some(active) = target.active.take() else {
            return;
        };
        let taken = active.session != 0 && offered(active.session, active.position.3);
        if taken {
            post_event(
                target,
                active.session,
                DragPhase::Drop,
                active.position,
                Vec::new(),
            );
        } else if active.session != 0 {
            post_phase(target, active.session, DragPhase::Leave);
        }
        target.sessions.drop_active();
        finish(
            xlib,
            target.display,
            atoms,
            target.xid,
            active.source,
            active.version,
            taken,
        );
    } else if drop_failed {
        let Some(active) = target.active.take() else {
            return;
        };
        target.sessions.drop_active();
        finish(
            xlib,
            target.display,
            atoms,
            target.xid,
            active.source,
            active.version,
            false,
        );
    }
}
