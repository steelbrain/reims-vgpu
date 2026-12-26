//! X11 drag-out: the guest's drag leaves through the window as the host's own XDND drag.
//!
//! The launcher stages the guest-drag files in the exchange directory (`crate::drag_out`) and the
//! window takes them while the guest's drag is at an edge of its desktop. The actual drag runs on a
//! small X11 connection of its own on this (the UI) thread: one hidden 1x1 source window, a pointer
//! grab for the life of the drag, and the XDND client messages exchanged with whichever window is
//! under the pointer. While it runs SDL's event loop is held in [`pass`], as Windows' OLE drag holds
//! the UI thread in its modal loop.

use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::{Clock as _, MonoTime};
use reims_vgpu_vulkan::os::OsClock;
use sdl3_sys::everything::SDL_GetTicks;

use super::{
    Atoms, BUTTON_PRESS_MASK, BUTTON_RELEASE_MASK, BUTTON1_MASK, CURRENT_TIME, GRAB_MODE_ASYNC,
    POINTER_MOTION_MASK, PROP_MODE_REPLACE, SELECTION_NOTIFY, SELECTION_REQUEST, XA_ATOM,
    XClientMessageEvent, XDND_VERSION, XEvent, XSelectionEvent, XSelectionRequestEvent, Xlib,
    atoms, property_long, quietly, send_client_message, word, xlib,
};
use crate::drag_out::{Continue, Exchange, LOOK_MS, Pass, Step, Taken, Watch, continue_drag};
use crate::drag_uri;
use crate::env::settings;
use crate::sdl::shell::{each_open, with_shell};

/// How long after Escape the guest's button goes up at the earliest, in ms.
const ESCAPE_MS: u64 = 100;
/// How long a target has to answer `XdndDrop` with `XdndFinished`.
const FINISH_WAIT: Duration = Duration::from_secs(3);
/// How often the drag source looks at the pointer and serves X events.
const POLL: Duration = Duration::from_millis(5);

thread_local! {
    /// The window whose drag the host's took over and whose button is still down in the guest,
    /// and when it goes up, in SDL's ms.
    static LIFT: Cell<Option<(u64, u64)>> = const { Cell::new(None) };
    /// When the UI thread looks at the exchange.
    static WATCH: RefCell<Watch> = RefCell::new(Watch::default());
    /// The request taken and not answered yet, on the UI thread.
    static TAKEN: RefCell<Option<Taken>> = const { RefCell::new(None) };
    /// The source window of the running host drag, for the drop target to ignore its own drag.
    static OUR_SOURCE: Cell<c_ulong> = const { Cell::new(0) };
}

/// Now, on the monotonic clock the library's platform reads.
fn now() -> MonoTime {
    OsClock::new().now_mono()
}

/// Whether `xid` is the source window of the host drag running now, whose own drag must not be
/// dropped back into the VM's windows.
pub(super) fn is_our_source(xid: c_ulong) -> bool {
    xid != 0 && OUR_SOURCE.with(Cell::get) == xid
}

/// The window a drag that may leave the guest is under way in, and whether it is at an edge of
/// the guest's desktop.
fn dragging() -> Option<(u64, bool)> {
    let found = each_open(|shell| {
        let mode = shell
            .window
            .mode()
            .filter(|&(width, height)| width > 0 && height > 0)?;
        (!shell.closed && shell.input.drags() && crate::native::sdl_thread::sdl::on_x11(shell))
            .then(|| {
                let leaving = shell.input.at_outer_edge(shell.layout.image, mode);
                (shell.window.id(), leaving)
            })
    });
    found.first().copied()
}

/// How long the UI thread may wait in SDL, in ms, while a drag that may leave the guest is under
/// way, as a request may come with the pointer still; `None` in every other case, and always with
/// no exchange named.
#[cfg(target_os = "linux")]
pub(crate) fn wait() -> Option<i32> {
    settings().drag_out_dir.as_ref()?;
    dragging().map(|_| i32::try_from(LOOK_MS).unwrap_or(i32::MAX))
}

/// One pass of the UI thread, between its events, over the drag-out's exchange (`crate::drag_out`):
/// it takes a request whose files are ready while the guest's drag is at an edge of its desktop,
/// has a thread look them through and mark them, and once that thread is done and the button still
/// down, with the drag at the edge, runs the host's XDND drag of them. Nothing with no exchange
/// named.
pub(crate) fn pass() {
    let Some(dir) = settings().drag_out_dir.as_deref() else {
        return;
    };
    // A Wayland session has no host drag to start here; a request is told it did not go out.
    let on_x11 = each_open(|shell| Some(crate::native::sdl_thread::sdl::on_x11(shell)))
        .into_iter()
        .any(|on| on);
    if !on_x11 {
        Exchange::new(dir).cancel();
        return;
    }
    let now = unsafe { SDL_GetTicks() };
    if let Some((id, at)) = LIFT.with(Cell::get) {
        if now < at {
            return;
        }
        LIFT.with(|lift| lift.set(None));
        with_shell(id, |shell| {
            shell.input.drag_out_ended();
            shell.flush();
        });
    }
    let exchange = Exchange::new(dir);
    let drag = dragging();
    let (held, leaving) = (drag.is_some(), drag.is_some_and(|(_, leaving)| leaving));
    let look = match WATCH.with_borrow_mut(|watch| watch.pass(held, leaving, now)) {
        Pass::Nothing => false,
        Pass::Cancel => {
            TAKEN.with_borrow(|taken| taken.iter().for_each(Taken::abandon));
            exchange.cancel();
            false
        }
        Pass::Look => true,
    };
    let step = TAKEN.with_borrow(|taken| {
        let taken = taken.as_ref()?;
        Some((taken.generation, taken.step(leaving && button_down())))
    });
    match step {
        Some((_, Step::Wait)) => {}
        Some((generation, step)) => {
            TAKEN.with_borrow_mut(|taken| *taken = None);
            let dropped = match (step, drag) {
                (Step::Drag(files), Some((id, _))) => drag_out(id, &files),
                _ => false,
            };
            exchange.answer(generation, dropped);
        }
        None if look && button_down() => {
            if let Some((generation, paths)) = exchange.take() {
                let done = make_a_pass;
                let taken = Taken::start(generation, dir.to_path_buf(), paths, mark, done);
                TAKEN.with_borrow_mut(|slot| *slot = Some(taken));
            }
        }
        None => {}
    }
}

/// Has the UI thread make another pass after the exchange worker marks the files.
fn make_a_pass() {
    crate::native::sdl_thread::make_a_pass();
}

/// Whether a pointer button the guest saw down is still down on the host; on X11 the server's
/// button mask is asked directly.
fn button_down() -> bool {
    let Some(xlib) = xlib() else {
        return false;
    };
    let Some(display) = open_default() else {
        return false;
    };
    let root = unsafe { (xlib.default_root_window)(display) };
    let mut root_ret = 0;
    let mut child = 0;
    let mut rx = 0;
    let mut ry = 0;
    let mut wx = 0;
    let mut wy = 0;
    let mut mask = 0;
    // SAFETY: our own display connection, root window and local out parameters.
    let ok = unsafe {
        (xlib.query_pointer)(
            display,
            root,
            &mut root_ret,
            &mut child,
            &mut rx,
            &mut ry,
            &mut wx,
            &mut wy,
            &mut mask,
        )
    };
    // SAFETY: our own display connection.
    unsafe {
        (xlib.close_display)(display);
    }
    ok != 0 && mask & BUTTON1_MASK != 0
}

/// Marks `file` as from the internet: Linux file managers keep no per-file zone, so there is
/// nothing to mark; the signature matches the Windows host drag's `mark`.
fn mark(_file: &Path) -> std::io::Result<()> {
    Ok(())
}

/// Opens the display the session names (`$DISPLAY`), if there is one.
fn open_default() -> Option<*mut c_void> {
    let xlib = xlib()?;
    // SAFETY: XOpenDisplay with a null name reads $DISPLAY; the returned handle is closed by the
    // caller.
    let display = unsafe { (xlib.open_display)(std::ptr::null()) };
    (!display.is_null()).then_some(display)
}

/// Has the host drag `files` out of window `id` in the place of the guest's drag, which it ends,
/// the button to go up at a pass after; whether they were dropped on a target that took them.
fn drag_out(id: u64, files: &[PathBuf]) -> bool {
    let Some(window) = with_shell(id, |shell| {
        shell.input.drag_out_starts();
        shell.flush();
        Arc::clone(&shell.window)
    }) else {
        return false;
    };
    let started = unsafe { SDL_GetTicks() };
    log::info!(
        "window {:?}: a drag leaves the guest with {} files",
        window.title(),
        files.len()
    );
    let dropped = x11_drag_files(&window, files);
    log::info!(
        "window {:?}: the drag out of the guest ended: {}",
        window.title(),
        if dropped { "dropped" } else { "cancelled" }
    );
    LIFT.with(|lift| lift.set(Some((id, started.saturating_add(ESCAPE_MS)))));
    dropped
}

/// Runs one XDND drag of `files` on a display connection of its own; whether a target accepted the
/// drop, unless `window` ended first.
fn x11_drag_files(window: &crate::handle::Window, files: &[PathBuf]) -> bool {
    let Some(xlib) = xlib() else {
        return false;
    };
    let Some(display) = open_default() else {
        return false;
    };
    let Some(atoms) = atoms(display) else {
        // SAFETY: our own display connection.
        unsafe {
            (xlib.close_display)(display);
        }
        return false;
    };
    // SAFETY: our own live display connection, closed below after the drag.
    let dropped = unsafe { run_drag(xlib, display, atoms, window, files) };
    // SAFETY: the display connection this function opened.
    unsafe {
        (xlib.close_display)(display);
    }
    dropped
}

/// The XDND drag on `display`, which this function owns until it returns.
///
/// # Safety
///
/// `display` is a live Xlib display on this thread and is not used after this call.
unsafe fn run_drag(
    xlib: &Xlib,
    display: *mut c_void,
    atoms: &Atoms,
    window: &crate::handle::Window,
    files: &[PathBuf],
) -> bool {
    // SAFETY: a live display; the root window belongs to the server.
    let root = unsafe { (xlib.default_root_window)(display) };
    // SAFETY: a live display; the simple window is destroyed before return.
    let source = unsafe { (xlib.create_simple_window)(display, root, -1, -1, 1, 1, 0, 0, 0) };
    if source == 0 {
        return false;
    }
    OUR_SOURCE.with(|source_running| source_running.set(source));
    let uri_list = drag_uri::encode_paths(files);
    let mut dropped = false;
    let mut grabbed = false;
    // SAFETY: every Xlib call below is on the live connection `display` this function owns.
    unsafe {
        if (xlib.set_selection_owner)(display, atoms.dnd_selection, source, CURRENT_TIME) == 0 {
            cleanup_drag(xlib, display, atoms, source, grabbed);
            OUR_SOURCE.with(|source_running| source_running.set(0));
            return false;
        }
        (xlib.flush)(display);
        // The root window is viewable where an unmapped source window is not: an active pointer
        // grab needs a viewable grab window. Its events are reported to this connection as if
        // on root; the loop drains them, and polls the pointer and the keyboard itself.
        //
        // The button press that started the drag may have left another connection of this
        // process (SDL's, for the guest window) holding the server's automatic pointer grab;
        // asking for it here then answers AlreadyGrabbed. The drag does not need a grab of its
        // own: the pointer is polled below, and the button press's implicit grab already keeps
        // the host's motion and release out of other windows until the button goes up.
        let event_mask = c_uint_mask(BUTTON_PRESS_MASK | BUTTON_RELEASE_MASK | POINTER_MOTION_MASK);
        grabbed = (xlib.grab_pointer)(
            display,
            root,
            0,
            event_mask,
            GRAB_MODE_ASYNC,
            GRAB_MODE_ASYNC,
            0,
            0,
            CURRENT_TIME,
        ) == 0;
        let escape = (xlib.keysym_to_keycode)(display, super::XK_ESCAPE);
        let mut target: Option<c_ulong> = None;
        let mut accepted = false;
        let mut dropping = false;
        let mut finished: Option<bool> = None;
        let mut drop_deadline = now();
        let mut last_sent: Option<(c_int, c_int)> = None;
        let mut last_time: Option<MonoTime> = None;
        loop {
            while (xlib.pending)(display) > 0 {
                let mut event = XEvent::zeroed();
                (xlib.next_event)(display, &mut event);
                let kind = *(&event as *const XEvent).cast::<c_int>();
                if kind == SELECTION_REQUEST {
                    let request = &*(&event as *const XEvent).cast::<XSelectionRequestEvent>();
                    serve_selection(xlib, display, atoms, request, uri_list.as_bytes());
                } else if kind == super::CLIENT_MESSAGE {
                    let message = &*(&event as *const XEvent).cast::<XClientMessageEvent>();
                    if message.window != source || message.format != 32 {
                        continue;
                    }
                    if message.message_type == atoms.dnd_status {
                        if target.is_some_and(|target| {
                            c_ulong::try_from(word(message.data[0])).ok() == Some(target)
                        }) {
                            accepted = message.data[1] & 1 != 0;
                        }
                    } else if message.message_type == atoms.dnd_finished {
                        finished = Some(message.data[1] & 1 != 0);
                    }
                }
            }
            if dropping {
                if finished.is_some() || drop_deadline.saturating_duration_since(now()).is_zero() {
                    break;
                }
                std::thread::sleep(POLL);
                continue;
            }
            let mut keys = [0 as c_char; 32];
            (xlib.query_keymap)(display, &mut keys);
            let escape_down =
                escape != 0 && (keys[usize::from(escape) / 8] as u8 & (1u8 << (escape % 8))) != 0;
            let mut root_ret = 0;
            let mut child = 0;
            let mut rx = 0;
            let mut ry = 0;
            let mut wx = 0;
            let mut wy = 0;
            let mut mask = 0;
            let queried = (xlib.query_pointer)(
                display,
                root,
                &mut root_ret,
                &mut child,
                &mut rx,
                &mut ry,
                &mut wx,
                &mut wy,
                &mut mask,
            );
            let button_held = queried != 0 && mask & BUTTON1_MASK != 0;
            let action = continue_drag(escape_down, window.is_closed(), button_held);
            if action != Continue::Drag {
                if let Some(active_target) = target {
                    if action == Continue::Cancel || !accepted {
                        send_leave(xlib, display, atoms, source, active_target);
                    } else {
                        send_drop(xlib, display, atoms, source, active_target);
                        dropping = true;
                        drop_deadline = now().saturating_add(FINISH_WAIT);
                        continue;
                    }
                }
                dropped = finished.unwrap_or(accepted);
                break;
            }
            let under = find_target(xlib, display, atoms, child, source);
            if under != target {
                if let Some(old) = target {
                    send_leave(xlib, display, atoms, source, old);
                }
                accepted = false;
                last_sent = None;
                target = under;
                if let Some(new_target) = target {
                    send_enter(xlib, display, atoms, source, new_target);
                }
            }
            if let Some(active_target) = target {
                let at = now();
                let due = last_time.is_none_or(|then| {
                    at.saturating_duration_since(then) >= Duration::from_millis(40)
                });
                let moved = last_sent != Some((rx, ry));
                if due || moved {
                    send_position(xlib, display, atoms, source, active_target, rx, ry);
                    last_sent = Some((rx, ry));
                    last_time = Some(at);
                }
            }
            std::thread::sleep(POLL);
        }
        if dropping {
            dropped = finished.unwrap_or(accepted);
        }
        cleanup_drag(xlib, display, atoms, source, grabbed);
    }
    OUR_SOURCE.with(|source_running| source_running.set(0));
    dropped
}

/// The X11 event mask bits as `XGrabPointer` takes them.
fn c_uint_mask(mask: c_long) -> c_uint {
    c_uint::try_from(mask).unwrap_or(c_uint::MAX)
}

/// Ends the source's selection ownership, pointer grab and source window.
///
/// # Safety
///
/// `display` is a live Xlib display on this thread.
unsafe fn cleanup_drag(
    xlib: &Xlib,
    display: *mut c_void,
    atoms: &Atoms,
    source: c_ulong,
    grabbed: bool,
) {
    // SAFETY: live display and the source window this drag made.
    unsafe {
        quietly(xlib, display, || {
            if grabbed {
                (xlib.ungrab_pointer)(display, CURRENT_TIME);
            }
            (xlib.set_selection_owner)(display, atoms.dnd_selection, 0, CURRENT_TIME);
            (xlib.destroy_window)(display, source);
            (xlib.flush)(display);
        });
    }
}

/// The window under the pointer (the immediate root child `child` or one of its descendants) that
/// is XDND-aware, not this drag's source and not one of this process's own windows.
///
/// # Safety
///
/// `display` is a live Xlib display on this thread.
unsafe fn find_target(
    xlib: &Xlib,
    display: *mut c_void,
    atoms: &Atoms,
    child: c_ulong,
    source: c_ulong,
) -> Option<c_ulong> {
    if child == 0 || child == source {
        return None;
    }
    let own_pid = c_long::from(std::process::id());
    let mut current = child;
    for _ in 0..16 {
        if current == 0 || current == source {
            return None;
        }
        // SAFETY: a live display and a window id the server gave.
        let version = unsafe { property_long(xlib, display, current, atoms.dnd_aware) };
        if version.is_some_and(|version| version >= 1) {
            // SAFETY: as above.
            if unsafe { property_long(xlib, display, current, atoms.net_wm_pid) } == Some(own_pid) {
                return None;
            }
            return Some(current);
        }
        let mut root_ret = 0;
        let mut next_child = 0;
        let mut rx = 0;
        let mut ry = 0;
        let mut wx = 0;
        let mut wy = 0;
        let mut mask = 0;
        // SAFETY: live display and a live window id; all outputs are locals.
        let ok = unsafe {
            (xlib.query_pointer)(
                display,
                current,
                &mut root_ret,
                &mut next_child,
                &mut rx,
                &mut ry,
                &mut wx,
                &mut wy,
                &mut mask,
            )
        };
        if ok == 0 || next_child == 0 {
            return None;
        }
        current = next_child;
    }
    None
}

/// Sends `XdndEnter` to `target` offering only `text/uri-list`.
///
/// # Safety
///
/// `display` is a live Xlib display on this thread.
unsafe fn send_enter(
    xlib: &Xlib,
    display: *mut c_void,
    atoms: &Atoms,
    source: c_ulong,
    target: c_ulong,
) {
    let version = i64::try_from(XDND_VERSION << 24).unwrap_or(5 << 24);
    let mut message = XClientMessageEvent::new(
        target,
        atoms.dnd_enter,
        display,
        [
            c_long::try_from(source).unwrap_or(0),
            c_long::try_from(version).unwrap_or(5 << 24),
            c_long::try_from(atoms.uri_list).unwrap_or(0),
            0,
            0,
        ],
    );
    // SAFETY: live display and target window; client message is valid for the call.
    unsafe { send_client_message(xlib, display, target, &mut message) };
}

/// Sends `XdndPosition` for root coordinates `(x, y)` to `target`.
///
/// # Safety
///
/// `display` is a live Xlib display on this thread.
unsafe fn send_position(
    xlib: &Xlib,
    display: *mut c_void,
    atoms: &Atoms,
    source: c_ulong,
    target: c_ulong,
    x: c_int,
    y: c_int,
) {
    let packed = (c_long::from(x & 0xffff) << 16) | c_long::from(y & 0xffff);
    let mut message = XClientMessageEvent::new(
        target,
        atoms.dnd_position,
        display,
        [
            c_long::try_from(source).unwrap_or(0),
            0,
            packed,
            c_long::try_from(CURRENT_TIME).unwrap_or(0),
            c_long::try_from(atoms.dnd_action_copy).unwrap_or(0),
        ],
    );
    // SAFETY: live display and target window; client message is valid for the call.
    unsafe { send_client_message(xlib, display, target, &mut message) };
}

/// Sends `XdndLeave` to `target`.
///
/// # Safety
///
/// `display` is a live Xlib display on this thread.
unsafe fn send_leave(
    xlib: &Xlib,
    display: *mut c_void,
    atoms: &Atoms,
    source: c_ulong,
    target: c_ulong,
) {
    let mut message = XClientMessageEvent::new(
        target,
        atoms.dnd_leave,
        display,
        [c_long::try_from(source).unwrap_or(0), 0, 0, 0, 0],
    );
    // SAFETY: live display and target window; client message is valid for the call.
    unsafe { send_client_message(xlib, display, target, &mut message) };
}

/// Sends `XdndDrop` to `target`.
///
/// # Safety
///
/// `display` is a live Xlib display on this thread.
unsafe fn send_drop(
    xlib: &Xlib,
    display: *mut c_void,
    atoms: &Atoms,
    source: c_ulong,
    target: c_ulong,
) {
    let mut message = XClientMessageEvent::new(
        target,
        atoms.dnd_drop,
        display,
        [
            c_long::try_from(source).unwrap_or(0),
            0,
            c_long::try_from(CURRENT_TIME).unwrap_or(0),
            0,
            0,
        ],
    );
    // SAFETY: live display and target window; client message is valid for the call.
    unsafe { send_client_message(xlib, display, target, &mut message) };
}

/// Serves one target's `SelectionRequest` for the dragged files.
///
/// # Safety
///
/// `display` is a live Xlib display on this thread; `request` is a live SelectionRequest event.
unsafe fn serve_selection(
    xlib: &Xlib,
    display: *mut c_void,
    atoms: &Atoms,
    request: &XSelectionRequestEvent,
    uri_list: &[u8],
) {
    let property = if request.property == 0 {
        request.target
    } else {
        request.property
    };
    let mut served = false;
    // SAFETY: live display and the requestor window the source event named; XChangeProperty copies
    // the bytes during the call.
    unsafe {
        quietly(xlib, display, || {
            if request.selection == atoms.dnd_selection && request.target == atoms.uri_list {
                (xlib.change_property)(
                    display,
                    request.requestor,
                    property,
                    atoms.uri_list,
                    8,
                    PROP_MODE_REPLACE,
                    uri_list.as_ptr(),
                    c_int::try_from(uri_list.len()).unwrap_or(c_int::MAX),
                );
                served = true;
            } else if request.selection == atoms.dnd_selection && request.target == atoms.targets {
                let targets = [
                    c_long::try_from(atoms.targets).unwrap_or(0),
                    c_long::try_from(atoms.uri_list).unwrap_or(0),
                ];
                (xlib.change_property)(
                    display,
                    request.requestor,
                    property,
                    XA_ATOM,
                    32,
                    PROP_MODE_REPLACE,
                    targets.as_ptr().cast::<u8>(),
                    2,
                );
                served = true;
            }
        });
    }
    let mut notify = XSelectionEvent {
        kind: SELECTION_NOTIFY,
        serial: 0,
        send_event: 1,
        display,
        requestor: request.requestor,
        selection: request.selection,
        target: request.target,
        property: if served { property } else { 0 },
        time: request.time,
    };
    // SAFETY: live display and requestor window; SelectionNotify is valid for the call.
    unsafe {
        quietly(xlib, display, || {
            (xlib.send_event)(
                display,
                request.requestor,
                0,
                0,
                (&mut notify as *mut XSelectionEvent).cast::<XEvent>(),
            );
            (xlib.flush)(display);
        });
    }
}
