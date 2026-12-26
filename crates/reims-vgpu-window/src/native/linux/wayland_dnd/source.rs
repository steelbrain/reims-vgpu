//! Wayland drag-out: the guest's drag leaves through the window as the host's own drag.
//!
//! The launcher stages the guest-drag files in the exchange directory (`crate::drag_out`) and the
//! window takes them while the guest's drag is at an edge of its desktop. Unlike X11's blocking
//! XDND source loop, Wayland's drag runs in the compositor: `wl_data_device.start_drag` starts it
//! with the pointer press serial captured from the seat's pointer, and its source events (a
//! target's `send`, `cancelled`, `dnd_finished`) arrive on this module's queue in later UI passes.
//! While it runs, SDL's own drop events are off, so a drop back onto the VM's own window is
//! refused rather than taken as a host drag-in.

use std::cell::{Cell, RefCell};
use std::ffi::{CStr, c_char, c_void};
use std::io::ErrorKind;
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use reims_vgpu_vulkan::core::work::spawn_named;
use reims_vgpu_vulkan::os::OsThreads;
use sdl3_sys::everything::SDL_GetTicks;

use super::{ACTION_COPY, MARSHAL_DESTROY, SOURCE_DESTROY, URI_LIST_BYTES, WaylandDnd};
use crate::drag_out::{Exchange, LOOK_MS, Pass, Step, Taken, Watch};
use crate::drag_uri;
use crate::env::settings;
use crate::host_drag::parse_host_drag_url;
use crate::sdl::shell::{each_open, with_shell};

/// How long after the host drag ends the guest's button goes up, in ms.
const ESCAPE_MS: u64 = 100;
/// How long a host drag may run before it is cancelled, in ms.
const OUT_MAX_MS: u64 = 60_000;
/// The stack of a thread writing a `text/uri-list` payload, in bytes.
const STACK: usize = 1024 * 1024;

thread_local! {
    /// The window whose drag the host's took over and whose button is still down in the guest,
    /// and when it goes up, in SDL's ms.
    static LIFT: Cell<Option<(u64, u64)>> = const { Cell::new(None) };
    /// When the UI thread looks at the exchange.
    static WATCH: RefCell<Watch> = RefCell::new(Watch::default());
    /// The request taken and not answered yet, on the UI thread.
    static TAKEN: RefCell<Option<Taken>> = const { RefCell::new(None) };
}

/// One host drag out of a guest window, from `start_drag` until the compositor or target ends it.
pub(super) struct Outgoing {
    pub(super) generation: u64,
    pub(super) window_id: u64,
    pub(super) source: *mut c_void,
    pub(super) uri_list: String,
    pub(super) done: Option<bool>,
    pub(super) action: u32,
    pub(super) drop_performed: bool,
    pub(super) started: u64,
}

#[repr(C)]
pub(super) struct SourceListener {
    target: unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char),
    send: unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char, i32),
    cancelled: unsafe extern "C" fn(*mut c_void, *mut c_void),
    dnd_drop_performed: unsafe extern "C" fn(*mut c_void, *mut c_void),
    dnd_finished: unsafe extern "C" fn(*mut c_void, *mut c_void),
    action: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

/// A target accepted an offered MIME type (or none): no action needed here.
unsafe extern "C" fn source_target(_data: *mut c_void, _source: *mut c_void, _mime: *const c_char) {
}

/// A target asked for the dragged data over `fd`: write `text/uri-list` off the UI thread.
unsafe extern "C" fn source_send(
    _data: *mut c_void,
    source: *mut c_void,
    mime: *const c_char,
    fd: i32,
) {
    let wanted = !mime.is_null()
        // SAFETY: the event's MIME string lives for the callback.
        && unsafe { CStr::from_ptr(mime) }
            .to_bytes()
            .eq_ignore_ascii_case(URI_LIST_BYTES);
    let payload = if wanted {
        super::with_dnd_mut(|dnd| {
            dnd.outgoing
                .as_ref()
                .filter(|out| out.source == source)
                .map(|out| out.uri_list.clone().into_bytes())
        })
        .flatten()
    } else {
        None
    };
    if let Some(bytes) = payload {
        spawn_named(&OsThreads::new(), "reims-vgpu.drag-uri", STACK, move || {
            write_fd(fd, &bytes)
        });
    } else {
        // SAFETY: the event hands the file over; this source has nothing for it.
        unsafe { libc::close(fd) };
    }
}

/// The drag ended without a drop.
unsafe extern "C" fn source_cancelled(_data: *mut c_void, source: *mut c_void) {
    super::with_dnd_mut(|dnd| {
        if let Some(out) = dnd.outgoing.as_mut()
            && out.source == source
            && out.done.is_none()
        {
            out.done = Some(false);
        }
    });
}

/// The physical drop happened; the target's finish or cancel follows.
unsafe extern "C" fn source_drop_performed(_data: *mut c_void, source: *mut c_void) {
    super::with_dnd_mut(|dnd| {
        if let Some(out) = dnd.outgoing.as_mut()
            && out.source == source
        {
            out.drop_performed = true;
        }
    });
}

/// The target finished the drag: the files were taken.
unsafe extern "C" fn source_finished(_data: *mut c_void, source: *mut c_void) {
    super::with_dnd_mut(|dnd| {
        if let Some(out) = dnd.outgoing.as_mut()
            && out.source == source
            && out.done.is_none()
        {
            out.done = Some(true);
        }
    });
}

/// The selected action changed.
unsafe extern "C" fn source_action(_data: *mut c_void, source: *mut c_void, action: u32) {
    super::with_dnd_mut(|dnd| {
        if let Some(out) = dnd.outgoing.as_mut()
            && out.source == source
        {
            out.action = action;
        }
    });
}

pub(super) static SOURCE_LISTENER: SourceListener = SourceListener {
    target: source_target,
    send: source_send,
    cancelled: source_cancelled,
    dnd_drop_performed: source_drop_performed,
    dnd_finished: source_finished,
    action: source_action,
};

/// Writes `bytes` to `fd` and closes it.
fn write_fd(fd: RawFd, bytes: &[u8]) {
    let mut written = 0;
    while written < bytes.len() {
        // SAFETY: `fd` is the live pipe write end the event handed over; the slice is valid.
        let n = unsafe { libc::write(fd, bytes[written..].as_ptr().cast(), bytes.len() - written) };
        if n > 0 {
            written += usize::try_from(n).unwrap_or(0);
        } else {
            let error = std::io::Error::last_os_error();
            if error.kind() == ErrorKind::Interrupted {
                continue;
            }
            break;
        }
    }
    // SAFETY: the callback owns `fd` and closes it once.
    unsafe { libc::close(fd) };
}

/// The window a drag that may leave the guest is under way in, and whether it is at an edge of
/// the guest's desktop.
fn dragging() -> Option<(u64, bool)> {
    let found = each_open(|shell| {
        let mode = shell
            .window
            .mode()
            .filter(|&(width, height)| width > 0 && height > 0)?;
        (!shell.closed && !crate::native::sdl_thread::sdl::on_x11(shell) && shell.input.drags())
            .then(|| {
                let leaving = shell.input.at_outer_edge(shell.layout.image, mode);
                (shell.window.id(), leaving)
            })
    });
    found.first().copied()
}

/// Whether a host drag-in endpoint is configured, whose SDL drop events are re-enabled after a
/// drag out.
fn incoming_configured() -> bool {
    settings()
        .host_drag_url
        .as_deref()
        .and_then(parse_host_drag_url)
        .is_some()
}

/// How long the UI thread may wait in SDL, in ms, while a Wayland drag out or exchange is under
/// way; `None` otherwise.
pub(super) fn wait_timeout(dnd: &mut WaylandDnd) -> Option<i32> {
    if dnd.outgoing.is_some() {
        return Some(5);
    }
    if LIFT.with(Cell::get).is_some()
        || TAKEN.with_borrow(|taken| taken.is_some())
        || dragging().is_some()
    {
        return Some(i32::try_from(LOOK_MS).unwrap_or(i32::MAX));
    }
    None
}

/// Ends a drag out whose window closed: its exchange is answered `cancelled` in the next pass.
pub(super) fn window_closed(dnd: &mut WaylandDnd, window_id: u64) {
    if let Some(out) = dnd.outgoing.as_mut()
        && out.window_id == window_id
        && out.done.is_none()
    {
        out.done = Some(false);
    }
}

/// Destroys the source proxy of a drag that ended.
fn destroy_source(dnd: &WaylandDnd, source: *mut c_void) {
    if source.is_null() {
        return;
    }
    // SAFETY: the live source proxy on the UI thread.
    let version = unsafe { (dnd.core.client.proxy_version)(source) };
    // SAFETY: the live source proxy on this thread; the destructor message destroys it.
    unsafe {
        (dnd.core.client.marshal)(
            source,
            SOURCE_DESTROY,
            std::ptr::null(),
            version,
            MARSHAL_DESTROY,
            std::ptr::null_mut(),
        );
    }
}

/// One pass of the UI thread over the drag-out exchange and the running Wayland drag out.
pub(super) fn pass(dnd: &mut WaylandDnd) {
    let Some(dir) = settings().drag_out_dir.as_deref() else {
        return;
    };
    // SAFETY: SDL's clock.
    let now = unsafe { SDL_GetTicks() };
    if let Some(out) = dnd.outgoing.as_mut()
        && out.done.is_none()
        && now.saturating_sub(out.started) >= OUT_MAX_MS
    {
        log::warn!(
            "window {}: the host drag out of the guest timed out",
            out.window_id
        );
        out.done = Some(false);
    }
    if let Some((generation, window_id, source, dropped)) = dnd.outgoing.as_ref().and_then(|out| {
        out.done
            .map(|done| (out.generation, out.window_id, out.source, done))
    }) {
        dnd.outgoing = None;
        dnd.pointer_down = false;
        dnd.press = None;
        destroy_source(dnd, source);
        if incoming_configured() {
            crate::sdl::set_drop_events(true);
        }
        Exchange::new(dir).answer(generation, dropped);
        log::info!(
            "window {window_id}: the drag out of the guest ended: {}",
            if dropped { "dropped" } else { "cancelled" }
        );
        LIFT.with(|lift| lift.set(Some((window_id, now.saturating_add(ESCAPE_MS)))));
        return;
    }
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
    if dnd.outgoing.is_some() {
        return;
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
        Some((taken.generation, taken.step(leaving && dnd.pointer_down)))
    });
    match step {
        Some((_, Step::Wait)) => {}
        Some((generation, step)) => {
            TAKEN.with_borrow_mut(|taken| *taken = None);
            let started = match (step, drag) {
                (Step::Drag(files), Some((id, _))) => start_out(dnd, id, generation, &files, now),
                _ => false,
            };
            if !started {
                exchange.answer(generation, false);
            }
        }
        None if look && dnd.pointer_down => {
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

/// Marks `file` as from the internet: Linux file managers keep no per-file zone, so there is
/// nothing to mark; the signature matches the Windows host drag's `mark`.
fn mark(_file: &Path) -> std::io::Result<()> {
    Ok(())
}

/// Starts the host drag of `files` out of window `id`; whether the compositor accepted the start
/// request.
fn start_out(dnd: &mut WaylandDnd, id: u64, generation: u64, files: &[PathBuf], now: u64) -> bool {
    let Some(surface) = dnd
        .windows
        .values()
        .find(|entry| entry.window_id == id)
        .map(|entry| entry.surface)
    else {
        log::warn!("window {id}: no Wayland surface to start a drag from");
        return false;
    };
    let Some(serial) = dnd.press_serial_for(surface) else {
        log::warn!("window {id}: no left pointer press on the window to start a drag from");
        return false;
    };
    let Some(source) = dnd.create_source() else {
        log::warn!("window {id}: Wayland made no data source for the drag out");
        return false;
    };
    dnd.offer_source(source);
    let window = with_shell(id, |shell| {
        if shell.closed {
            return None;
        }
        shell.input.drag_out_starts();
        shell.flush();
        Some(Arc::clone(&shell.window))
    })
    .flatten();
    let Some(window) = window else {
        destroy_source(dnd, source);
        return false;
    };
    if incoming_configured() {
        crate::sdl::set_drop_events(false);
    }
    dnd.start_drag(source, surface, serial);
    log::info!(
        "window {:?}: a drag leaves the guest with {} files",
        window.title(),
        files.len()
    );
    dnd.outgoing = Some(Outgoing {
        generation,
        window_id: id,
        source,
        uri_list: drag_uri::encode_paths(files),
        done: None,
        action: ACTION_COPY,
        drop_performed: false,
        started: now,
    });
    true
}

// (pointer capture in the parent module uses the same left button value.)

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writing_a_uri_list_closes_the_pipe() {
        let mut fds = [0; 2];
        // SAFETY: two local integers for a live pipe.
        assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
        write_fd(fds[1], b"file:///tmp/a\r\n");
        let mut buf = [0u8; 32];
        // SAFETY: the read end is live and our own; `buf` is a valid buffer.
        let n = unsafe { libc::read(fds[0], buf.as_mut_ptr().cast(), buf.len()) };
        assert_eq!(
            &buf[..usize::try_from(n).unwrap_or(0)],
            b"file:///tmp/a\r\n"
        );
        // SAFETY: the write end is closed, so the next read ends the pipe.
        let end = unsafe { libc::read(fds[0], buf.as_mut_ptr().cast(), buf.len()) };
        assert_eq!(end, 0);
        // SAFETY: our own read end.
        unsafe { libc::close(fds[0]) };
    }
}
