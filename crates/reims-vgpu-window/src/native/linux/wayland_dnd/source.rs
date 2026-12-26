//! Wayland drag-out: the guest's drag leaves through the window as the host's own drag.
//!
//! The launcher stages the guest-drag files in the exchange directory (`crate::drag_out`) and the
//! window takes them while the guest's drag is at an edge of its desktop. Unlike X11's blocking
//! XDND source loop, Wayland's drag runs in the compositor: `wl_data_device.start_drag` starts it
//! with the pointer press serial captured from the seat's pointer, and its source events (a
//! target's `send`, `cancelled`, `dnd_finished`) arrive on this module's queue in later UI passes.
//!
//! The guest's button goes up, and the person's input is the guest's again, once the drag is let
//! go; the request is answered once its target finished, which has [`TAKE_MS`] for it. A compositor
//! may pass over a drag's start without a word (Mutter does where the button is up by then): the
//! button's release then comes to the window's own pointer, which hears nothing during a drag, and
//! ends it.
//!
//! While it runs, SDL's own drop events are off, so a drop back onto the VM's own window is
//! refused rather than taken as a host drag-in.

use std::cell::{Cell, RefCell};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::io::ErrorKind;
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use reims_vgpu_vulkan::core::work::spawn_named;
use reims_vgpu_vulkan::os::OsThreads;
use sdl3_sys::everything::SDL_GetTicks;

use super::{MARSHAL_DESTROY, SOURCE_DESTROY, URI_LIST_BYTES, WaylandDnd};
use crate::drag_out::{Exchange, LOOK_MS, Pass, Step, Taken, Watch};
use crate::drag_uri;
use crate::env::settings;
use crate::host_drag::parse_host_drag_url;
use crate::sdl::shell::{each_open, with_shell};

/// How long after Escape the guest's button goes up at the earliest, in ms.
const ESCAPE_MS: u64 = 100;
/// How long a target may take from the drop until it says that it has the files, in ms.
const TAKE_MS: u64 = 60_000;
/// How long a target may leave the pipe it reads the list from full, in ms.
const PIPE_MS: c_int = 10_000;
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
    /// When it was dropped on a target, in SDL's ms.
    pub(super) dropped_at: Option<u64>,
    /// Whether the guest's button was sent up, or is about to be ([`LIFT`]).
    pub(super) lifted: bool,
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
            // SAFETY: SDL's clock.
            out.dropped_at = Some(unsafe { SDL_GetTicks() });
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

/// The selected action changed: a copy is the only one offered.
unsafe extern "C" fn source_action(_data: *mut c_void, _source: *mut c_void, _action: u32) {}

pub(super) static SOURCE_LISTENER: SourceListener = SourceListener {
    target: source_target,
    send: source_send,
    cancelled: source_cancelled,
    dnd_drop_performed: source_drop_performed,
    dnd_finished: source_finished,
    action: source_action,
};

/// Writes `bytes` to `fd` and closes it. The target made the pipe: it may close its end first,
/// have made it non-blocking, or never read it.
fn write_fd(fd: RawFd, bytes: &[u8]) {
    // SAFETY: the set is initialised by sigemptyset before the others read it, for this thread
    // alone, which writes this one list and ends: a pipe closed at its other end is an error of the
    // write, not the process's death.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGPIPE);
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        let flags = libc::fcntl(fd, libc::F_GETFL);
        libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
    }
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
            let mut room = libc::pollfd {
                fd,
                events: libc::POLLOUT,
                revents: 0,
            };
            // SAFETY: one live descriptor, polled for the call.
            if error.kind() == ErrorKind::WouldBlock
                && unsafe { libc::poll(&mut room, 1, PIPE_MS) } > 0
            {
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

/// The left button's release came to a window of the VM's: the pointer is no drag's, so one that
/// was not dropped never started.
pub(super) fn button_up(dnd: &mut WaylandDnd) {
    if let Some(out) = dnd.outgoing.as_mut()
        && out.dropped_at.is_none()
        && out.done.is_none()
    {
        out.done = Some(false);
    }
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

/// Gives up a drag whose target does not finish, and has the guest's button go up once the drag is
/// let go or over, at `now`.
fn let_go(dnd: &mut WaylandDnd, now: u64) {
    let Some(out) = dnd.outgoing.as_mut() else {
        return;
    };
    let late = |at| now.saturating_sub(at) >= TAKE_MS;
    if out.done.is_none() && out.dropped_at.is_some_and(late) {
        log::warn!(
            "window {}: the target of the drag out of the guest does not finish",
            out.window_id
        );
        out.done = Some(false);
    }
    if (out.done.is_some() || out.dropped_at.is_some()) && !out.lifted {
        out.lifted = true;
        LIFT.set(Some((out.window_id, now.max(out.started + ESCAPE_MS))));
        // The release came to no window of the VM's.
        dnd.pointer_down = false;
        dnd.press = None;
    }
}

/// One pass of the UI thread over the drag-out exchange and the running Wayland drag out.
pub(super) fn pass(dnd: &mut WaylandDnd) {
    let Some(dir) = settings().drag_out_dir.as_deref() else {
        return;
    };
    // SAFETY: SDL's clock.
    let now = unsafe { SDL_GetTicks() };
    let_go(dnd, now);
    if let Some((generation, window_id, source, dropped)) = dnd.outgoing.as_ref().and_then(|out| {
        out.done
            .map(|done| (out.generation, out.window_id, out.source, done))
    }) {
        dnd.outgoing = None;
        destroy_source(dnd, source);
        if incoming_configured() {
            crate::sdl::set_drop_events(true);
        }
        Exchange::new(dir).answer(generation, dropped);
        log::info!(
            "window {window_id}: the drag out of the guest ended: {}",
            if dropped { "dropped" } else { "cancelled" }
        );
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
        dropped_at: None,
        lifted: false,
        started: now,
    });
    true
}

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

    /// A list longer than a pipe holds goes whole to a target that reads it late through a
    /// non-blocking pipe, as SDL's own target makes it, and a target that closes its end early
    /// costs the process nothing.
    #[test]
    fn a_long_uri_list_goes_whole_through_a_non_blocking_pipe() {
        use std::io::Read as _;
        use std::os::fd::FromRawFd as _;

        let list = "file:///a\r\n".repeat(40_000).into_bytes();
        for reads in [true, false] {
            let mut fds = [0; 2];
            let flags = libc::O_CLOEXEC | libc::O_NONBLOCK;
            // SAFETY: two local integers for a live pipe.
            assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), flags) }, 0);
            // SAFETY: the live read end, which the file owns from here.
            let mut end = unsafe { std::fs::File::from_raw_fd(fds[0]) };
            let (write, sent) = (fds[1], list.clone());
            // SAFETY: SIGPIPE's action is the process's: the default here, as in a C host's.
            let before = unsafe { libc::signal(libc::SIGPIPE, libc::SIG_DFL) };
            let writer = std::thread::Builder::new()
                .spawn(move || write_fd(write, &sent))
                .unwrap();
            std::thread::sleep(std::time::Duration::from_millis(100));
            let mut got = Vec::new();
            while reads && got.len() < list.len() {
                let mut part = [0; 5000];
                match end.read(&mut part) {
                    Ok(0) => break,
                    Ok(n) => got.extend_from_slice(&part[..n]),
                    Err(error) if error.kind() == ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    Err(error) => panic!("{error}"),
                }
            }
            drop(end);
            writer.join().unwrap();
            // SAFETY: as above.
            unsafe { libc::signal(libc::SIGPIPE, before) };
            assert!(!reads || got == list, "{} bytes came", got.len());
        }
    }

    /// The guest's button goes up as the drag is dropped, not once its target is done with the
    /// files; a target that never finishes is given up, a drag the person holds is not, and a
    /// release that comes to the window ends a drag that never started.
    #[test]
    fn a_drag_out_ends_as_it_is_let_go_and_never_while_it_is_held() {
        let (mut dnd, _, _) = super::super::tests::test_dnd();
        let out = |dropped_at| Outgoing {
            generation: 1,
            window_id: 7,
            source: std::ptr::null_mut(),
            uri_list: String::new(),
            done: None,
            dropped_at,
            lifted: false,
            started: 1000,
        };
        let done = |dnd: &WaylandDnd| dnd.outgoing.as_ref().unwrap().done;

        dnd.outgoing = Some(out(None));
        let_go(&mut dnd, 10_000_000);
        assert_eq!((done(&dnd), LIFT.take()), (None, None), "held for hours");
        button_up(&mut dnd);
        let_go(&mut dnd, 10_000_000);
        assert_eq!(done(&dnd), Some(false), "it never started");
        assert_eq!(LIFT.take(), Some((7, 10_000_000)));

        dnd.outgoing = Some(out(Some(1010)));
        dnd.pointer_down = true;
        let_go(&mut dnd, 1020);
        assert_eq!(LIFT.take(), Some((7, 1100)), "Escape comes first");
        assert!(!dnd.pointer_down);
        // The next press, with the files still on their way, is the guest's.
        dnd.pointer_down = true;
        button_up(&mut dnd);
        let_go(&mut dnd, 1010 + TAKE_MS - 1);
        assert_eq!((done(&dnd), LIFT.take()), (None, None));
        let_go(&mut dnd, 1010 + TAKE_MS);
        assert_eq!((done(&dnd), LIFT.take()), (Some(false), None));
        assert!(dnd.pointer_down);
    }
}
