//! The host's own drag of files dragged out of a guest's window, on an X server: XDND's, whose drop
//! targets read the files as any others of the host's (`crate::drag_out` says which files, and
//! when).
//!
//! [`Drag`] is the source, on a connection of its own to the X server. The UI thread makes a step of
//! it at each pass ([`pass`]), at most [`STEP_MS`] apart: where the pointer and the button are, which
//! window is under them, and what the target says. No step waits for a target, so the guest runs,
//! its windows draw and the UI thread does its other work meanwhile.
//!
//! **The pointer.** The button that began the guest's drag was pressed in SDL's window, so the X
//! server holds the pointer for SDL's connection until it goes up: no other window is told of its
//! moves or of the button, and it is refused to any other connection. The drag takes it only where
//! SDL's has let it go, and else asks where it is. The X server lets go of it by itself where the
//! process ends in a drag.
//!
//! **The guest's drag** ends with nothing dropped: the window presses Escape in the guest as the
//! host's drag starts, and lets the guest's button go once the host's is up, and at the earliest
//! [`ESCAPE_MS`] after, since the keys and the pointer reach the guest through two devices. Nothing
//! the person does reaches it meanwhile (`Input::drag_out_starts`): Escape cancels the host's drag,
//! read from the keyboard's state, which SDL's hold of the keyboard leaves readable.
//!
//! **The target** is the innermost window under the pointer that takes drags, or the one it names
//! for its messages, as a desktop does (`XdndProxy`). It is told of one place at a time, the next
//! once it has answered the last. Where the button goes up before its answer, the drop waits for
//! it; a target that gives none, or never says how the drop went, is waited for for
//! [`ANSWER_WAIT`]. The VM's own windows take no drop: where a launcher takes files dropped on them
//! ([`super::target`]), each is a target, which would take the files back into the VM and have
//! them told as dropped.

use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::{Clock as _, MonoTime};
use reims_vgpu_vulkan::os::OsClock;
use sdl3_sys::everything::SDL_GetTicks;

use super::{
    Atoms, CLIENT_MESSAGE, ClientMessage, PROP_MODE_REPLACE, SELECTION_NOTIFY, SelectionNotify,
    VERSION, VERSION_MIN, XA_ATOM, pair, send, word_of,
};
use crate::drag_out::{Continue, Exchange, LOOK_MS, Pass, Step, Taken, Watch, continue_drag};
use crate::drag_uri;
use crate::env::settings;
use crate::handle::Window;
use crate::native::linux::xlib::{XEvent, Xlib, quietly, x11_window, xlib};
use crate::native::sdl_thread::sdl::{left_button_held, on_x11};
use crate::sdl::shell::{each_open, with_shell};

/// How long after Escape the guest's button goes up at the earliest, in ms.
const ESCAPE_MS: u64 = 100;
/// How often a drag looks at the pointer, in ms.
const STEP_MS: i32 = 10;
/// How long a target has to answer once the button is up, and then to take the drop.
const ANSWER_WAIT: Duration = Duration::from_secs(5);
/// How often the window under a still pointer is looked for again, as one can come up there.
const FIND_EVERY: Duration = Duration::from_millis(100);

/// The events' types and masks (`X11/X.h`).
const BUTTON_PRESS: c_int = 4;
const BUTTON_RELEASE: c_int = 5;
const MOTION_NOTIFY: c_int = 6;
const PROPERTY_NOTIFY: c_int = 28;
const SELECTION_REQUEST: c_int = 30;
const BUTTON_PRESS_MASK: c_uint = 1 << 2;
const BUTTON_RELEASE_MASK: c_uint = 1 << 3;
const POINTER_MOTION_MASK: c_uint = 1 << 6;
const PROPERTY_CHANGE_MASK: c_long = 1 << 22;
/// `Button1Mask`: the person's left button, where they swapped the two too.
const BUTTON_1_MASK: c_uint = 1 << 8;
/// `GrabModeAsync`.
const GRAB_MODE_ASYNC: c_int = 1;
/// `CurrentTime`.
const CURRENT_TIME: c_ulong = 0;
/// `XK_Escape` (`X11/keysymdef.h`).
const XK_ESCAPE: c_ulong = 0xff1b;

/// Xlib's `XButtonEvent`, whose members a motion's event has too, up to its state.
#[repr(C)]
struct ButtonEvent {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    window: c_ulong,
    root: c_ulong,
    child: c_ulong,
    time: c_ulong,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    button: c_uint,
    same_screen: c_int,
}

/// Xlib's `XPropertyEvent`.
#[repr(C)]
struct PropertyNotify {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    window: c_ulong,
    atom: c_ulong,
    time: c_ulong,
    state: c_int,
}

/// Xlib's `XSelectionRequestEvent`.
#[repr(C)]
struct SelectionRequest {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    owner: c_ulong,
    requestor: c_ulong,
    selection: c_ulong,
    target: c_ulong,
    property: c_ulong,
    time: c_ulong,
}

thread_local! {
    /// The window whose drag the host's took over and whose button is still down in the guest,
    /// and when it goes up, in SDL's ms.
    static LIFT: Cell<Option<(u64, u64)>> = const { Cell::new(None) };
    /// When the UI thread looks at the exchange.
    static WATCH: RefCell<Watch> = RefCell::new(Watch::default());
    /// The request taken and not answered yet, on the UI thread.
    static TAKEN: RefCell<Option<Taken>> = const { RefCell::new(None) };
    /// The host's drag, while one runs.
    static OUT: RefCell<Option<Out>> = const { RefCell::new(None) };
}

/// The host's drag of a request's files.
struct Out {
    /// The window they left, and its id.
    window: Arc<Window>,
    id: u64,
    /// The request's generation.
    generation: u64,
    /// When the guest was sent Escape, in SDL's ms.
    started: u64,
    /// Whether the button is up, or the drag was cancelled.
    let_go: bool,
    drag: Drag,
}

/// Now, on the monotonic clock the library's platform reads.
fn now() -> MonoTime {
    OsClock::new().now_mono()
}

/// Whether the host's drag runs, or the guest's button is still to go up after it.
fn is_under_way() -> bool {
    LIFT.get().is_some() || OUT.with_borrow(Option::is_some)
}

/// The window a drag that may leave the guest is under way in, and whether it is at an edge of
/// the guest's desktop.
fn dragging() -> Option<(u64, bool)> {
    let found = each_open(|shell| {
        let mode = shell
            .window
            .mode()
            .filter(|&(width, height)| width > 0 && height > 0)?;
        (!shell.closed && shell.input.drags() && on_x11(shell)).then(|| {
            let leaving = shell.input.at_outer_edge(shell.layout.image, mode);
            (shell.window.id(), leaving)
        })
    });
    found.first().copied()
}

/// How long the UI thread may wait in SDL, in ms, while the host drags files out of a window, and
/// while a drag that may leave the guest is under way, as a request may come with the pointer
/// still; `None` in every other case, and always with no exchange named.
pub(crate) fn wait() -> Option<i32> {
    settings().drag_out_dir.as_ref()?;
    if is_under_way() {
        return Some(STEP_MS);
    }
    dragging().map(|_| i32::try_from(LOOK_MS).unwrap_or(i32::MAX))
}

/// One pass of the UI thread, between its events, over the drag-out's exchange
/// (`crate::drag_out`): it takes a request whose files are ready while the guest's drag is at an
/// edge of its desktop, has a thread look them through, and once that thread is done and the button
/// still down, with the drag at the edge, starts the host's drag of them, of which each later pass
/// makes a step until it is over. A request made in a Wayland session, where this X server's drag
/// is not the host's own, is left to `wayland_dnd`; with no window open it is answered
/// `cancelled`. Nothing with no exchange named.
pub(crate) fn pass() {
    let Some(dir) = settings().drag_out_dir.as_deref() else {
        return;
    };
    // SAFETY: SDL's clock.
    let now = unsafe { SDL_GetTicks() };
    let exchange = Exchange::new(dir);
    let runs = step(exchange, now);
    if !lift(now) || runs {
        return;
    }
    if each_open(|shell| on_x11(shell).then_some(())).is_empty() {
        // A Wayland window has its own host drag (`wayland_dnd`), which leaves the exchange to
        // itself; only with no window open is the request answered here.
        if each_open(|_| Some(())).is_empty() {
            exchange.cancel();
        }
        return;
    }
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
    // One request at a time: the next waits until the one taken is answered.
    let step = TAKEN.with_borrow(|taken| {
        let taken = taken.as_ref()?;
        Some((taken.generation, taken.step(leaving && left_button_held())))
    });
    match step {
        Some((_, Step::Wait)) => {}
        Some((generation, step)) => {
            TAKEN.set(None);
            let started = match (step, drag) {
                (Step::Drag(files), Some((id, _))) => start(id, generation, &files, now),
                _ => false,
            };
            if !started {
                exchange.answer(generation, false);
            }
        }
        None if look && left_button_held() => {
            if let Some((generation, paths)) = exchange.take() {
                let done = crate::native::sdl_thread::make_a_pass;
                let taken = Taken::start(generation, dir.to_path_buf(), paths, mark, done);
                TAKEN.set(Some(taken));
            }
        }
        None => {}
    }
}

/// Marks nothing: a file has no mark on Linux, as Windows' Mark of the Web, that its programs ask
/// the person by.
fn mark(_file: &Path) -> std::io::Result<()> {
    Ok(())
}

/// Has the host drag `files` out of window `id` in the place of the guest's drag, which it ends
/// (the module doc), at `now`: whether it started.
fn start(id: u64, generation: u64, files: &[PathBuf], now: u64) -> bool {
    let Some(window) = with_shell(id, |shell| {
        shell.input.drag_out_starts();
        shell.flush();
        // SAFETY: the window is SDL's, on this thread.
        let of = unsafe { x11_window(shell.sdl) };
        (Arc::clone(&shell.window), of)
    }) else {
        return false;
    };
    let (window, of) = window;
    let drag = xlib().zip(of).and_then(|(xlib, (display, _))| {
        // SAFETY: SDL's connection, on its thread, whose server's name is a string of its own.
        unsafe { Drag::start(xlib, (xlib.display_string)(display), files) }
    });
    let Some(drag) = drag else {
        log::warn!("a drag out of the guest does not start: the X server refuses it");
        LIFT.set(Some((id, now + ESCAPE_MS)));
        return false;
    };
    log::info!(
        "window {:?}: a drag leaves the guest with {} files",
        window.title(),
        files.len()
    );
    OUT.set(Some(Out {
        window,
        id,
        generation,
        started: now,
        let_go: false,
        drag,
    }));
    true
}

/// Makes a step of the host's drag at `now`, and answers its request once it is over: whether it
/// goes on.
fn step(exchange: Exchange<'_>, now: u64) -> bool {
    OUT.with_borrow_mut(|running| {
        let Some(out) = running else {
            return false;
        };
        let own = each_open(|shell| {
            // SAFETY: the window is SDL's, on this thread.
            unsafe { x11_window(shell.sdl) }.map(|(_, window)| window)
        });
        let going = out.drag.step(out.window.is_closed(), &own);
        if going != Going::Held && !out.let_go {
            out.let_go = true;
            LIFT.set(Some((out.id, now.max(out.started + ESCAPE_MS))));
        }
        let Going::Over(dropped) = going else {
            return true;
        };
        log::info!(
            "window {:?}: the drag out of the guest ended: {}",
            out.window.title(),
            if dropped { "dropped" } else { "cancelled" }
        );
        exchange.answer(out.generation, dropped);
        *running = None;
        false
    })
}

/// Lets go of the guest's button that a drag taken over left down, once it is time (the module
/// doc): whether none is left down.
fn lift(now: u64) -> bool {
    let Some((id, at)) = LIFT.get() else {
        return true;
    };
    if now < at {
        return false;
    }
    LIFT.set(None);
    with_shell(id, |shell| {
        shell.input.drag_out_ended();
        shell.flush();
    });
    true
}

/// Where a drag is ([`Drag::step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Going {
    /// The person holds it.
    Held,
    /// They let it go or cancelled it, and it waits for its target or for Escape's release.
    LetGo,
    /// It is over: whether its target took the files.
    Over(bool),
}

/// What a drag does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// It follows the pointer.
    Held,
    /// The button is up: it drops where the target takes it, which has until then to say so.
    LetGo(MonoTime),
    /// It is dropped: the target has until then to say how it went.
    Dropped(MonoTime),
    /// Escape cancelled it: it ends as the key goes up, so that no press of it, held down, reaches
    /// the guest, or then.
    Cancelled(MonoTime),
}

/// The window a drag is over.
#[derive(Clone, Copy, Debug)]
struct Over {
    /// The window, and the one that takes its messages.
    window: c_ulong,
    to: c_ulong,
    /// The version the two speak.
    version: u8,
    /// Whether it would take the files.
    takes: bool,
    /// Whether it has yet to answer the last place it was told.
    asked: bool,
    /// The last place it was told.
    told: Option<(c_int, c_int)>,
    /// The part of the screen it wants to hear of no place in: its corner and size.
    quiet: Option<((c_int, c_int), (c_int, c_int))>,
}

/// A drag of files, their source, which owns XDND's selection.
pub(super) struct Drag {
    xlib: &'static Xlib,
    /// Its own connection to the X server.
    display: *mut c_void,
    atoms: Atoms,
    root: c_ulong,
    /// Its window, which is never shown.
    window: c_ulong,
    /// The files, as a target gets them.
    files: String,
    /// Escape's key, 0 where the keyboard has none.
    escape: u8,
    /// The last time it had of the X server.
    time: c_ulong,
    phase: Phase,
    /// Whether it took the pointer, which SDL's connection held no more.
    grabbed: bool,
    /// Where the pointer is.
    at: (c_int, c_int),
    /// When the window under it was last looked for.
    found: Option<MonoTime>,
    over: Option<Over>,
    /// Whether a target read the files.
    read: bool,
    /// Whether the target said how the drop went.
    finished: Option<bool>,
}

impl Drag {
    /// A drag of `files` on the X server named `server`, the left button being down: `None` where
    /// the X server gives it no connection, or XDND's selection.
    ///
    /// # Safety
    ///
    /// `server` is null or a string for the call.
    pub(super) unsafe fn start(
        xlib: &'static Xlib,
        server: *const c_char,
        files: &[PathBuf],
    ) -> Option<Drag> {
        // SAFETY: the caller's string.
        let display = unsafe { (xlib.open_display)(server) };
        if display.is_null() {
            return None;
        }
        quietly(xlib, display, || {
            // SAFETY: the connection just opened, this thread's alone.
            let (atoms, root, window, escape) = unsafe {
                let root = (xlib.default_root_window)(display);
                (
                    Atoms::of(xlib, display),
                    root,
                    (xlib.create_simple_window)(display, root, -1, -1, 1, 1, 0, 0, 0),
                    (xlib.keysym_to_keycode)(display, XK_ESCAPE),
                )
            };
            // From here its drop closes the connection.
            let mut drag = Drag {
                xlib,
                display,
                atoms,
                root,
                window,
                files: drag_uri::encode_paths(files),
                escape,
                time: CURRENT_TIME,
                phase: Phase::Held,
                grabbed: false,
                at: (0, 0),
                found: None,
                over: None,
                read: false,
                finished: None,
            };
            drag.take().then_some(drag)
        })
    }

    /// Takes XDND's selection, and the pointer where no other connection holds it, at the X server's
    /// own time, which it tells of a change of a window's property: whether it has the selection.
    fn take(&mut self) -> bool {
        let (xlib, display, window) = (self.xlib, self.display, self.window);
        let mut event = XEvent::zeroed();
        let mask = BUTTON_PRESS_MASK | BUTTON_RELEASE_MASK | POINTER_MOTION_MASK;
        // SAFETY: the drag's connection and window; the event waited for is that of the property
        // changed just before.
        unsafe {
            (xlib.select_input)(display, window, PROPERTY_CHANGE_MASK);
            (xlib.change_property)(
                display,
                window,
                self.atoms.data,
                XA_ATOM,
                32,
                PROP_MODE_REPLACE,
                std::ptr::null(),
                0,
            );
            (xlib.window_event)(display, window, PROPERTY_CHANGE_MASK, &mut event);
            self.time = (*(&raw const event).cast::<PropertyNotify>()).time;
            let selection = self.atoms.selection;
            (xlib.set_selection_owner)(display, selection, window, self.time);
            // The whole screen holds the pointer: a window that is not shown cannot.
            self.grabbed = (xlib.grab_pointer)(
                display,
                self.root,
                0,
                mask,
                GRAB_MODE_ASYNC,
                GRAB_MODE_ASYNC,
                0,
                0,
                self.time,
            ) == 0;
            (xlib.get_selection_owner)(display, selection) == window
        }
    }

    /// Makes a step: reads what the X server and the target sent, follows the pointer over any
    /// window but the VM's `own`, and drops or ends. The window the files left is `closed`, or not.
    pub(super) fn step(&mut self, closed: bool, own: &[c_ulong]) -> Going {
        quietly(self.xlib, self.display, || {
            self.read_events();
            let going = self.go_on(closed, own);
            // SAFETY: the drag's connection.
            unsafe { (self.xlib.flush)(self.display) };
            going
        })
    }

    /// The step, its events read.
    fn go_on(&mut self, closed: bool, own: &[c_ulong]) -> Going {
        let now = now();
        let late = |until: MonoTime| until.saturating_duration_since(now).is_zero();
        let until = now.saturating_add(ANSWER_WAIT);
        match self.phase {
            Phase::Held => {
                let (held, child) = self.look_at_pointer();
                let action = continue_drag(self.escape_down(), closed, held);
                if action == Continue::Cancel {
                    self.leave();
                    self.let_pointer_go();
                    self.phase = Phase::Cancelled(until);
                    return if closed {
                        Going::Over(false)
                    } else {
                        Going::LetGo
                    };
                }
                self.follow(now, child, own);
                if action == Continue::Drag {
                    self.tell_place(false);
                    return Going::Held;
                }
                self.let_pointer_go();
                self.phase = Phase::LetGo(until);
                self.drop_there()
            }
            Phase::LetGo(until) if late(until) => {
                self.leave();
                Going::Over(false)
            }
            Phase::LetGo(_) => self.drop_there(),
            Phase::Dropped(until) => match self.finished {
                Some(taken) => Going::Over(taken),
                // One that read the files and says no more has them.
                None if late(until) => Going::Over(self.read),
                None => Going::LetGo,
            },
            Phase::Cancelled(until) if late(until) || !self.escape_down() => Going::Over(false),
            Phase::Cancelled(_) => Going::LetGo,
        }
    }

    /// Reads the connection's events.
    fn read_events(&mut self) {
        // SAFETY: the drag's connection; each event is read as its type's own.
        while unsafe { (self.xlib.pending)(self.display) } > 0 {
            let mut event = XEvent::zeroed();
            let at = &raw const event;
            // SAFETY: as above.
            unsafe {
                (self.xlib.next_event)(self.display, &mut event);
                match *at.cast::<c_int>() {
                    BUTTON_PRESS | BUTTON_RELEASE | MOTION_NOTIFY => {
                        self.time = (*at.cast::<ButtonEvent>()).time;
                    }
                    PROPERTY_NOTIFY => self.time = (*at.cast::<PropertyNotify>()).time,
                    SELECTION_REQUEST => self.give(&*at.cast::<SelectionRequest>()),
                    CLIENT_MESSAGE => self.message(&*at.cast::<ClientMessage>()),
                    _ => {}
                }
            }
        }
    }

    /// Takes a message of the target's.
    fn message(&mut self, message: &ClientMessage) {
        let Some(over) = &mut self.over else {
            return;
        };
        if message.format != 32 || message.word(0) != over.window {
            return;
        }
        let flags = message.word(1);
        if message.message == self.atoms.status {
            over.asked = false;
            over.takes = flags & 1 != 0;
            let size = pair(message.word(3));
            let quiet = flags & 2 == 0 && size.0 > 0 && size.1 > 0;
            over.quiet = quiet.then(|| (pair(message.word(2)), size));
        } else if message.message == self.atoms.finished {
            // Before version 5 a target does not say whether it took them.
            self.finished = Some(over.version < 5 || flags & 1 != 0);
        }
    }

    /// Gives a target the files it asks for, or what it can ask for.
    fn give(&mut self, request: &SelectionRequest) {
        let (xlib, display, atoms) = (self.xlib, self.display, self.atoms);
        let property = match request.property {
            0 => request.target,
            property => property,
        };
        let types = [atoms.targets, atoms.uri_list];
        let (kind, format, data, items) = if request.target == atoms.uri_list {
            (atoms.uri_list, 8, self.files.as_ptr(), self.files.len())
        } else {
            (XA_ATOM, 32, types.as_ptr().cast(), types.len())
        };
        let known = request.selection == atoms.selection && types.contains(&request.target);
        self.read |= known && request.target == atoms.uri_list;
        let mut event = XEvent::zeroed();
        // SAFETY: the drag's connection; the property's data is as long as said, and copied, and a
        // selection's event is a member of the union.
        unsafe {
            if known {
                (xlib.change_property)(
                    display,
                    request.requestor,
                    property,
                    kind,
                    format,
                    PROP_MODE_REPLACE,
                    data,
                    c_int::try_from(items).unwrap_or(0),
                );
            }
            (&raw mut event)
                .cast::<SelectionNotify>()
                .write(SelectionNotify {
                    kind: SELECTION_NOTIFY,
                    serial: 0,
                    send_event: 1,
                    display,
                    requestor: request.requestor,
                    selection: request.selection,
                    target: request.target,
                    property: if known { property } else { 0 },
                    time: request.time,
                });
            (xlib.send_event)(display, request.requestor, 0, 0, &mut event);
        }
    }

    /// Whether Escape is down.
    fn escape_down(&self) -> bool {
        let mut keys: [c_char; 32] = [0; 32];
        // SAFETY: the drag's connection, and 32 bytes to write, a bit a key.
        unsafe { (self.xlib.query_keymap)(self.display, &mut keys) };
        let bits = keys[usize::from(self.escape / 8)].cast_unsigned();
        self.escape != 0 && bits & (1 << (self.escape % 8)) != 0
    }

    /// Looks where the pointer is: whether the left button is down, and the child of the screen's
    /// whole window under it, 0 where none is.
    fn look_at_pointer(&mut self) -> (bool, c_ulong) {
        let (child, at, mask) = self.pointer_in(self.root);
        self.at = at;
        (mask & BUTTON_1_MASK != 0, child)
    }

    /// The child of `window` under the pointer, 0 where none is, the pointer's place on the whole
    /// screen, and the buttons down.
    fn pointer_in(&self, window: c_ulong) -> (c_ulong, (c_int, c_int), c_uint) {
        let (mut root, mut child, mut mask) = (0, 0, 0);
        let (mut at, mut inside) = ((0, 0), (0, 0));
        // SAFETY: the drag's connection, and integers to write.
        unsafe {
            (self.xlib.query_pointer)(
                self.display,
                window,
                &mut root,
                &mut child,
                &mut at.0,
                &mut at.1,
                &mut inside.0,
                &mut inside.1,
                &mut mask,
            );
        }
        (child, at, mask)
    }

    /// Enters the window that takes drags under the pointer, in `child` of the whole screen's, and
    /// leaves the one before.
    fn follow(&mut self, now: MonoTime, child: c_ulong, own: &[c_ulong]) {
        let still = self.over.is_some_and(|over| over.told == Some(self.at));
        let lately = self
            .found
            .is_some_and(|then| now.saturating_duration_since(then) < FIND_EVERY);
        if still && lately {
            return;
        }
        self.found = Some(now);
        let found = self.target(child, own);
        let window = |over: Option<Over>| over.map(|over| over.window);
        if window(found) == window(self.over) {
            return;
        }
        self.leave();
        self.over = found;
        if let Some(over) = found {
            // One type, and no more in a property.
            let version = c_ulong::from(over.version) << 24;
            let words = [self.window, version, self.atoms.uri_list, 0, 0];
            self.tell(over, self.atoms.enter, words);
        }
    }

    /// The window that takes drags under the pointer: the outermost that says so, from `child` of
    /// the whole screen's in, or the whole screen's where it has none there; `None` over a window
    /// of the VM's `own`.
    fn target(&self, child: c_ulong, own: &[c_ulong]) -> Option<Over> {
        let mut window = if child == 0 { self.root } else { child };
        // Deeper than any window manager's frames and toolkit's windows go.
        for _ in 0..32 {
            if own.contains(&window) {
                return None;
            }
            if let Some(over) = self.takes_drags(window) {
                return Some(over);
            }
            if window == self.root {
                return None;
            }
            window = self.pointer_in(window).0;
            if window == 0 {
                return None;
            }
        }
        None
    }

    /// `window` as a target, where it takes drags itself or has another window take them, which
    /// names itself too, so that none left by a program that is gone counts.
    fn takes_drags(&self, window: c_ulong) -> Option<Over> {
        // SAFETY: the drag's connection, whose errors are no one's.
        let word = |of, name| unsafe { word_of(self.xlib, self.display, of, name) };
        let proxy = self.atoms.proxy;
        let to = word(window, proxy)
            .filter(|&to| word(to, proxy) == Some(to))
            .unwrap_or(window);
        let version = u8::try_from(word(to, self.atoms.aware)?).unwrap_or(u8::MAX);
        (version >= VERSION_MIN).then_some(Over {
            window,
            to,
            version: version.min(VERSION),
            takes: false,
            asked: false,
            told: None,
            quiet: None,
        })
    }

    /// Tells the target where the pointer is, unless it knows, has yet to answer, or wants to hear
    /// of no place there. The drag's `last` place is told in any case: the files drop there.
    fn tell_place(&mut self, last: bool) {
        let at = self.at;
        let Some(over) = &mut self.over else {
            return;
        };
        let quiet = over.quiet.is_some_and(|(corner, size)| {
            (corner.0..corner.0 + size.0).contains(&at.0)
                && (corner.1..corner.1 + size.1).contains(&at.1)
        });
        if over.asked || over.told == Some(at) || quiet && !last {
            return;
        }
        over.told = Some(at);
        over.asked = true;
        let over = *over;
        let place = c_ulong::from(at.0 as u16) << 16 | c_ulong::from(at.1 as u16);
        let words = [self.window, 0, place, self.time, self.atoms.copy];
        self.tell(over, self.atoms.position, words);
    }

    /// The button is up: drops the files once the target has answered for the last place, where it
    /// takes them.
    fn drop_there(&mut self) -> Going {
        self.tell_place(true);
        match self.over {
            Some(over) if over.asked => Going::LetGo,
            Some(over) if over.takes => {
                let words = [self.window, 0, self.time, 0, 0];
                self.tell(over, self.atoms.drop, words);
                self.phase = Phase::Dropped(now().saturating_add(ANSWER_WAIT));
                Going::LetGo
            }
            _ => {
                self.leave();
                Going::Over(false)
            }
        }
    }

    /// Leaves the target, where the drag is over one.
    fn leave(&mut self) {
        if let Some(over) = self.over.take() {
            self.tell(over, self.atoms.leave, [self.window, 0, 0, 0, 0]);
        }
    }

    /// Sends the target `over` the message `message` of `words`.
    fn tell(&self, over: Over, message: c_ulong, words: [c_ulong; 5]) {
        let to = (over.to, over.window);
        // SAFETY: the drag's connection.
        unsafe { send(self.xlib, self.display, to, message, words) };
    }

    /// Lets the pointer go, where the drag took it: the person has it back before the target has the
    /// files.
    fn let_pointer_go(&mut self) {
        if std::mem::take(&mut self.grabbed) {
            // SAFETY: the drag's connection.
            unsafe { (self.xlib.ungrab_pointer)(self.display, CURRENT_TIME) };
        }
    }
}

impl Drop for Drag {
    /// Closes the connection, with which the X server ends all that is the drag's: its window, its
    /// selection and its hold of the pointer.
    fn drop(&mut self) {
        quietly(self.xlib, self.display, || {
            // SAFETY: the drag's connection, used no more.
            unsafe { (self.xlib.close_display)(self.display) };
        });
    }
}
