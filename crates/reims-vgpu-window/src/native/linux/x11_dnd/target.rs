//! The windows as XDND drop targets: the host's files dragged over the guest, told to a launcher as
//! Windows' target tells it (`native/windows/drop.rs`), through [`crate::host_drag`].
//!
//! The files are asked for at the drag's first place over the window, in a selection its source
//! answers, while the drag is still held; the launcher hears of the drag once they are there. No
//! answer is waited for: a source that never gives them has a drag the launcher never hears of, and
//! one let go before they came drops once they do. They are read whole or not at all: a source that
//! gives them in pieces (`INCR`), as one of far more files than a drag may carry could, is refused.
//!
//! The source is told of a copy while the pointer is over the guest's image, and never of a move,
//! after which it may delete the files. Where it goes in the middle of a drag, the drag leaves.

use std::cell::RefCell;
use std::ffi::{c_int, c_long, c_ulong, c_void};

use sdl3_sys::everything::SDL_Window;

use super::{
    Atoms, CLIENT_MESSAGE, ClientMessage, PROP_MODE_REPLACE, Property, SELECTION_NOTIFY,
    SelectionNotify, VERSION, VERSION_MIN, XA_ATOM, pair, property, send,
};
use crate::drag_out::FILES_MAX;
use crate::drag_uri;
use crate::env::{HostDragToken, settings};
use crate::host_drag::{
    DragPhase, DropSessions, HostDragEvent, HostDragUrl, offered, parse_host_drag_url, post,
};
use crate::native::linux::xlib::{Xlib, quietly, x11_window, xlib};
use crate::sdl::shell;

/// `DestroyNotify` (`X11/X.h`).
const DESTROY_NOTIFY: c_int = 17;
/// `StructureNotifyMask` (`X11/X.h`).
const STRUCTURE_NOTIFY_MASK: c_long = 1 << 17;

/// The most of a list of files read, in words of 32 bits: 1 MiB, more than 64 of Linux's longest
/// paths take, each byte of them escaped.
const LIST_MAX: c_long = 1 << 18;

/// Xlib's `XDestroyWindowEvent`.
#[repr(C)]
struct DestroyNotify {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    event: c_ulong,
    window: c_ulong,
}

/// Where a drag is over a guest's display: its port, the fractions of its image across and down,
/// and whether the pointer is over the image.
type Place = (u32, f64, f64, bool);

/// No place over an image.
const NOWHERE: Place = (0, 0.0, 0.0, false);

/// What is known of a drag's files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Files {
    /// The source offers files, not asked for yet.
    Offered,
    /// Asked for, at this time of the X server's.
    Asked(c_ulong),
    /// Told to the launcher.
    Told,
    /// None, more than a drag may carry, or not to be had.
    None,
}

/// The drag over a window.
struct Over {
    /// Its source's window.
    source: c_ulong,
    /// The version its source speaks.
    version: u8,
    files: Files,
    /// Where it was last.
    place: Place,
    /// It was let go before its files came.
    dropped: bool,
}

/// A window that takes drops.
struct Target {
    /// The window's own id, by which the shell finds it.
    window_id: u64,
    /// Its X window, and SDL's connection.
    window: c_ulong,
    display: *mut c_void,
    atoms: Atoms,
    url: HostDragUrl,
    token: Option<HostDragToken>,
    /// The drag the launcher was told of and has not heard the end of.
    sessions: DropSessions,
    over: Option<Over>,
}

thread_local! {
    /// The windows that take drops, on SDL's thread.
    static TARGETS: RefCell<Vec<Target>> = const { RefCell::new(Vec::new()) };
}

/// Makes SDL's window `sdl` a drop target, where a launcher names an endpoint and the window is on
/// an X server.
///
/// # Safety
///
/// On SDL's thread, `sdl` an open window of SDL's.
pub(crate) unsafe fn install(sdl: *mut SDL_Window, window_id: u64) {
    let url = settings().host_drag_url.as_deref();
    let Some(url) = url.and_then(parse_host_drag_url) else {
        return;
    };
    // SAFETY: the caller's promise.
    let (Some((display, window)), Some(xlib)) = (unsafe { x11_window(sdl) }, xlib()) else {
        return;
    };
    // SAFETY: SDL's connection, on its thread.
    let atoms = unsafe { Atoms::of(xlib, display) };
    let version = c_ulong::from(VERSION);
    // SAFETY: as above; the property is one word, which Xlib copies.
    unsafe {
        (xlib.change_property)(
            display,
            window,
            atoms.aware,
            XA_ATOM,
            32,
            PROP_MODE_REPLACE,
            (&raw const version).cast(),
            1,
        );
        (xlib.flush)(display);
    }
    let target = Target {
        window_id,
        window,
        display,
        atoms,
        url,
        token: settings().host_drag_token.clone(),
        sessions: DropSessions::new(),
        over: None,
    };
    TARGETS.with_borrow_mut(|targets| targets.push(target));
}

/// Ends the drag over SDL's window `sdl`, which goes and takes no more drops.
///
/// # Safety
///
/// On SDL's thread, while the window lives.
pub(crate) unsafe fn remove(sdl: *mut SDL_Window) {
    // SAFETY: the caller's promise.
    let Some((_, window)) = (unsafe { x11_window(sdl) }) else {
        return;
    };
    TARGETS.with_borrow_mut(|targets| {
        if let Some(at) = targets.iter().position(|target| target.window == window) {
            targets.swap_remove(at).leave();
        }
    });
}

/// Whether X event `event` is a drag's over a window, handled here: SDL's hook of X11's events took
/// it, and SDL never sees it.
///
/// # Safety
///
/// `event` is the Xlib `XEvent` that hook got, on SDL's thread.
pub(crate) unsafe fn event(event: *const c_void) -> bool {
    TARGETS.with_borrow_mut(|targets| {
        if targets.is_empty() {
            return false;
        }
        let Some(xlib) = xlib() else {
            return false;
        };
        // SAFETY: every member of an `XEvent` starts with its type, and each is read as its own.
        match unsafe { *event.cast::<c_int>() } {
            CLIENT_MESSAGE => {
                let message = unsafe { &*event.cast::<ClientMessage>() };
                let target = targets.iter_mut().find(|t| t.window == message.window);
                target.is_some_and(|target| target.message(xlib, message))
            }
            SELECTION_NOTIFY => {
                let notify = unsafe { &*event.cast::<SelectionNotify>() };
                let mut targets = targets.iter_mut();
                let target = targets.find(|target| {
                    target.window == notify.requestor && target.atoms.selection == notify.selection
                });
                target
                    .map(|target| target.files_came(xlib, notify))
                    .is_some()
            }
            DESTROY_NOTIFY => {
                let gone = unsafe { &*event.cast::<DestroyNotify>() }.window;
                for target in targets {
                    if target.over.as_ref().is_some_and(|over| over.source == gone) {
                        target.leave();
                    }
                }
                false
            }
            _ => false,
        }
    })
}

impl Target {
    /// Takes a drag's `message`: whether it is one.
    fn message(&mut self, xlib: &Xlib, message: &ClientMessage) -> bool {
        let atoms = self.atoms;
        let kind = message.message;
        let known = [atoms.enter, atoms.position, atoms.leave, atoms.drop];
        if message.format != 32 || !known.contains(&kind) {
            return false;
        }
        let source = message.word(0);
        if kind == atoms.enter {
            self.enter(xlib, source, message);
        } else if self.over.as_ref().is_some_and(|over| over.source == source) {
            if kind == atoms.position {
                self.position(xlib, message);
            } else if kind == atoms.leave {
                self.leave();
            } else {
                self.dropped(xlib);
            }
        }
        true
    }

    /// Has one event of drag `session` sent to the launcher, without waiting.
    fn report(&self, session: u64, phase: DragPhase, place: Place, paths: Vec<String>) {
        let (display_index, norm_x, norm_y, in_image) = place;
        let event = HostDragEvent {
            session,
            phase,
            display_index,
            norm_x,
            norm_y,
            in_image,
            paths,
        };
        post(self.url.clone(), self.token.clone(), event);
    }

    /// The drag over the window, if one is, leaves it.
    fn leave(&mut self) {
        self.over = None;
        if let Some(session) = self.sessions.leave() {
            self.report(session, DragPhase::Leave, NOWHERE, Vec::new());
        }
    }

    /// A drag of `source`'s enters.
    fn enter(&mut self, xlib: &Xlib, source: c_ulong, message: &ClientMessage) {
        self.leave();
        // The version is the word's highest byte.
        let version = (message.word(1) >> 24) as u8;
        if !(VERSION_MIN..=VERSION).contains(&version) {
            return;
        }
        let uri_list = self.atoms.uri_list;
        // Three types come with the message, and more in a property of the source's.
        let more = message.word(1) & 1 != 0;
        let files = quietly(xlib, self.display, || {
            // SAFETY: SDL's connection, on its thread. The mask asked for is of the source's
            // window's own end, for this connection alone.
            unsafe {
                (xlib.select_input)(self.display, source, STRUCTURE_NOTIFY_MASK);
                (xlib.sync)(self.display, 0);
                if !more {
                    return (2..5).any(|at| message.word(at) == uri_list);
                }
                let types = property(xlib, self.display, source, self.atoms.types, 1024, false);
                matches!(types, Some(Property::Words(types)) if types.contains(&uri_list))
            }
        });
        self.over = Some(Over {
            source,
            version,
            files: if files { Files::Offered } else { Files::None },
            place: NOWHERE,
            dropped: false,
        });
    }

    /// The drag over the window is at the place `message` names, on the whole screen.
    fn position(&mut self, xlib: &Xlib, message: &ClientMessage) {
        let place = self.place(xlib, pair(message.word(2)));
        let (display, atoms, window) = (self.display, self.atoms, self.window);
        let Some(over) = &mut self.over else {
            return;
        };
        over.place = place;
        if over.files == Files::Offered {
            let time = message.word(3);
            over.files = Files::Asked(time);
            quietly(xlib, display, || {
                // SAFETY: SDL's connection and window, on their thread.
                unsafe {
                    (xlib.convert_selection)(
                        display,
                        atoms.selection,
                        atoms.uri_list,
                        atoms.data,
                        window,
                        time,
                    );
                    (xlib.sync)(display, 0);
                }
            });
        } else if let Some(session) = self.sessions.current() {
            self.report(session, DragPhase::Over, place, Vec::new());
        }
        self.answer(xlib);
    }

    /// The place over the guest's image of `point` of the whole screen.
    fn place(&self, xlib: &Xlib, point: (c_int, c_int)) -> Place {
        let (mut x, mut y, mut child) = (0, 0, 0);
        // SAFETY: SDL's connection and window, on their thread, and three integers to write.
        let on_screen = unsafe {
            let root = (xlib.default_root_window)(self.display);
            (xlib.translate_coordinates)(
                self.display,
                root,
                self.window,
                point.0,
                point.1,
                &mut x,
                &mut y,
                &mut child,
            )
        };
        if on_screen == 0 {
            return NOWHERE;
        }
        shell::drag_point(self.window_id, (f64::from(x), f64::from(y))).unwrap_or(NOWHERE)
    }

    /// Whether the drag is offered a copy where it is: over the image, unless it has no files or
    /// the launcher refuses it.
    fn offers(&self, over: &Over) -> bool {
        // 0 is the number of no drag: one whose files are still to come.
        let session = self.sessions.current().unwrap_or(0);
        over.files != Files::None && over.place.3 && (session == 0 || offered(session, true))
    }

    /// Tells the drag's source whether it may drop here, and to tell of each move.
    fn answer(&self, xlib: &Xlib) {
        let Some(over) = &self.over else {
            return;
        };
        let (takes, action) = match self.offers(over) {
            true => (1, self.atoms.copy),
            false => (0, 0),
        };
        // The empty rectangle, and bit 1: no place of the window is one like the last.
        self.tell(
            over,
            self.atoms.status,
            [self.window, takes | 2, 0, 0, action],
            xlib,
        );
    }

    /// The drag's files came, or do not come.
    fn files_came(&mut self, xlib: &Xlib, notify: &SelectionNotify) {
        let list = (notify.property != 0).then(|| {
            quietly(xlib, self.display, || {
                let name = self.atoms.data;
                // SAFETY: SDL's connection and window, on their thread.
                unsafe { property(xlib, self.display, self.window, name, LIST_MAX, true) }
            })
        });
        // An answer to a drag that is gone names the time it was asked at; a source may name none.
        let asked =
            |files| matches!(files, Files::Asked(at) if at == notify.time || notify.time == 0);
        let Some(over) = self.over.as_mut().filter(|over| asked(over.files)) else {
            return;
        };
        let paths = match list.flatten() {
            Some(Property::Bytes(list)) => drag_uri::parse_paths(&list, FILES_MAX),
            _ => Vec::new(),
        };
        let (place, dropped) = (over.place, over.dropped);
        if paths.is_empty() {
            over.files = Files::None;
        } else {
            over.files = Files::Told;
            let (session, _) = self.sessions.enter();
            self.report(session, DragPhase::Enter, place, paths);
        }
        if dropped {
            self.dropped(xlib);
        } else {
            self.answer(xlib);
        }
    }

    /// The drag is let go here.
    fn dropped(&mut self, xlib: &Xlib) {
        let Some(mut over) = self.over.take() else {
            return;
        };
        if matches!(over.files, Files::Asked(_)) {
            over.dropped = true;
            self.over = Some(over);
            return;
        }
        let taken = self.offers(&over);
        if let Some(session) = self.sessions.drop_active() {
            // Files the source is told were not taken do not reach the guest.
            let phase = if taken {
                DragPhase::Drop
            } else {
                DragPhase::Leave
            };
            self.report(session, phase, over.place, Vec::new());
        }
        // Only version 5 says how the drop went.
        let (accepted, action) = match taken && over.version >= 5 {
            true => (1, self.atoms.copy),
            false => (0, 0),
        };
        self.tell(
            &over,
            self.atoms.finished,
            [self.window, accepted, action, 0, 0],
            xlib,
        );
    }

    /// Sends the drag's source the message `message` of `words`.
    fn tell(&self, over: &Over, message: c_ulong, words: [c_ulong; 5], xlib: &Xlib) {
        quietly(xlib, self.display, || {
            // SAFETY: SDL's connection, on its thread.
            unsafe {
                send(
                    xlib,
                    self.display,
                    (over.source, over.source),
                    message,
                    words,
                );
                (xlib.sync)(self.display, 0);
            }
        });
    }
}
