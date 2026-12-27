//! A display's SDL window, on SDL's thread: its opening, size, title and layout, its events, and
//! its end. The windows open are kept here, by the [`Window`]'s id, for SDL's thread alone. What
//! each OS does its own way (where the window opens, its surface, its
//! input, its end) is its [`os`]'s.
//!
//! **Opening.** A window opens on the screen [`crate::screens::screen_for_port`] picks for the
//! display's port, else on the main screen. Windowed (the default), its content is the guest's
//! mode, else the first mode the display offers, else [`DEFAULT_MODE`], at one guest pixel per
//! host point, shrunk to fit the screen ([`crate::geometry::initial_content_size`]), on whole
//! pixels at the screen's scale, and never below [`MIN_CONTENT`]. Borderless
//! (`REIMS_VGPU_WINDOW_BORDERLESS=1`), it fills its screen. Each
//! `SDL_EVENT_WINDOW_DISPLAY_CHANGED`, and each change of the screens, tells the window the
//! screen SDL has it on, titled or borderless (a borderless one at its opening too), and its
//! display offers that screen's rate (`tell_screen`).
//!
//! **Full screen** on Linux and Windows is what borderless is there: SDL's full screen, entered and
//! left at the full-screen chord ([`grab::full_screen_chord`]) or as the window system does it on
//! its own. The window follows SDL's word of it (`SDL_EVENT_WINDOW_ENTER_FULLSCREEN` and
//! `SDL_EVENT_WINDOW_LEAVE_FULLSCREEN`): full screen, it fills its screen, whose rates its display
//! offers, and out of it, it is a titled window on that screen, at the size it had before.
//!
//! **The size.** From its opening on a window keeps its size, or takes the one the person or the
//! window system gives it: the display offers its guest the window's pixels as its mode, and a mode
//! change re-fits the image.
//!
//! **The layout.** Whenever the window's size, its scale or the guest's mode changes, the image is
//! laid out again ([`geometry::layout`]) over the window's points at its pixels per point
//! ([`os::metrics`]), on a screen of the scale the guest is told ([`os::screen_scale`]: the
//! window's pixels a point where SDL's sizes are points, else its screen's content scale), and the
//! render thread draws a changed one: the drawable is the window's size in pixels, one pixel per
//! screen pixel at any scale.
//!
//! **Events.** Closing the window (its close button, or the keyboard's or the window system's
//! close) lets its input go and asks the person, in the OS's own dialog over the window
//! ([`os::ask`]), whether to turn the VM off (`crate::close`); Turn Off tells the host, which ends
//! the VM ([`answered`]), and the window stays open: it closes when the display is released
//! ([`close()`]). Losing the keyboard lifts every key and button held. The window shown, exposed, hidden,
//! minimized, restored or covered tells the render thread whether to draw ([`shows`]): nothing is
//! presented into a window the person cannot see. On Wayland a covered window is one the
//! compositor suspends, whose FIFO present would wait for a frame callback that never comes, on
//! the queue the guest's frames use too.
//!
//! **The keyboard's grab.** The window asks its OS for the keyboard grab as it opens, so the
//! compositor's own shortcuts reach the guest while the window has the keyboard
//! ([`os::grab_keyboard`]); the release chord lets it go until the window next gains the keyboard
//! (`crate::grab`), and the window asks for it again then ([`Shell::held_changed`]). The title
//! names the release chord while the grab holds the window's keyboard or a game's lock holds the
//! pointer. Nothing holds the host's pointer but a game's lock and a drag gone on onto another
//! display, so the window stays resizable and one click on another window leaves. Each gain and
//! loss of the keyboard is logged at info, with whether SDL then holds the grab
//! ([`Shell::log_focus`], `crate::grab::keyboard_line`).
//!
//! **The end.** At the display's end the window lets its input go, and the keyboard's grab with it
//! ([`ended`]), and hides; SDL's window is
//! destroyed once the OS lets it go ([`os::close`]): on Linux once its render thread has let its
//! swapchain and Vulkan surface go too ([`released`]), whichever of the two comes last.

use std::cell::RefCell;
use std::sync::Arc;

use sdl3_sys::everything::*;

use super::cursor::CursorCache;
use super::os::{self, Input};
use super::{c_string, sdl_error};
use crate::close::{self, Answer, Step};
use crate::geometry::{self, Insets, Layout, Shape};
use crate::grab::{self, KeyboardChange};
use crate::handle::Window;
use crate::input::ToHost;
use crate::keys::CAPS_LOCK;

/// The guest's mode a window is sized for before the guest sets one or the display offers one.
pub(crate) const DEFAULT_MODE: (u16, u16) = (1920, 1080);

/// The smallest a windowed window's content may be made, in points.
pub(crate) const MIN_CONTENT: (i32, i32) = (320, 200);

/// A window open on SDL's thread.
pub(crate) struct Shell {
    /// The window.
    pub(crate) window: Arc<Window>,
    /// SDL's window, which only SDL's thread uses.
    pub(crate) sdl: *mut SDL_Window,
    /// SDL's ID of it, which its events name.
    sdl_id: u32,
    /// Whether it fills its screen: opened borderless, or on Linux and Windows full screen, as SDL
    /// last said.
    pub(crate) fills: bool,
    /// The layout, once laid out.
    pub(crate) layout: Layout,
    /// The window's pixels per point.
    density: f64,
    /// Its input.
    pub(crate) input: Input,
    /// Whether it last asked its OS for the keyboard grab ([`Shell::held_changed`]).
    grab_asked: bool,
    /// What its OS keeps of it.
    pub(crate) os: os::State,
    /// The guest's cursor, built for SDL.
    cursor: CursorCache,
    /// Whether the pointer is over the image, which shows the guest's cursor.
    over_image: bool,
    /// The display has ended: the window is hidden, and goes once its OS lets it go.
    pub(crate) closed: bool,
    /// Whether the events of the batch SDL is handing over show the window or hide it, the last
    /// of them, applied once the batch is over ([`batch_over`]); `None` where none said.
    shown: Option<bool>,
    /// Its render thread has let its surface go.
    released: bool,
}

/// What an OS made of a window that opened.
pub(crate) struct Opened {
    /// SDL's window, shown.
    pub(crate) sdl: *mut SDL_Window,
    /// The size in points the library asked for.
    pub(crate) asked: (i32, i32),
    /// The window's input.
    pub(crate) input: Input,
    /// What the OS keeps of it.
    pub(crate) state: os::State,
}

thread_local! {
    /// The windows open, on SDL's thread.
    static OPEN: RefCell<Vec<Shell>> = const { RefCell::new(Vec::new()) };
}

/// Runs `f` on window `id`'s shell, if it is open.
pub(crate) fn with_shell<R>(id: u64, f: impl FnOnce(&mut Shell) -> R) -> Option<R> {
    OPEN.with(|open| {
        let mut open = open.borrow_mut();
        open.iter_mut().find(|s| s.window.id() == id).map(f)
    })
}

/// Runs `f` on window `id`'s shell when it is not borrowed (an OS drop-target callback can
/// arrive while SDL's message pump is inside another shell call); `None` when it is or is gone.
#[cfg_attr(
    not(any(target_os = "windows", target_os = "linux")),
    allow(
        dead_code,
        reason = "only the drop targets of Windows and of an X server's windows read it"
    )
)]
pub(crate) fn try_with_shell<R>(id: u64, f: impl FnOnce(&mut Shell) -> R) -> Option<R> {
    OPEN.with(|open| {
        let mut open = open.try_borrow_mut().ok()?;
        open.iter_mut().find(|s| s.window.id() == id).map(f)
    })
}

/// The pointer `client` (in the window's client pixels) over window `id`'s guest image, as the
/// shell maps a client point: `(display_index, norm_x, norm_y, in_image)`.
#[cfg_attr(
    not(any(target_os = "windows", target_os = "linux")),
    allow(
        dead_code,
        reason = "only the drop targets of Windows and of an X server's windows read it"
    )
)]
pub(crate) fn drag_point(id: u64, client: (f64, f64)) -> Option<(u32, f64, f64, bool)> {
    try_with_shell(id, |shell| {
        let (norm_x, norm_y, in_image) = os::drag_point(shell, client);
        (
            u32::try_from(shell.window.port()).unwrap_or(u32::MAX),
            norm_x,
            norm_y,
            in_image,
        )
    })
}

/// What `f` answers of each open window, in the order they opened.
pub(crate) fn each_open<R>(mut f: impl FnMut(&Shell) -> Option<R>) -> Vec<R> {
    OPEN.with(|open| open.borrow().iter().filter_map(&mut f).collect())
}

/// Runs `f` on each open window's shell, unless the shells are in use on this thread: a hook
/// SDL calls inside a window message may run while a shell's work pumps SDL's messages
/// (`native/windows.rs`).
#[cfg(target_os = "windows")]
pub(crate) fn try_each_open_mut(mut f: impl FnMut(&mut Shell)) {
    OPEN.with(|open| {
        if let Ok(mut open) = open.try_borrow_mut() {
            open.iter_mut().for_each(&mut f);
        }
    });
}

/// The id of the window SDL calls `sdl_id`.
pub(crate) fn window_of(sdl_id: u32) -> Option<u64> {
    each_open(|s| (s.sdl_id == sdl_id).then(|| s.window.id()))
        .first()
        .copied()
}

/// The layout of a window of `bounds` points at `density` pixels a point, for the guest's `mode`
/// ([`geometry::layout`]), on a screen of the scale `screen_scale` answers for that density
/// ([`os::screen_scale`]), which the guest is told. A window that `fills` its screen, with no
/// shape, cuts a mode a point's pixels larger than it instead of scaling it ([`Layout::filling`]).
pub(crate) fn window_layout(
    bounds: (f64, f64),
    density: f64,
    mode: Option<(u16, u16)>,
    shape: Option<Shape>,
    fills: bool,
    screen_scale: impl FnOnce(f64) -> f64,
) -> Layout {
    let layout = geometry::layout_shaped(bounds, density, Insets::default(), mode, shape)
        .on_screen_of(screen_scale(density));
    if fills && shape.is_none() {
        layout.filling(mode)
    } else {
        layout
    }
}

/// Opens `window`'s SDL window (the module doc), unless the window has ended.
pub(crate) fn open(window: &Arc<Window>) {
    if window.is_closed() || with_shell(window.id(), |_| ()).is_some() {
        return;
    }
    let borderless = crate::env::settings().borderless;
    let taken = each_open(os::frame_of);
    if let Some(opened) = os::open(window, borderless, &taken) {
        keep(window, borderless, opened);
    }
}

/// Keeps `window`, whose SDL window its OS opened as `opened`, `borderless` or titled, among the
/// windows open, lays it out and asks for the keyboard's grab.
pub(crate) fn keep(window: &Arc<Window>, borderless: bool, opened: Opened) {
    // SAFETY: SDL's window, just made on this thread.
    let sdl_id = unsafe { SDL_GetWindowID(opened.sdl).0 };
    OPEN.with(|open| {
        open.borrow_mut().push(Shell {
            window: Arc::clone(window),
            sdl: opened.sdl,
            sdl_id,
            fills: borderless,
            layout: Layout::default(),
            density: 1.0,
            input: opened.input,
            grab_asked: false,
            os: opened.state,
            cursor: CursorCache::default(),
            over_image: false,
            closed: false,
            shown: None,
            released: false,
        });
    });
    with_shell(window.id(), |shell| {
        // Before the layout, which lets the render thread draw: once the window has drawn, the
        // display tells a resumed VM's guest the modes it offers (`Screen::settled`), and without
        // the screen's rates it would tell a list cut short, then the whole one.
        if borderless {
            shell.tell_screen();
        } else if let Some(screen) = crate::screens::screen_for_port(window.port()) {
            // The display was made at this screen's rate, or, where no screen was known yet, at
            // 60 Hz: SDL says nothing of a window that stays on the screen it opens on.
            shell.window.is_on(Some(screen));
        }
        shell.relayout();
        shell.stood();
        os::drag_in_install(shell);
    });
    log::info!(
        "window {:?} open: {}, {}x{} points",
        window.title(),
        if borderless { "borderless" } else { "windowed" },
        opened.asked.0,
        opened.asked.1
    );
}

/// Window `id`'s display ended: its input lets go ([`ended`]) and it hides; SDL's window goes
/// once its OS lets it go ([`os::close`]).
pub(crate) fn close(id: u64) {
    let gone = with_shell(id, |shell| {
        ended(shell);
        shell.closed = true;
        os::close(shell) || shell.released
    });
    if gone == Some(true) {
        destroy(id);
    }
    follow_video();
}

/// Keeps the host's screen on while the guest plays a video and a window shows it, and lets it go
/// otherwise (`crate::awake`).
pub(crate) fn follow_video() {
    let shows = |shell: &Shell| !shell.closed && shell.window.surface().is_visible();
    crate::awake::follow(
        || !each_open(|shell| shows(shell).then_some(())).is_empty(),
        crate::sdl::keep_screen_on,
    );
}

/// Window `id`'s render thread let its surface go: SDL's window goes where the display has ended.
pub(crate) fn released(id: u64) {
    let gone = with_shell(id, |shell| {
        shell.released = true;
        shell.closed
    });
    if gone == Some(true) {
        destroy(id);
    }
}

/// Destroys window `id`'s SDL window and forgets it.
fn destroy(id: u64) {
    let shell = OPEN.with(|open| {
        let mut open = open.borrow_mut();
        let at = open.iter().position(|s| s.window.id() == id)?;
        Some(open.remove(at))
    });
    if let Some(shell) = shell {
        let sdl = shell.sdl;
        let title = shell.window.title().to_owned();
        os::destroy(shell);
        // SAFETY: the window is SDL's, on this thread; its OS and render thread have let go.
        unsafe { SDL_DestroyWindow(sdl) };
        log::info!("window {title:?} closed");
    }
}

/// The guest of window `id` set a mode: the image is laid out again.
pub(crate) fn guest_mode_changed(id: u64) {
    with_shell(id, Shell::relayout);
}

/// The guest of window `id` changed its cursor or showed or hid it.
pub(crate) fn cursor_changed(id: u64) {
    with_shell(id, |shell| {
        os::cursor_changed(shell);
        shell.window.take_cursor_refresh();
        shell.refresh_cursor();
    });
}

/// A drag gone past another window's image's edge ended with the guest's cursor over window
/// `id`'s display, at its pixel `at` of `mode`: the window puts the host's pointer over that pixel
/// of its image ([`os::put_pointer`], [`crate::Window::pointer_dropped_from_beyond`]).
pub(crate) fn pointer_dropped(id: u64, at: (u16, u16), mode: (u16, u16)) {
    with_shell(id, |shell| {
        if !shell.closed {
            let point = crate::beyond::point_of(at, shell.layout.image, mode);
            os::put_pointer(shell, point);
        }
    });
}

/// The screens changed: every window lays out again.
pub(crate) fn screens_changed() {
    let ids = each_open(|s| Some(s.window.id()));
    for id in ids {
        with_shell(id, |shell| {
            shell.relayout();
            shell.tell_screen();
        });
    }
}

/// SDL has handed over every event it had queued: each window that an event of the batch showed
/// or hid is drawn or not as the last of them said. SDL sends a suspended Wayland window whose
/// size changes `EXPOSED` and then `OCCLUDED` back to back, so a window woken at the first would
/// present into a surface the compositor does not show, which under FIFO blocks the present
/// until it shows again.
pub(crate) fn batch_over() {
    let mut told = false;
    OPEN.with(|open| {
        for shell in open.borrow_mut().iter_mut() {
            if let Some(shown) = shell.shown.take()
                && !shell.closed
            {
                told = true;
                if shown {
                    shell.window.surface().exposed();
                    shell.shown_again();
                } else {
                    shell.window.surface().set_visible(false);
                }
            }
        }
    });
    if told {
        follow_video();
    }
}

/// Whether the window shows after an event of type `kind`, where `before` is what the batch's
/// earlier events said ([`shows`]): the event's say, else the earlier one.
fn settled(before: Option<bool>, kind: u32) -> Option<bool> {
    shows(kind).or(before)
}

/// An SDL event for a window: its window's, else nothing.
pub(crate) fn event(event: &SDL_Event) {
    // SAFETY: every event starts with its type, and each arm reads the variant its type names.
    let kind = unsafe { event.r#type };
    let sdl_id = match kind {
        k if (SDL_EVENT_WINDOW_FIRST.0..=SDL_EVENT_WINDOW_LAST.0).contains(&k) => unsafe {
            event.window.windowID.0
        },
        k if k == SDL_EVENT_KEY_DOWN.0 || k == SDL_EVENT_KEY_UP.0 => unsafe {
            event.key.windowID.0
        },
        k if k == SDL_EVENT_MOUSE_MOTION.0 => unsafe { event.motion.windowID.0 },
        k if k == SDL_EVENT_MOUSE_BUTTON_DOWN.0 || k == SDL_EVENT_MOUSE_BUTTON_UP.0 => unsafe {
            event.button.windowID.0
        },
        k if k == SDL_EVENT_MOUSE_WHEEL.0 => unsafe { event.wheel.windowID.0 },
        _ => return,
    };
    let Some(id) = window_of(sdl_id) else {
        return;
    };
    with_shell(id, |shell| {
        if !shell.closed {
            shell.event(kind, event);
        }
    });
}

impl Shell {
    /// Tells the display's sink that the window is shown again, or got the keyboard.
    fn shown_again(&self) {
        if let Some(sink) = self.window.sink() {
            sink.shown_again();
        }
    }

    /// Handles `event`, of type `kind`, for this window; a gain or loss of the keyboard is logged
    /// once the grab and the title have followed it ([`Shell::log_focus`]).
    fn event(&mut self, kind: u32, event: &SDL_Event) {
        let focus = focus_of(kind);
        let held_changed = match kind {
            k if k == SDL_EVENT_WINDOW_RESIZED.0 => {
                // SAFETY: a window event.
                let size = unsafe { (event.window.data1, event.window.data2) };
                // On Windows a size of the person's becomes the next the guest is offered whole
                // first, and on Linux and Windows a window that keeps a shape takes whole steps
                // of it: the window is laid out at that size, as SDL tells it.
                if !os::resized(self, size) {
                    self.relayout();
                }
                false
            }
            #[cfg(windows)]
            k if k == SDL_EVENT_WINDOW_MOVED.0 => {
                os::moved(self);
                false
            }
            k if k == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED.0
                || k == SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED.0
                || k == SDL_EVENT_WINDOW_DISPLAY_CHANGED.0
                || k == SDL_EVENT_WINDOW_SAFE_AREA_CHANGED.0 =>
            {
                self.relayout();
                if k == SDL_EVENT_WINDOW_DISPLAY_CHANGED.0 {
                    self.tell_screen();
                }
                false
            }
            k if k == SDL_EVENT_WINDOW_ENTER_FULLSCREEN.0
                || k == SDL_EVENT_WINDOW_LEAVE_FULLSCREEN.0 =>
            {
                let entered = k == SDL_EVENT_WINDOW_ENTER_FULLSCREEN.0;
                #[cfg(windows)]
                os::full_screen_changed(self, entered);
                self.fills = entered;
                self.relayout();
                self.tell_screen();
                false
            }
            k if shows(k).is_some() => {
                self.shown = settled(self.shown, k);
                false
            }
            k if k == SDL_EVENT_WINDOW_CLOSE_REQUESTED.0 => {
                self.close_requested();
                false
            }
            k if k == SDL_EVENT_WINDOW_FOCUS_GAINED.0 => {
                self.shown_again();
                let held_changed = self.input.focus_gained().held_changed;
                self.input.host_caps_lock(os::caps_lock());
                held_changed
            }
            k if k == SDL_EVENT_WINDOW_FOCUS_LOST.0 => {
                CAPS_LOCK.left(os::caps_lock());
                self.input.focus_lost().held_changed
            }
            k if k == SDL_EVENT_WINDOW_MOUSE_ENTER.0 || k == SDL_EVENT_WINDOW_MOUSE_LEAVE.0 => {
                if kind == SDL_EVENT_WINDOW_MOUSE_LEAVE.0 {
                    self.input.pointer_left();
                }
                // SDL's cursor is the process's: another window may have hidden it.
                self.over_image = false;
                self.refresh_cursor();
                false
            }
            _ => os::input_event(self, kind, event),
        };
        self.flush();
        if held_changed {
            self.held_changed();
        }
        if let Some(gained) = focus {
            self.log_focus(gained);
        }
    }

    /// Logs at info that the window gained the keyboard (`gained`) or lost it, with whether SDL
    /// holds its keyboard grab then (`crate::grab::keyboard_line`): SDL takes the grab of a
    /// window that asks for it as the window gains the keyboard, and lets it go as it loses it,
    /// before it hands the event over (read from SDL 3.4.22's code, `SDL_SendWindowEvent`).
    fn log_focus(&self, gained: bool) {
        // SAFETY: the window is SDL's, on this thread.
        let grabbed = unsafe { SDL_GetWindowKeyboardGrab(self.sdl) };
        let change = KeyboardChange::Focus { gained, grabbed };
        let (id, title) = (self.window.id(), self.window.title());
        log::info!(
            "{}",
            grab::keyboard_line(id, title, crate::native::now(), change)
        );
    }

    /// The person closed the window: the input lets go ([`Input::closing`]), and the person is
    /// asked whether to turn the VM off ([`close_asked`]), where the host would hear of it; Turn
    /// Off tells the host, which ends the VM ([`answered`]). The window stays until the display's
    /// release closes it.
    pub(crate) fn close_requested(&mut self) {
        log::info!("window {:?}: closed by the person", self.window.title());
        close_asked(self, close::request);
    }

    /// Sends what the input queued to the host's callbacks, while the window has them
    /// ([`Window::send_each`]), each pointer event telling the window first
    /// ([`Window::pointer_sent`]), and has the OS hold the host's pointer as the input asks
    /// (`os::apply_hold`).
    pub(crate) fn flush(&mut self) {
        self.window
            .send_each(self.input.take(), |callbacks, event| {
                if matches!(event, ToHost::Pointer(_)) {
                    self.window.pointer_sent();
                }
                crate::input::send(callbacks, event);
            });
        os::apply_hold(self);
    }

    /// The keyboard's grab or the window's focus changed: the OS asks for the grab or lets it go
    /// where the input's ask changed ([`os::grab_keyboard`]: as the window opens, at the release
    /// chord, as the window next gains the keyboard, and as the VM stands and goes on), the keys
    /// the OS's side acts on itself follow (Windows' Alt+F4, `os::keys_follow`), and the title
    /// follows.
    pub(crate) fn held_changed(&mut self) {
        let wanted = self.input.holds_keyboard();
        if wanted != self.grab_asked {
            self.grab_asked = wanted;
            os::grab_keyboard(self, wanted);
        }
        #[cfg(windows)]
        os::keys_follow(self);
        self.refresh_title();
    }

    /// Whether the VM or its picture stands may have changed: the window holds neither the keyboard
    /// nor the host's pointer while one does ([`Window::stands`]), and the title follows.
    fn stood(&mut self) {
        self.input.stands(self.window.stands());
        self.flush();
        self.held_changed();
    }

    /// Sets the title: the window's, then why the VM or its picture stands, where it does
    /// ([`Window::title_note`]), then the release chord while something holds
    /// ([`Input::title_suffix`]).
    pub(crate) fn refresh_title(&self) {
        let title = c_string(&format!(
            "{}{}{}",
            self.window.title(),
            self.window.title_note(),
            self.input.title_suffix()
        ));
        // SAFETY: the window is SDL's, on this thread; the title is copied.
        unsafe { SDL_SetWindowTitle(self.sdl, title.as_ptr()) };
    }

    /// Tells the window the host screen it is on now, as its OS places it, where SDL says it moved
    /// to another screen (`SDL_EVENT_WINDOW_DISPLAY_CHANGED`), where the screens change and where
    /// it goes full screen or leaves it, and a borderless window at its opening too; at no other
    /// time. A window that fills its screen, borderless or full screen, is told that screen
    /// ([`Window::fills`], [`os::filled_screen`]), whose rates its display offers; a titled one
    /// the screen it is on ([`Window::is_on`], [`os::screen_of`]), whose rate alone its display
    /// offers. A titled window's opening tells it the screen it opens for ([`keep`],
    /// [`crate::screens::screen_for_port`]), whose rate its display offers until SDL first says
    /// the window moved: SDL's own answer can be another screen until the compositor shows it.
    /// On Wayland, SDL's answer is the output the compositor last said the window's surface
    /// entered (SDL 3.4.22's `Wayland_GetDisplayForWindow`, read from its code). While the host
    /// has no screen ([`os::no_screens`]), as while its last one sleeps with its link dropped, the
    /// window keeps the one it was told: the display would tell its guest a shorter list of modes,
    /// and the old one again as the screen wakes, and the guest would lose a rate the person set.
    fn tell_screen(&self) {
        if self.closed || os::no_screens() {
            return;
        }
        if self.fills {
            self.window.fills(os::filled_screen(self));
        } else {
            self.window.is_on(os::screen_of(self));
        }
    }

    /// Lays the image out again over the window's size and scale (the module doc), and tells the
    /// render thread. A window laid out keeps its layout while the host has no screen
    /// ([`Shell::tell_screen`]), as a size the window system gives it then is no screen's: the
    /// next change of the screens lays it out again.
    pub(crate) fn relayout(&mut self) {
        if self.layout != Layout::default() && os::no_screens() {
            return;
        }
        let Some((bounds, density)) = os::metrics(self) else {
            return;
        };
        let (mode, shape) = (self.window.mode(), self.window.shape());
        let layout = window_layout(bounds, density, mode, shape, self.fills, |density| {
            os::screen_scale(self, density)
        });
        if layout != self.layout || density.to_bits() != self.density.to_bits() {
            log::debug!("layout: {bounds:?} points at {density} pixels a point: {layout:?}");
            self.layout = layout;
            self.density = density;
            self.refresh_cursor();
        }
        self.window.surface().set_layout(layout);
        #[cfg(target_os = "linux")]
        os::laid_out(self);
    }

    /// The pointer moved to `point` (in points): the cursor changes as it enters or leaves the
    /// image.
    pub(crate) fn pointer_over(&mut self, point: (f64, f64)) {
        let over = geometry::contains(self.layout.image, point);
        if over != self.over_image {
            self.over_image = over;
            self.refresh_cursor();
        }
    }

    /// Sets the cursor: over the image the guest's, or none while the guest hides its own or the
    /// window draws it itself (`handle`'s module doc); the host's arrow elsewhere, before the
    /// guest has set one, and while a question is open in the window ([`os::asks`]). SDL's cursor
    /// is the process's, so only the window the pointer is in (SDL's mouse focus) sets it
    /// ([`cursor_step`]).
    ///
    /// On Windows, guest cursors are built as static Win32 `HCURSOR` handles (`CreateIconIndirect`,
    /// 32×32 or 64×64 hardware plane) and served directly by `WM_SETCURSOR` in `native/windows.rs`,
    /// bypassing SDL3's `ACON` animated cursor wrapper unless disabled via
    /// `REIMS_VGPU_NATIVE_CURSOR=0`.
    pub(crate) fn refresh_cursor(&mut self) {
        let guest = self.window.guest();
        // SAFETY: SDL's video runs on this thread.
        let has_pointer = unsafe { SDL_GetMouseFocus() } == self.sdl;
        let hidden = !guest.host_cursor_visible() && guest.cursor.is_some();
        let over_image = self.over_image && !os::asks(self);
        #[cfg(target_os = "windows")]
        {
            if super::cursor::native_cursor_enabled() {
                if self.input.is_locked() {
                    os::set_native_cursor(self, None, true, has_pointer);
                    self.cursor.drop_retired();
                    return;
                }
                match cursor_step(has_pointer, over_image, hidden) {
                    CursorStep::Leave => {
                        // Clear any cached guest/hidden override when the pointer is not over this
                        // window so a subsequent `WM_SETCURSOR` before `MOUSE_ENTER` never flashes
                        // a stale or hidden cursor (`apply_now = false` leaves other windows alone).
                        os::set_native_cursor(self, None, false, false);
                        self.cursor.drop_retired();
                    }
                    CursorStep::Hide => {
                        os::set_native_cursor(self, None, true, true);
                        self.cursor.drop_retired();
                    }
                    CursorStep::Guest => {
                        let mode = guest.mode.unwrap_or((0, 0));
                        let per_pixel = geometry::cursor_points_per_pixel(self.layout.image, mode);
                        let built =
                            self.cursor
                                .cursor(guest.cursor.as_deref(), per_pixel, self.density);
                        if let Some(handle) = built.and_then(|c| c.native_handle()) {
                            // Install the new handle BEFORE dropping any retired HCURSOR.
                            os::set_native_cursor(self, Some(handle), false, true);
                        } else if let Some(raw) = built.and_then(|c| c.sdl_raw()) {
                            // `CreateIconIndirect` failed: hand `WM_SETCURSOR` back to SDL and
                            // activate the fallback SDL cursor cleanly.
                            os::set_native_cursor(self, None, false, false);
                            // SAFETY: SDL's video runs on this UI thread; `raw` is live.
                            unsafe {
                                SDL_SetCursor(raw);
                                SDL_ShowCursor();
                            }
                        } else {
                            os::set_native_cursor(self, None, false, true);
                        }
                        self.cursor.drop_retired();
                    }
                    CursorStep::Arrow => {
                        os::set_native_cursor(self, None, false, true);
                        self.cursor.drop_retired();
                    }
                }
                return;
            }
            // `REIMS_VGPU_NATIVE_CURSOR=0`: keep `WM_SETCURSOR` on pass-through and use SDL.
            os::set_native_cursor(self, None, false, false);
            let ours = match cursor_step(has_pointer, over_image, hidden) {
                CursorStep::Leave => {
                    self.cursor.drop_retired();
                    return;
                }
                CursorStep::Hide => {
                    // SAFETY: SDL's video runs on this thread.
                    unsafe { SDL_HideCursor() };
                    self.cursor.drop_retired();
                    return;
                }
                CursorStep::Guest => {
                    let mode = guest.mode.unwrap_or((0, 0));
                    let per_pixel = geometry::cursor_points_per_pixel(self.layout.image, mode);
                    self.cursor
                        .cursor(guest.cursor.as_deref(), per_pixel, self.density)
                        .and_then(|c| c.sdl_raw())
                }
                CursorStep::Arrow => None,
            };
            // SAFETY: SDL's video runs on this thread; the cursor is one it made, or its default.
            unsafe {
                SDL_SetCursor(ours.unwrap_or_else(|| SDL_GetDefaultCursor()));
                SDL_ShowCursor();
            }
            self.cursor.drop_retired();
        }
        #[cfg(not(target_os = "windows"))]
        {
            let ours = match cursor_step(has_pointer, over_image, hidden) {
                CursorStep::Leave => return,
                CursorStep::Hide => {
                    // SAFETY: SDL's video runs on this thread.
                    unsafe { SDL_HideCursor() };
                    self.cursor.drop_retired();
                    return;
                }
                CursorStep::Guest => {
                    let mode = guest.mode.unwrap_or((0, 0));
                    let per_pixel = geometry::cursor_points_per_pixel(self.layout.image, mode);
                    self.cursor
                        .cursor(guest.cursor.as_deref(), per_pixel, self.density)
                        .map(|c| c.raw())
                }
                CursorStep::Arrow => None,
            };
            // SAFETY: SDL's video runs on this thread; the cursor is one it made, or its default.
            unsafe {
                SDL_SetCursor(ours.unwrap_or_else(|| SDL_GetDefaultCursor()));
                SDL_ShowCursor();
            }
            self.cursor.drop_retired();
        }
    }
}

/// What a window's refresh does to SDL's cursor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CursorStep {
    /// Nothing: the pointer is in another window, or in none.
    Leave,
    /// Hides it: the guest hides its own, or the window draws it.
    Hide,
    /// The guest's, else the host's arrow where the guest has set none.
    Guest,
    /// The host's arrow.
    Arrow,
}

/// What a window's refresh does to SDL's cursor, which is the process's: a window the pointer is
/// not in (`has_pointer`, SDL's mouse focus) leaves it as it is, so that another display's window,
/// whose guest changes its cursor or whose layout changes, does not set the arrow over the image
/// the pointer is in; the window the pointer is in sets it over its image (`over_image`), hidden
/// where the guest hides its own (`hidden`), and the arrow elsewhere.
fn cursor_step(has_pointer: bool, over_image: bool, hidden: bool) -> CursorStep {
    match (has_pointer, over_image, hidden) {
        (false, _, _) => CursorStep::Leave,
        (true, true, true) => CursorStep::Hide,
        (true, true, false) => CursorStep::Guest,
        (true, false, _) => CursorStep::Arrow,
    }
}

/// Logs that SDL refused `what` for the window titled `title`.
pub(crate) fn refused(what: &str, title: &str) {
    log::warn!(
        kind:% = what;
        "window {title:?}: {what}: {}",
        sdl_error()
    );
}

/// Whether an event of type `kind` gave the window the keyboard (`true`) or took it away; `None`
/// for any other.
fn focus_of(kind: u32) -> Option<bool> {
    match kind {
        k if k == SDL_EVENT_WINDOW_FOCUS_GAINED.0 => Some(true),
        k if k == SDL_EVENT_WINDOW_FOCUS_LOST.0 => Some(false),
        _ => None,
    }
}

/// Whether a window event of type `kind` shows the window to the person, or hides it: shown,
/// exposed or restored; hidden, minimized or covered (`SDL_EVENT_WINDOW_OCCLUDED`, which SDL
/// sends on Wayland for a window the compositor suspends, and on X11 for one its window manager
/// hides without closing).
/// `None` for any other event.
fn shows(kind: u32) -> Option<bool> {
    match kind {
        k if k == SDL_EVENT_WINDOW_SHOWN.0
            || k == SDL_EVENT_WINDOW_EXPOSED.0
            || k == SDL_EVENT_WINDOW_RESTORED.0 =>
        {
            Some(true)
        }
        k if k == SDL_EVENT_WINDOW_HIDDEN.0
            || k == SDL_EVENT_WINDOW_MINIMIZED.0
            || k == SDL_EVENT_WINDOW_OCCLUDED.0 =>
        {
            Some(false)
        }
        _ => None,
    }
}

/// The steps of a close the person asks for ([`close_asked`]) and of the display's end
/// ([`ended`]).
trait Closing {
    /// The input lets go, every key and button held going up.
    fn let_go(&mut self);
    /// What the input queued goes to the host.
    fn flush(&mut self);
    /// The keyboard's grab goes, where the window asked for it.
    fn ungrab(&mut self);
    /// Whether the host would hear of a close: the window lives, and the host gave a close
    /// callback.
    fn host_hears(&self) -> bool;
    /// The person is asked whether to turn the VM off; the answer comes to [`answered`].
    fn ask(&mut self);
    /// The host is told of the close.
    fn tell_host(&mut self);
}

impl Closing for Shell {
    fn let_go(&mut self) {
        self.input.closing();
    }

    fn flush(&mut self) {
        Shell::flush(self);
    }

    fn ungrab(&mut self) {
        if self.grab_asked {
            self.grab_asked = false;
            os::grab_keyboard(self, false);
        }
    }

    fn host_hears(&self) -> bool {
        self.window
            .callbacks()
            .is_some_and(|callbacks| callbacks.close.is_some())
    }

    fn ask(&mut self) {
        let ids = vec![self.window.id()];
        os::ask(self, ids);
    }

    fn tell_host(&mut self) {
        if let Some(close) = self.window.callbacks().and_then(|c| c.close) {
            close();
        }
    }
}

/// A close the person asks for, in order: the input lets go ([`let_go_for_close`]), and only
/// then is the person asked, so the guest gets the key-ups before the question takes the
/// keyboard; or, as `request` decides (`crate::close::request`), nothing more, where the host
/// would not hear of it, or the host is told at once, where the person already chose Turn Off.
fn close_asked(c: &mut impl Closing, request: impl FnOnce(bool) -> Step) {
    let_go_for_close(c);
    match request(c.host_hears()) {
        Step::Nothing | Step::Resume => {}
        Step::Ask => c.ask(),
        Step::Tell => c.tell_host(),
    }
}

/// A close's letting go, in order: the input lets go, and what it queued (the key-ups and the
/// pointer's buttons up) goes to the host. The keyboard's grab stays, so after a cancel the input
/// goes on as before.
fn let_go_for_close(c: &mut impl Closing) {
    c.let_go();
    c.flush();
}

/// The GPU's device of window `id`, which showed frames, is lost and its picture stands still: the
/// person is told as a close asks ([`close_asked`], `crate::close`), the title says so, and the
/// window holds neither the keyboard nor the host's pointer from then on ([`Shell::stood`]).
pub(crate) fn gpu_lost(id: u64) {
    with_shell(id, |shell| {
        if !shell.closed {
            close_asked(shell, close::gpu_lost);
            shell.stood();
        }
    });
}

/// Why the VM stands changed: window `id`'s title and its hold of the keyboard and the host's
/// pointer follow ([`Shell::stood`]), and while the VM is stopped the person is told as a close asks
/// ([`close_asked`], `crate::close`).
pub(crate) fn standing_changed(id: u64) {
    with_shell(id, |shell| {
        if !shell.closed {
            if close::stands() {
                close_asked(shell, close::standing_changed);
            }
            shell.stood();
        }
    });
}

/// The person answered the question a close asked ([`close_asked`]) for windows `ids`: Turn Off
/// tells each one's host, which ends the VM; Resume has the first one's run it again; Cancel, or a question that could not show, tells
/// none, and the VM runs on (`crate::close::answered`). A window whose display has ended tells
/// nothing: its host's callbacks are gone.
pub(crate) fn answered(ids: &[u64], answer: Answer) {
    follow(close::answered(answer), ids);
}

/// Does `step` for windows `ids`: Ask over the first window for them all, cancelled where it is
/// gone; Tell tells each one's host; Resume has the first one's run the VM again, as they are one
/// VM's.
fn follow(step: Step, ids: &[u64]) {
    match step {
        Step::Nothing => {}
        Step::Ask => {
            let asked = ids
                .first()
                .and_then(|&first| with_shell(first, |shell| os::ask(shell, ids.to_vec())));
            if asked.is_none() {
                answered(ids, Answer::Cancel);
            }
        }
        Step::Tell => {
            for &id in ids {
                with_shell(id, |shell| shell.tell_host());
            }
        }
        Step::Resume => {
            let resume = (ids.first())
                .and_then(|&id| with_shell(id, |shell| shell.window.callbacks()))
                .flatten()
                .and_then(|callbacks| callbacks.resume);
            if let Some(resume) = resume {
                resume();
            }
        }
    }
}

/// The display's end, in order, as AppKit's window closes (`DisplayView::window_closing`): the
/// input lets go, what it queued goes to the host, and the keyboard's grab goes, so none stays on
/// the window as it hides. The title and the cursor are left: the window no longer shows, and
/// SDL's cursor is the process's, which another window sets as the pointer enters it.
fn ended(c: &mut impl Closing) {
    c.let_go();
    c.flush();
    c.ungrab();
}

/// Whether a window waits for the person's drag to end before it takes whole steps of its shape
/// (X11: `native/sdl_thread/sdl.rs`, `settle`), for which the UI thread looks again soon.
#[cfg(target_os = "linux")]
pub(crate) fn settling() -> bool {
    !each_open(|s| (!s.closed && os::settling(s)).then_some(())).is_empty()
}

/// Each window that waits for the person's drag to end takes whole steps of its shape where the
/// drag has ended (`native/sdl_thread/sdl.rs`, `settle`).
#[cfg(target_os = "linux")]
pub(crate) fn settle() {
    let ids = each_open(|s| (!s.closed && os::settling(s)).then(|| s.window.id()));
    for id in ids {
        with_shell(id, os::settle);
    }
}

/// How long the UI thread may wait at `now`, in ms, while a touchpad's gesture is under way in a
/// window's guest: none where none is.
#[cfg(target_os = "linux")]
pub(crate) fn swipe_wait(now: u64) -> Option<i32> {
    each_open(|s| s.input.swipe_wait(now)).into_iter().min()
}

/// A touchpad's fingers lifted, at `at` in ns: the gesture under way in a window's guest ends.
#[cfg(target_os = "linux")]
pub(crate) fn fingers_lifted(at: u64) {
    let ids = each_open(|s| (!s.closed).then(|| s.window.id()));
    for id in ids {
        with_shell(id, |shell| {
            shell.input.fingers_lifted(at);
            shell.flush();
        });
    }
}

/// The compositor took the keyboard from the window that has it with no focus change SDL reports
/// (on X11 another client's grab, `super::os`'s module doc): its input lifts every key and button
/// held, and what that queued goes to the host.
#[cfg(target_os = "linux")]
pub(crate) fn keyboard_taken() {
    let ids = each_open(|s| (!s.closed).then(|| s.window.id()));
    for id in ids {
        with_shell(id, |shell| {
            shell.input.keyboard_taken();
            shell.flush();
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::close::Topic;

    /// Only the window the pointer is in sets SDL's cursor, which is the process's: another
    /// window's refresh leaves it as it is, whatever it shows
    #[test]
    fn a_window_the_pointer_is_not_in_leaves_the_cursor() {
        for over_image in [false, true] {
            for hidden in [false, true] {
                assert_eq!(
                    cursor_step(false, over_image, hidden),
                    CursorStep::Leave,
                    "over the image {over_image}, hidden {hidden}"
                );
            }
        }
        assert_eq!(cursor_step(true, true, false), CursorStep::Guest);
        assert_eq!(cursor_step(true, true, true), CursorStep::Hide);
        assert_eq!(cursor_step(true, false, false), CursorStep::Arrow);
        assert_eq!(cursor_step(true, false, true), CursorStep::Arrow);
    }

    /// A close's steps, recorded.
    struct Recorded {
        /// Whether the host would hear of a close.
        hears: bool,
        /// The steps, in order.
        steps: Vec<&'static str>,
    }

    impl Recorded {
        /// A window whose host hears of a close.
        fn new() -> Recorded {
            Recorded {
                hears: true,
                steps: Vec::new(),
            }
        }
    }

    impl Closing for Recorded {
        fn let_go(&mut self) {
            self.steps.push("let go");
        }

        fn flush(&mut self) {
            self.steps.push("flush");
        }

        fn ungrab(&mut self) {
            self.steps.push("ungrab");
        }

        fn host_hears(&self) -> bool {
            self.hears
        }

        fn ask(&mut self) {
            self.steps.push("ask");
        }

        fn tell_host(&mut self) {
            self.steps.push("tell host");
        }
    }

    /// The person's close lets the input go and sends what it queued, and asks last, telling the
    /// host nothing yet; the keyboard's grab stays
    #[test]
    fn a_close_sends_the_key_ups_before_it_asks_and_keeps_the_grab() {
        let mut asks = close::Asks::default();
        let mut window = Recorded::new();
        close_asked(&mut window, |hears| asks.request(hears, Topic::TurnOff));
        assert_eq!(window.steps, ["let go", "flush", "ask"]);
    }

    /// A close whose host would not hear of it lets the input go and asks nothing; once the
    /// person has chosen Turn Off, a later close tells the host with no question, and a cancelled
    /// one leaves the next close to ask again
    #[test]
    fn a_close_asks_where_the_host_hears_and_tells_it_once_turned_off() {
        let mut asks = close::Asks::default();
        let mut unheard = Recorded::new();
        unheard.hears = false;
        close_asked(&mut unheard, |hears| asks.request(hears, Topic::TurnOff));
        assert_eq!(unheard.steps, ["let go", "flush"]);

        let mut first = Recorded::new();
        close_asked(&mut first, |hears| asks.request(hears, Topic::TurnOff));
        assert_eq!(first.steps, ["let go", "flush", "ask"]);
        assert_eq!(asks.answered(Answer::Cancel, Topic::TurnOff), Step::Nothing);
        let mut again = Recorded::new();
        close_asked(&mut again, |hears| asks.request(hears, Topic::TurnOff));
        assert_eq!(again.steps, ["let go", "flush", "ask"]);
        assert_eq!(asks.answered(Answer::TurnOff, Topic::TurnOff), Step::Tell);
        let mut later = Recorded::new();
        close_asked(&mut later, |hears| asks.request(hears, Topic::TurnOff));
        assert_eq!(later.steps, ["let go", "flush", "tell host"]);
    }

    /// The display's end lets the input go and sends what it queued, then lets go of the
    /// keyboard's grab
    #[test]
    fn the_end_lets_go_of_the_grab() {
        let mut window = Recorded::new();
        ended(&mut window);
        assert_eq!(window.steps, ["let go", "flush", "ungrab"]);
    }

    /// A window hidden, minimized or covered (a Wayland compositor's suspended one) stops
    /// drawing until it is shown, restored or exposed again; no other event says either
    #[test]
    fn a_covered_window_stops_drawing_until_exposed() {
        for hides in [
            SDL_EVENT_WINDOW_HIDDEN,
            SDL_EVENT_WINDOW_MINIMIZED,
            SDL_EVENT_WINDOW_OCCLUDED,
        ] {
            assert_eq!(shows(hides.0), Some(false), "{}", hides.0);
        }
        for shows_it in [
            SDL_EVENT_WINDOW_SHOWN,
            SDL_EVENT_WINDOW_EXPOSED,
            SDL_EVENT_WINDOW_RESTORED,
        ] {
            assert_eq!(shows(shows_it.0), Some(true), "{}", shows_it.0);
        }
        for other in [
            SDL_EVENT_WINDOW_RESIZED,
            SDL_EVENT_WINDOW_FOCUS_LOST,
            SDL_EVENT_WINDOW_MOUSE_LEAVE,
            SDL_EVENT_KEY_DOWN,
        ] {
            assert_eq!(shows(other.0), None, "{}", other.0);
        }
    }

    /// Within one batch of events the last that shows or hides the window decides: a suspended
    /// Wayland window's `EXPOSED` then `OCCLUDED` leaves it hidden, and other events say nothing
    #[test]
    fn the_last_show_or_hide_of_a_batch_decides() {
        let batch = |kinds: &[SDL_EventType]| kinds.iter().fold(None, |s, k| settled(s, k.0));
        let resized = SDL_EVENT_WINDOW_RESIZED;
        assert_eq!(
            batch(&[SDL_EVENT_WINDOW_EXPOSED, SDL_EVENT_WINDOW_OCCLUDED, resized]),
            Some(false)
        );
        assert_eq!(
            batch(&[SDL_EVENT_WINDOW_OCCLUDED, resized, SDL_EVENT_WINDOW_EXPOSED]),
            Some(true)
        );
        assert_eq!(batch(&[resized, SDL_EVENT_WINDOW_FOCUS_LOST]), None);
    }
}
