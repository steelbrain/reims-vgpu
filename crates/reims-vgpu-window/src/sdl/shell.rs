//! A display's SDL window, on SDL's thread: its opening, size, title and layout, its events, and
//! its end. The windows open are kept here, by the [`Window`]'s id, for SDL's thread alone. What
//! each OS does its own way (where the window opens and how it follows the guest's mode, its
//! surface, its input, its end) is its [`os`]'s.
//!
//! **Opening.** A window opens on the screen [`crate::screens::screen_for_port`] picks for the
//! display's port, else on the main screen. Windowed (the default), its content is the guest's
//! mode, else the first mode the display offers, else [`DEFAULT_MODE`], at one guest pixel per
//! host point, shrunk to fit the screen ([`crate::geometry::initial_content_size`]), on whole
//! pixels at the screen's scale, and never below [`MIN_CONTENT`]. Borderless
//! (`REIMS_VGPU_WINDOW_BORDERLESS=1`), it fills its screen.
//!
//! **Following the guest's mode.** Until the person resizes it (an edge, tiling, maximizing or
//! zooming, full screen), a windowed window follows the guest's mode: each mode change resizes its
//! content as it would open. A resize the library did not ask for, more than a point off the size
//! it asked for ([`is_asked`]), is the person's, which ends the following; from then on a mode
//! change re-fits the image and the window keeps its size.
//!
//! **The layout.** Whenever the window's size, its scale or the guest's mode changes, the image is
//! laid out again ([`geometry::layout`]) over the window's points at its pixels per point
//! ([`os::metrics`]), inside the room the OS keeps clear ([`os::insets`]), on a screen of the scale
//! the guest is told ([`os::screen_scale`]: the window's pixels a point where SDL's sizes are
//! points, else its screen's content scale), and the render thread draws a changed one: the
//! drawable is the window's size in pixels, one pixel per screen pixel at any scale.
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
//! display, so the window stays resizable and one click on another window leaves.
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
use crate::geometry::{self, Layout};
use crate::handle::Window;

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
    /// Whether it follows the guest's mode (the module doc).
    pub(crate) follows_guest: bool,
    /// The size in points the library last asked for: a resize to another is the person's.
    pub(crate) asked: (i32, i32),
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
fn window_of(sdl_id: u32) -> Option<u64> {
    each_open(|s| (s.sdl_id == sdl_id).then(|| s.window.id()))
        .first()
        .copied()
}

/// Whether a window resized to `size` points is at the size the library asked for, `asked`:
/// within a point each way, which a compositor's rounding at a fractional scale takes (KWin gives
/// 1920×1199 points for 1920×1200 at 190%).
fn is_asked(size: (i32, i32), asked: (i32, i32)) -> bool {
    (size.0 - asked.0).abs() <= 1 && (size.1 - asked.1).abs() <= 1
}

/// A window's guest ratio and the last ratio SDL accepted.
pub(crate) struct AspectLock {
    desired_aspect: Option<f32>,
    applied_aspect: Option<f32>,
    resizes: Vec<ResizeRequest>,
}

struct ResizeRequest {
    from: (i32, i32),
    to: (i32, i32),
}

impl AspectLock {
    fn new(enabled: bool, mode: (u16, u16)) -> Self {
        Self {
            desired_aspect: if enabled {
                geometry::aspect_ratio(mode)
            } else {
                None
            },
            applied_aspect: None,
            resizes: Vec::new(),
        }
    }

    fn pending(&self) -> Option<f32> {
        self.desired_aspect.filter(|target| {
            self.applied_aspect
                .is_none_or(|applied| (applied - target).abs() > 1e-4)
        })
    }

    fn set_mode(&mut self, mode: (u16, u16)) -> bool {
        let Some(target) = geometry::aspect_ratio(mode) else {
            return false;
        };
        self.desired_aspect = Some(target);
        true
    }

    fn guest_mode_requests(
        &mut self,
        mode: (u16, u16),
        can_resize: bool,
        follows_guest: bool,
    ) -> (Option<f32>, bool) {
        let changed = self.set_mode(mode);
        let ratio = if changed && can_resize {
            self.pending()
        } else {
            None
        };
        (ratio, can_resize && follows_guest)
    }

    fn pending_after_event(&self, kind: u32, can_resize: impl FnOnce() -> bool) -> Option<f32> {
        if ![
            SDL_EVENT_WINDOW_RESIZED.0,
            SDL_EVENT_WINDOW_RESTORED.0,
            SDL_EVENT_WINDOW_LEAVE_FULLSCREEN.0,
        ]
        .contains(&kind)
            && !(cfg!(windows) && kind == SDL_EVENT_WINDOW_MOVED.0)
        {
            return None;
        }
        self.pending().filter(|_| can_resize())
    }

    fn apply(&mut self, sdl: *mut SDL_Window, ratio: f32, title: &str) -> Option<(i32, i32)> {
        let current = window_size(sdl);
        // SDL's aspect setter starts with the last unacknowledged size or the floating size.
        let base = self
            .resizes
            .last()
            .filter(|request| request.from == current)
            .map_or(current, |request| request.to);
        let expected = constrained_size(sdl, base, ratio);
        // SAFETY: the window lives on the calling SDL video thread.
        if !unsafe { SDL_SetWindowAspectRatio(sdl, ratio, ratio) } {
            refused("could not lock the window's aspect ratio", title);
            return None;
        }
        self.applied_aspect = Some(ratio);
        self.expect_resize(current, expected);
        Some(expected)
    }

    pub(crate) fn expect_resize(&mut self, from: (i32, i32), to: (i32, i32)) {
        const MAX_PENDING_RESIZES: usize = 32;
        let previous = self.resizes.last().map_or(from, |request| request.to);
        if to != previous {
            if self.resizes.len() == MAX_PENDING_RESIZES {
                self.resizes.remove(0);
            }
            self.resizes.push(ResizeRequest { from, to });
        }
    }

    fn keeps_following(&mut self, size: (i32, i32), asked: (i32, i32), following: bool) -> bool {
        let program = self
            .resizes
            .iter()
            .rposition(|request| is_asked(size, request.to));
        if let Some(confirmed) = program {
            // SDL can coalesce older size events into the one that acknowledges a later request.
            self.resizes.drain(..=confirmed);
        }
        following && (program.is_some() || is_asked(size, asked))
    }
}

pub(crate) fn window_size(sdl: *mut SDL_Window) -> (i32, i32) {
    let mut size = (0, 0);
    // SAFETY: the window lives on the calling SDL video thread; both outputs are writable.
    unsafe { SDL_GetWindowSize(sdl, &mut size.0, &mut size.1) };
    size
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "matches SDL's float sizing arithmetic"
)]
fn constrained_size(sdl: *mut SDL_Window, size: (i32, i32), ratio: f32) -> (i32, i32) {
    let (mut w, mut h) = size;
    let aspect = w as f32 / h as f32;
    if aspect > ratio {
        w = (h as f32 * ratio).round() as i32;
    } else if aspect < ratio {
        h = (w as f32 / ratio).round() as i32;
    }
    let (mut min_w, mut min_h, mut max_w, mut max_h) = (0, 0, 0, 0);
    // SAFETY: the window lives on the calling SDL video thread; the outputs are writable.
    unsafe {
        SDL_GetWindowMinimumSize(sdl, &mut min_w, &mut min_h);
        SDL_GetWindowMaximumSize(sdl, &mut max_w, &mut max_h);
    }
    // SDL_SetWindowSize applies size limits after the aspect constraint; zero means no limit.
    (
        w.max(min_w).min(if max_w > 0 { max_w } else { i32::MAX }),
        h.max(min_h).min(if max_h > 0 { max_h } else { i32::MAX }),
    )
}

impl Shell {
    /// Resizes to the guest's requested size, tracking SDL's constrained request when locked.
    #[cfg(not(target_os = "macos"))]
    pub(crate) fn request_follow_size(&mut self, size: (i32, i32)) {
        let expected = self
            .os
            .aspect
            .applied_aspect
            .map_or(size, |ratio| constrained_size(self.sdl, size, ratio));
        if expected == self.asked {
            return;
        }
        if self.os.aspect.applied_aspect.is_some() {
            let current = window_size(self.sdl);
            // SAFETY: the window lives on the calling SDL video thread.
            if unsafe { SDL_SetWindowSize(self.sdl, size.0, size.1) } {
                self.os.aspect.expect_resize(current, expected);
                self.asked = expected;
            }
        } else {
            self.asked = size;
            // SAFETY: the window lives on the calling SDL video thread.
            unsafe { SDL_SetWindowSize(self.sdl, size.0, size.1) };
        }
    }

    fn can_resize_for_aspect(&self) -> bool {
        // SAFETY: the window lives on the calling SDL video thread.
        let flags = unsafe { SDL_GetWindowFlags(self.sdl) };
        can_apply_aspect(flags, os::blocks_aspect(self))
    }

    fn apply_aspect(&mut self, ratio: f32) {
        if let Some(expected) = self.os.aspect.apply(self.sdl, ratio, self.window.title()) {
            self.asked = expected;
        }
    }
}

/// Opens a ratio lock for the current mode; a borderless window keeps the ratio pending.
pub(crate) fn open_aspect(
    sdl: *mut SDL_Window,
    mode: (u16, u16),
    borderless: bool,
    window: &Window,
) -> AspectLock {
    let mut aspect = AspectLock::new(crate::env::settings().lock_aspect, mode);
    if !borderless && let Some(ratio) = aspect.pending() {
        aspect.apply(sdl, ratio, window.title());
    }
    aspect
}

/// The size requested by the initial aspect lock, if it changed the opening size.
pub(crate) fn aspect_open_size(aspect: &AspectLock, size: (i32, i32)) -> (i32, i32) {
    aspect.resizes.last().map_or(size, |request| request.to)
}

/// Records the guest mode's ratio, applies it if allowed, and says whether to follow the mode.
pub(crate) fn sync_aspect(shell: &mut Shell, mode: (u16, u16)) -> bool {
    if !crate::env::settings().lock_aspect {
        return shell.follows_guest;
    }
    let can_resize = shell.can_resize_for_aspect();
    let (ratio, follow) =
        shell
            .os
            .aspect
            .guest_mode_requests(mode, can_resize, shell.follows_guest);
    if let Some(ratio) = ratio {
        shell.apply_aspect(ratio);
    }
    follow
}

/// Applies a changed ratio after an event that can return the window to its floating size.
pub(crate) fn apply_pending_aspect(shell: &mut Shell, kind: u32) {
    if let Some(ratio) = shell
        .os
        .aspect
        .pending_after_event(kind, || shell.can_resize_for_aspect())
    {
        shell.apply_aspect(ratio);
    }
}

fn can_apply_aspect(flags: SDL_WindowFlags, native_fixed_size: bool) -> bool {
    let fixed_size =
        SDL_WINDOW_MINIMIZED | SDL_WINDOW_MAXIMIZED | SDL_WINDOW_FULLSCREEN | SDL_WINDOW_BORDERLESS;
    (flags & (fixed_size | SDL_WINDOW_RESIZABLE)) == SDL_WINDOW_RESIZABLE && !native_fixed_size
}

/// The layout of a window of `bounds` points at `density` pixels a point, inside `insets`, for
/// the guest's `mode` ([`geometry::layout`]), on a screen of the scale `screen_scale` answers for
/// that density ([`os::screen_scale`]), which the guest is told.
pub(crate) fn window_layout(
    bounds: (f64, f64),
    density: f64,
    insets: geometry::Insets,
    mode: Option<(u16, u16)>,
    screen_scale: impl FnOnce(f64) -> f64,
) -> Layout {
    geometry::layout(bounds, density, insets, mode).on_screen_of(screen_scale(density))
}

/// Opens `window`'s SDL window (the module doc), unless the window has ended.
pub(crate) fn open(window: &Arc<Window>) {
    if window.is_closed() || with_shell(window.id(), |_| ()).is_some() {
        return;
    }
    let borderless = crate::env::settings().borderless;
    let taken = each_open(os::frame_of);
    let Some(opened) = os::open(window, borderless, &taken) else {
        return;
    };
    // SAFETY: SDL's window, just made on this thread.
    let sdl_id = unsafe { SDL_GetWindowID(opened.sdl).0 };
    OPEN.with(|open| {
        open.borrow_mut().push(Shell {
            window: Arc::clone(window),
            sdl: opened.sdl,
            sdl_id,
            follows_guest: !borderless && !window.keeps_its_size(),
            asked: opened.asked,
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
        shell.relayout();
        shell.held_changed();
        shell.tell_filled();
    });
    log::info!(
        target: "reims_vgpu_window",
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
}

/// Window `id`'s render thread let its surface go: SDL's window goes where the display has ended.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows")),
    expect(
        dead_code,
        reason = "only the SDL thread's render thread holds SDL's window (Linux, Windows)"
    )
)]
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
        log::info!(target: "reims_vgpu_window", "window {title:?} closed");
    }
}

/// The guest of window `id` set a mode: a window following the guest's mode is resized for it
/// (the module doc), and the image is laid out again.
pub(crate) fn guest_mode_changed(id: u64) {
    let taken = each_open(|s| (s.window.id() != id).then(|| os::frame_of(s)).flatten());
    with_shell(id, |shell| {
        if !shell.closed
            && let Some(mode) = shell.window.mode()
            && os::sync_aspect(shell, mode)
        {
            os::follow(shell, mode, &taken);
        }
        shell.relayout();
    });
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

/// The screens changed: every window takes its OS's say ([`os::screens_changed`]) and lays out
/// again.
pub(crate) fn screens_changed() {
    let ids = each_open(|s| Some(s.window.id()));
    for id in ids {
        with_shell(id, |shell| {
            if !shell.closed {
                os::screens_changed(shell);
            }
            shell.relayout();
            shell.tell_filled();
        });
    }
}

/// SDL has handed over every event it had queued: each window that an event of the batch showed
/// or hid is drawn or not as the last of them said. SDL sends a suspended Wayland window whose
/// size changes `EXPOSED` and then `OCCLUDED` back to back, so a window woken at the first would
/// present into a surface the compositor does not show, which under FIFO blocks the present
/// until it shows again.
pub(crate) fn batch_over() {
    OPEN.with(|open| {
        for shell in open.borrow_mut().iter_mut() {
            if let Some(shown) = shell.shown.take()
                && !shell.closed
            {
                shell.window.surface().set_visible(shown);
            }
        }
    });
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
    /// Handles `event`, of type `kind`, for this window.
    fn event(&mut self, kind: u32, event: &SDL_Event) {
        let held_changed = match kind {
            k if k == SDL_EVENT_WINDOW_RESIZED.0 => {
                // SAFETY: SDL fills these fields for a window resize event.
                let size = unsafe { (event.window.data1, event.window.data2) };
                let follows = self
                    .os
                    .aspect
                    .keeps_following(size, self.asked, self.follows_guest);
                if self.follows_guest && !follows {
                    self.follows_guest = false;
                    log::debug!(
                        target: "reims_vgpu_window",
                        "window {:?} sized by the person: it keeps its size",
                        self.window.title()
                    );
                }
                // On Windows a size of the person's becomes the next the guest is offered whole
                // first, and the window is laid out at that size, as SDL tells it.
                #[cfg(windows)]
                let refitted = os::resized(self, size);
                #[cfg(not(windows))]
                let refitted = false;
                if !refitted {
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
                    self.tell_filled();
                }
                false
            }
            k if k == SDL_EVENT_WINDOW_MAXIMIZED.0 || k == SDL_EVENT_WINDOW_ENTER_FULLSCREEN.0 => {
                self.follows_guest = false;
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
            k if k == SDL_EVENT_WINDOW_FOCUS_GAINED.0 => self.input.focus_gained(),
            k if k == SDL_EVENT_WINDOW_FOCUS_LOST.0 => self.input.focus_lost(),
            k if k == SDL_EVENT_WINDOW_MOUSE_ENTER.0 || k == SDL_EVENT_WINDOW_MOUSE_LEAVE.0 => {
                // SDL's cursor is the process's: another window may have hidden it.
                self.over_image = false;
                self.refresh_cursor();
                false
            }
            _ => os::input_event(self, kind, event),
        };
        os::apply_pending_aspect(self, kind);
        self.flush();
        if held_changed {
            self.held_changed();
        }
    }

    /// The person closed the window: the input lets go ([`os::Input::close_requested`]), and the
    /// person is asked whether to turn the VM off ([`close_asked`]), where the host would hear of
    /// it; Turn Off tells the host, which ends the VM ([`answered`]). The window stays until the
    /// display's release closes it.
    pub(crate) fn close_requested(&mut self) {
        log::info!(
            target: "reims_vgpu_window",
            "window {:?}: closed by the person",
            self.window.title()
        );
        close_asked(self, close::request);
    }

    /// Sends what the input queued to the host's callbacks, while the window has them, and has
    /// the OS hold the host's pointer as the input asks (`os::apply_hold`).
    pub(crate) fn flush(&mut self) {
        self.input.flush(&self.window);
        os::apply_hold(self);
    }

    /// The keyboard's grab or the window's focus changed: the OS asks for the grab or lets it go
    /// where the input's ask changed ([`os::grab_keyboard`]: as the window opens, at the release
    /// chord, and as the window next gains the keyboard), the keys the OS's side acts on itself
    /// follow ([`os::keys_follow`]), and the title follows.
    pub(crate) fn held_changed(&mut self) {
        let wanted = self.input.holds_keyboard();
        if wanted != self.grab_asked {
            self.grab_asked = wanted;
            os::grab_keyboard(self, wanted);
        }
        os::keys_follow(self);
        self.refresh_title();
    }

    /// Sets the title: the window's, then the release chord while something holds
    /// ([`Input::title_suffix`]).
    pub(crate) fn refresh_title(&self) {
        let title = c_string(&format!(
            "{}{}",
            self.window.title(),
            self.input.title_suffix()
        ));
        // SAFETY: the window is SDL's, on this thread; the title is copied.
        unsafe { SDL_SetWindowTitle(self.sdl, title.as_ptr()) };
    }

    /// Tells a borderless window the host screen it fills now ([`Window::filled_screen`]), as its
    /// OS places it ([`os::filled_screen`]): at its opening, when it moves to another screen
    /// (`SDL_EVENT_WINDOW_DISPLAY_CHANGED`) and when the screens change. A titled window is told
    /// nothing, and its display offers the rate of the screen it opened on alone.
    fn tell_filled(&self) {
        if crate::env::settings().borderless && !self.closed {
            self.window.fills(os::filled_screen(self));
        }
    }

    /// Lays the image out again over the window's size and scale (the module doc), and tells the
    /// render thread.
    pub(crate) fn relayout(&mut self) {
        let Some((bounds, density)) = os::metrics(self) else {
            return;
        };
        let insets = os::insets(self);
        let layout = window_layout(bounds, density, insets, self.window.mode(), |density| {
            os::screen_scale(self, density)
        });
        if layout != self.layout || density.to_bits() != self.density.to_bits() {
            log::debug!(
                target: "reims_vgpu_window",
                "layout: {bounds:?} points at {density} pixels a point, insets {insets:?}: \
                 {layout:?}"
            );
            self.layout = layout;
            self.density = density;
            self.refresh_cursor();
        }
        self.window.surface().set_layout(layout);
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
    pub(crate) fn refresh_cursor(&mut self) {
        let guest = self.window.guest();
        // SAFETY: SDL's video runs on this thread.
        let has_pointer = unsafe { SDL_GetMouseFocus() } == self.sdl;
        let hidden = !guest.host_cursor_visible() && guest.cursor.is_some();
        let over_image = self.over_image && !os::asks(self);
        let ours = match cursor_step(has_pointer, over_image, hidden) {
            CursorStep::Leave => return,
            CursorStep::Hide => {
                // SAFETY: SDL's video runs on this thread.
                unsafe { SDL_HideCursor() };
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
        target: "reims_vgpu_window", kind:% = what;
        "window {title:?}: {what}: {}",
        sdl_error()
    );
}

/// Whether a window event of type `kind` shows the window to the person, or hides it: shown,
/// exposed or restored; hidden, minimized or covered (`SDL_EVENT_WINDOW_OCCLUDED`, which SDL
/// sends on Wayland for a window the compositor suspends, and on macOS for one fully covered).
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
    /// The person closed the window: the input lets go, every key and button held going up.
    fn let_go(&mut self);
    /// The display ended: the input lets go as for [`Closing::let_go`].
    fn let_go_at_the_end(&mut self);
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
        self.input.close_requested();
    }

    fn let_go_at_the_end(&mut self) {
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
        Step::Nothing => {}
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

/// The person answered the question a close asked ([`close_asked`]) for windows `ids`: Turn Off
/// tells each one's host, which ends the VM; Cancel, or a question that could not show, tells
/// none, and the VM runs on (`crate::close::answered`). A window whose display has ended tells
/// nothing: its host's callbacks are gone.
pub(crate) fn answered(ids: &[u64], answer: Answer) {
    if close::answered(answer) {
        for &id in ids {
            with_shell(id, |shell| shell.tell_host());
        }
    }
}

/// Quit (macOS), for windows `ids`, the key window's first: each window's input lets go
/// ([`let_go_for_close`]), and one question, over the first window, asks for them all, where any
/// host would hear of it; Turn Off tells each one's host ([`answered`]).
#[cfg_attr(
    not(target_os = "macos"),
    expect(dead_code, reason = "Quit is the macOS application's")
)]
pub(crate) fn quit_asked(ids: &[u64]) {
    let mut hears = false;
    for &id in ids {
        with_shell(id, |shell| {
            let_go_for_close(shell);
            hears |= shell.host_hears();
        });
    }
    match close::request(hears) {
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
    }
}

/// The display's end, in order, as AppKit's window closes (`DisplayView::window_closing`): the
/// input lets go, what it queued goes to the host, and the keyboard's grab goes, so none stays on
/// the window as it hides. The title and the cursor are left: the window no longer shows, and
/// SDL's cursor is the process's, which another window sets as the pointer enters it.
fn ended(c: &mut impl Closing) {
    c.let_go_at_the_end();
    c.flush();
    c.ungrab();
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

    #[test]
    fn aspect_updates_keep_the_latest_valid_ratio_and_skip_equivalent_modes() {
        let mut aspect = AspectLock::new(true, (1920, 1080));
        assert_eq!(aspect.pending(), Some(16.0 / 9.0));
        aspect.applied_aspect = aspect.pending();
        assert!(aspect.set_mode((3840, 2160)));
        assert_eq!(aspect.pending(), None);
        assert!(aspect.set_mode((1920, 1200)));
        assert_eq!(aspect.pending(), Some(8.0 / 5.0));
        assert!(!aspect.set_mode((0, 1200)));
        assert_eq!(aspect.pending(), Some(8.0 / 5.0));

        let mut aspect = AspectLock::new(true, (9999, 10000));
        aspect.applied_aspect = Some(1.0);
        assert!(aspect.pending().is_some());
        assert!(aspect.set_mode((19999, 20000)));
        assert_eq!(aspect.pending(), None);
        assert_eq!(AspectLock::new(false, (1920, 1080)).pending(), None);
        assert_eq!(AspectLock::new(true, (1920, 0)).pending(), None);
    }

    #[test]
    fn fixed_size_windows_defer_aspect_changes_until_floating() {
        let mut aspect = AspectLock::new(true, (1920, 1080));
        aspect.applied_aspect = aspect.pending();
        assert!(aspect.set_mode((2560, 1600)));
        let normal = SDL_WINDOW_RESIZABLE;
        for fixed_size in [
            SDL_WINDOW_MINIMIZED,
            SDL_WINDOW_MAXIMIZED,
            SDL_WINDOW_FULLSCREEN,
            SDL_WINDOW_BORDERLESS,
        ] {
            assert!(!can_apply_aspect(normal | fixed_size, false));
        }
        assert!(!can_apply_aspect(normal, true));
        assert!(can_apply_aspect(normal, false));
        assert_eq!(aspect.pending(), Some(8.0 / 5.0));
        aspect.applied_aspect = aspect.pending();
        assert_eq!(aspect.pending(), None);
    }

    #[test]
    fn a_guest_mode_change_issues_neither_resize_request_while_snapped() {
        let mut aspect = AspectLock::new(true, (1920, 1080));
        aspect.applied_aspect = aspect.pending();
        let flags = SDL_WINDOW_RESIZABLE;
        assert_eq!(
            aspect.guest_mode_requests((2560, 1600), can_apply_aspect(flags, true), true),
            (None, false),
        );
        assert_eq!(aspect.pending(), Some(1.6));
        assert_eq!(
            aspect.guest_mode_requests((2560, 1600), can_apply_aspect(flags, false), true),
            (Some(1.6), true),
        );
        assert_eq!(
            aspect.guest_mode_requests((2560, 1600), can_apply_aspect(flags, false), false),
            (Some(1.6), false),
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_move_checks_the_pending_ratio_against_the_current_snap_state() {
        let mut aspect = AspectLock::new(true, (1920, 1080));
        aspect.applied_aspect = aspect.pending();
        assert!(aspect.set_mode((2560, 1600)));
        let flags = SDL_WINDOW_RESIZABLE;
        let moved = SDL_EVENT_WINDOW_MOVED.0;
        assert_eq!(
            aspect.pending_after_event(moved, || can_apply_aspect(flags, true)),
            None,
        );
        assert_eq!(aspect.pending(), Some(1.6));
        assert_eq!(
            aspect.pending_after_event(moved, || can_apply_aspect(flags, false)),
            Some(1.6),
        );
    }

    #[test]
    fn settled_program_resizes_keep_following_without_masking_later_events() {
        let mut aspect = AspectLock::new(true, (1920, 1080));
        let initial = (1920, 1080);
        let intermediate = (1728, 1080);
        let final_size = (1600, 1000);
        assert!(!aspect.keeps_following(intermediate, initial, true));
        aspect.expect_resize(initial, intermediate);
        aspect.expect_resize(initial, final_size);
        assert!(aspect.keeps_following(intermediate, final_size, true));
        assert!(aspect.keeps_following(final_size, final_size, true));
        assert!(!aspect.keeps_following(intermediate, final_size, true));
    }

    #[test]
    fn a_manual_resize_between_program_resizes_ends_following() {
        let mut aspect = AspectLock::new(true, (1920, 1080));
        let initial = (1920, 1080);
        let intermediate = (1728, 1080);
        let final_size = (1600, 1000);
        aspect.expect_resize(initial, intermediate);
        aspect.expect_resize(initial, final_size);
        let following = aspect.keeps_following(intermediate, final_size, true);
        assert!(following);
        let following = aspect.keeps_following((1520, 950), final_size, following);
        assert!(!following);
        assert!(!aspect.keeps_following(final_size, final_size, following));
        assert!(aspect.resizes.is_empty());
    }

    #[test]
    fn late_program_resizes_still_match_their_requests() {
        let mut aspect = AspectLock::new(true, (1920, 1080));
        let initial = (1920, 1080);
        let intermediate = (1728, 1080);
        let final_size = (1600, 1000);
        aspect.expect_resize(initial, intermediate);
        aspect.expect_resize(initial, final_size);
        let latest_size = (1440, 900);
        aspect.expect_resize(initial, latest_size);
        assert!(aspect.keeps_following((1727, 1080), latest_size, true));
        assert!(aspect.keeps_following(final_size, latest_size, true));
        assert!(aspect.keeps_following(latest_size, latest_size, true));
        assert!(aspect.resizes.is_empty());
    }

    #[test]
    fn coalesced_program_resizes_do_not_mask_a_manual_resize() {
        let a = (1280, 720);
        let b = (1600, 900);
        let mut aspect = AspectLock::new(true, (1280, 720));
        aspect.expect_resize(a, b);
        aspect.expect_resize(b, a);
        aspect.expect_resize(a, b);

        let following = aspect.keeps_following(b, b, true);
        assert!(following);
        assert!(!aspect.keeps_following(a, b, following));
        assert!(aspect.resizes.is_empty());
    }

    #[test]
    fn repeated_coalesced_resizes_clear_each_batch() {
        let a = (1280, 720);
        let b = (1600, 900);
        let mut aspect = AspectLock::new(true, (1600, 900));
        for _ in 0..4 {
            aspect.expect_resize(b, a);
            aspect.expect_resize(a, b);
            aspect.expect_resize(b, a);
            aspect.expect_resize(a, b);

            assert!(aspect.keeps_following(b, b, true));
            assert!(aspect.resizes.is_empty());
        }
    }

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

        fn let_go_at_the_end(&mut self) {
            self.steps.push("let go at the end");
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
        close_asked(&mut window, |hears| asks.request(hears));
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
        close_asked(&mut unheard, |hears| asks.request(hears));
        assert_eq!(unheard.steps, ["let go", "flush"]);

        let mut first = Recorded::new();
        close_asked(&mut first, |hears| asks.request(hears));
        assert_eq!(first.steps, ["let go", "flush", "ask"]);
        assert!(!asks.answered(Answer::Cancel));
        let mut again = Recorded::new();
        close_asked(&mut again, |hears| asks.request(hears));
        assert_eq!(again.steps, ["let go", "flush", "ask"]);
        assert!(asks.answered(Answer::TurnOff));
        let mut later = Recorded::new();
        close_asked(&mut later, |hears| asks.request(hears));
        assert_eq!(later.steps, ["let go", "flush", "tell host"]);
    }

    /// The display's end lets the input go and sends what it queued, then lets go of the
    /// keyboard's grab
    #[test]
    fn the_end_lets_go_of_the_grab() {
        let mut window = Recorded::new();
        ended(&mut window);
        assert_eq!(window.steps, ["let go at the end", "flush", "ungrab"]);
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

    /// A resize to the size asked for, or within a point of it, keeps the window following the
    /// guest's mode; any other is the person's
    #[test]
    fn a_resize_within_a_point_of_the_asked_size_is_the_library_s() {
        assert!(is_asked((1920, 1200), (1920, 1200)));
        assert!(is_asked((1920, 1199), (1920, 1200)));
        assert!(is_asked((1921, 1201), (1920, 1200)));
        assert!(!is_asked((1918, 1200), (1920, 1200)));
        assert!(!is_asked((1920, 1100), (1920, 1200)));
    }
}
