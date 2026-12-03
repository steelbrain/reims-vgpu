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
//! ([`close()`]). Losing the keyboard releases the input. The window shown, exposed, hidden,
//! minimized, restored or covered tells the render thread whether to draw ([`shows`]): nothing is
//! presented into a window the person cannot see. On Wayland a covered window is one the
//! compositor suspends, whose FIFO present would wait for a frame callback that never comes, on
//! the queue the guest's frames use too.
//!
//! **Capture.** While the input is captured, SDL holds the pointer over the image, SDL's mouse
//! rect ([`mouse_rect`]), set again whenever the layout changes, and frees it when capture ends.
//! SDL keeps the rect on Wayland with the compositor's pointer constraints, on X11 with XFixes
//! pointer barriers, and on macOS with the window's `mouseConfinementRect`, each only while the
//! window has the keyboard (read from SDL 3.4.18's code). On X11 SDL's mouse grab holds the
//! pointer in the whole window too, as XWayland holds no pointer at the barriers ([`grabs`]);
//! where SDL has no mouse rect (an X11 build without XFixes), the grab alone holds it. The
//! window's OS decides whether it may be resized while captured ([`os::hold_size`]), asked at each
//! change of capture and as the window leaves full screen.
//!
//! **The end.** At the display's end the window lets its input go, and the keyboard's grab, the
//! pointer's hold and the size's hold with it ([`ended`]), and hides; SDL's window is
//! destroyed once the OS lets it go ([`os::close`]): on Linux once its render thread has let its
//! swapchain and Vulkan surface go too ([`released`]), whichever of the two comes last.

use std::cell::RefCell;
use std::sync::Arc;

use sdl3_sys::everything::*;

use super::cursor::CursorCache;
use super::os::{self, Input};
use super::{c_string, sdl_error};
use crate::close::{self, Answer, Step};
use crate::geometry::{self, Layout, Rect};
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
        shell.refresh_title();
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
        if shell.follows_guest
            && !shell.closed
            && let Some(mode) = shell.window.mode()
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
        let capture_changed = match kind {
            k if k == SDL_EVENT_WINDOW_RESIZED.0 => {
                // SAFETY: a window event.
                let size = unsafe { (event.window.data1, event.window.data2) };
                if self.follows_guest && !is_asked(size, self.asked) {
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
                false
            }
            k if k == SDL_EVENT_WINDOW_MAXIMIZED.0 || k == SDL_EVENT_WINDOW_ENTER_FULLSCREEN.0 => {
                self.follows_guest = false;
                false
            }
            k if k == SDL_EVENT_WINDOW_LEAVE_FULLSCREEN.0 => {
                os::hold_size(self);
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
                // SAFETY: a window event.
                self.input.focus_gained(unsafe { event.window.timestamp });
                false
            }
            k if k == SDL_EVENT_WINDOW_FOCUS_LOST.0 => self.input.focus_lost(),
            k if k == SDL_EVENT_WINDOW_MOUSE_ENTER.0 || k == SDL_EVENT_WINDOW_MOUSE_LEAVE.0 => {
                // SDL's cursor is the process's: another window may have hidden it.
                self.over_image = false;
                self.refresh_cursor();
                false
            }
            _ => os::input_event(self, kind, event),
        };
        self.flush();
        if capture_changed {
            self.capture_changed();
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

    /// The input was captured or released: the holds follow ([`Shell::holds_follow_capture`]),
    /// and the title and the cursor too.
    pub(crate) fn capture_changed(&mut self) {
        self.holds_follow_capture();
        self.refresh_title();
        self.refresh_cursor();
    }

    /// The holds follow the capture: the OS grabs the keyboard or lets it go, SDL holds the
    /// pointer over the image or frees it, and the OS holds the window's size or lets it go.
    fn holds_follow_capture(&mut self) {
        os::grab_keyboard(self, self.input.is_captured());
        self.confine_pointer();
        os::hold_size(self);
    }

    /// Holds the pointer over the image while captured, and frees it when not (the module doc):
    /// SDL's mouse rect, and its mouse grab of the whole window on X11 or where SDL refuses the
    /// rect ([`grabs`]).
    fn confine_pointer(&self) {
        let rect = self
            .input
            .pointer_confinement(self.layout.image)
            .map(mouse_rect);
        let rect_ptr = rect.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
        // SAFETY: the window is SDL's, on this thread; SDL copies the rect.
        let ruled = unsafe { SDL_SetWindowMouseRect(self.sdl, rect_ptr) };
        let grab = grabs(rect.is_some(), ruled, driver_is_x11());
        if rect.is_some() && !ruled {
            refused(
                "no mouse rect, so the pointer is held in the whole window",
                self.window.title(),
            );
        }
        // SAFETY: as above.
        unsafe { SDL_SetWindowMouseGrab(self.sdl, grab) };
    }

    /// Sets the title: the window's, then what capture adds.
    fn refresh_title(&self) {
        let title = c_string(&format!(
            "{}{}",
            self.window.title(),
            self.input.title_suffix()
        ));
        // SAFETY: the window is SDL's, on this thread; the title is copied.
        unsafe { SDL_SetWindowTitle(self.sdl, title.as_ptr()) };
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
            if self.input.is_captured() {
                self.confine_pointer();
            }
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

/// Whether SDL's mouse grab holds the captured pointer in the whole window, beside its mouse rect:
/// where there is a hold (`held`) and SDL refused the rect (`ruled` false), or where SDL's driver
/// is X11 (`x11`), whose rect is XFixes pointer barriers, which XWayland holds no pointer at;
/// SDL's grab on X11 is `XGrabPointer` confined to the window (read from SDL 3.4.18's code),
/// which XWayland makes the compositor's pointer confinement. Measured on homelab-um790 (KWin
/// 6.8.3, Xwayland 24.1.15, 12-03): captured, with the barriers alone, a relative mouse went on
/// past the window's edges to the screen's (its top left corner opening KWin's overview, which
/// took the keyboard), and an absolute device to any point of the screen; an X client's grab
/// confined to its window held both inside it, the absolute device's position clamped to the
/// window's edge.
fn grabs(held: bool, ruled: bool, x11: bool) -> bool {
    held && (!ruled || x11)
}

/// Whether SDL's video runs on its X11 driver (on Linux, XWayland's under a Wayland compositor).
fn driver_is_x11() -> bool {
    // SAFETY: SDL's video runs; the driver's name is a string SDL keeps, or null.
    unsafe {
        let name = SDL_GetCurrentVideoDriver();
        !name.is_null() && std::ffi::CStr::from_ptr(name) == c"x11"
    }
}

/// `image`, a rectangle in the window's points, as SDL's mouse rect: in whole points, rounded out,
/// so that the image's last row and column stay in reach of the pointer held inside it, which
/// holds at the image's edge over the sliver of the bars it may reach.
fn mouse_rect(image: Rect) -> SDL_Rect {
    let (left, top) = (image.x.floor(), image.y.floor());
    let right = (image.x + image.width).ceil();
    let bottom = (image.y + image.height).ceil();
    SDL_Rect {
        x: left as i32,
        y: top as i32,
        w: (right - left) as i32,
        h: (bottom - top) as i32,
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
    /// Whether the keyboard is captured.
    fn is_captured(&self) -> bool;
    /// The person closed the window: the input lets go, every key and button held goes up, and
    /// capture ends.
    fn let_go(&mut self);
    /// The display ended: the input lets go as for [`Closing::let_go`].
    fn let_go_at_the_end(&mut self);
    /// What the input queued goes to the host.
    fn flush(&mut self);
    /// The grab, the pointer's hold, the size's hold, the title and the cursor follow capture.
    fn capture_changed(&mut self);
    /// The grab, the pointer's hold and the size's hold follow capture.
    fn holds_follow_capture(&mut self);
    /// Whether the host would hear of a close: the window lives, and the host gave a close
    /// callback.
    fn host_hears(&self) -> bool;
    /// The person is asked whether to turn the VM off; the answer comes to [`answered`].
    fn ask(&mut self);
    /// The host is told of the close.
    fn tell_host(&mut self);
}

impl Closing for Shell {
    fn is_captured(&self) -> bool {
        self.input.is_captured()
    }

    fn let_go(&mut self) {
        self.input.close_requested();
    }

    fn let_go_at_the_end(&mut self) {
        self.input.closing();
    }

    fn flush(&mut self) {
        Shell::flush(self);
    }

    fn capture_changed(&mut self) {
        Shell::capture_changed(self);
    }

    fn holds_follow_capture(&mut self) {
        Shell::holds_follow_capture(self);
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

/// A close's letting go, in order: the input lets go, what it queued (the key-ups and the
/// pointer's buttons up) goes to the host, and the grab, the title and the cursor follow where
/// capture ended.
fn let_go_for_close(c: &mut impl Closing) {
    let captured = c.is_captured();
    c.let_go();
    c.flush();
    if c.is_captured() != captured {
        c.capture_changed();
    }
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
/// input lets go, what it queued goes to the host, and where that ended capture, the keyboard's
/// grab, the pointer's hold and the size's hold go with it, so none stays on the window as it
/// hides. The title and the cursor are left: the window no longer shows, and SDL's cursor is the
/// process's, which another window sets as the pointer enters it.
fn ended(c: &mut impl Closing) {
    let captured = c.is_captured();
    c.let_go_at_the_end();
    c.flush();
    if c.is_captured() != captured {
        c.holds_follow_capture();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// The pointer is held over the image in whole points, rounded out; an image on whole points
    /// is the rect itself
    #[test]
    fn the_pointer_is_held_over_the_image_in_whole_points() {
        let held = |x, y, width, height| {
            let r = mouse_rect(Rect {
                x,
                y,
                width,
                height,
            });
            (r.x, r.y, r.w, r.h)
        };
        assert_eq!(held(80.5, 0.0, 959.0, 600.25), (80, 0, 960, 601));
        assert_eq!(held(0.0, 0.0, 1920.0, 1200.0), (0, 0, 1920, 1200));
        assert_eq!(held(10.4, 20.6, 0.2, 0.2), (10, 20, 1, 1));
    }

    /// On X11 the captured pointer is held by SDL's grab of the window as well as by its mouse
    /// rect, whose pointer barriers neither XWayland's compositor nor an absolute device keeps;
    /// elsewhere by the rect alone, and by the grab where SDL refuses the rect; nothing holds a
    /// pointer that is not captured
    #[test]
    fn on_x11_the_captured_pointer_is_held_by_the_grab_too() {
        assert!(grabs(true, true, true), "X11, the rect kept");
        assert!(grabs(true, false, true), "X11, no rect");
        assert!(
            !grabs(true, true, false),
            "Wayland or Windows, the rect kept"
        );
        assert!(grabs(true, false, false), "the rect refused");
        for (ruled, x11) in [(false, false), (false, true), (true, false), (true, true)] {
            assert!(
                !grabs(false, ruled, x11),
                "not captured: ruled {ruled}, X11 {x11}"
            );
        }
    }

    /// A close's steps, recorded, over a capture that letting go ends or not.
    struct Recorded {
        /// Whether the keyboard is captured.
        captured: bool,
        /// Whether letting go ends capture.
        releases: bool,
        /// Whether the host would hear of a close.
        hears: bool,
        /// The steps, in order.
        steps: Vec<&'static str>,
    }

    impl Recorded {
        /// A window captured or not (`captured`), whose letting go ends capture, and whose host
        /// hears of a close.
        fn new(captured: bool) -> Recorded {
            Recorded {
                captured,
                releases: true,
                hears: true,
                steps: Vec::new(),
            }
        }
    }

    impl Closing for Recorded {
        fn is_captured(&self) -> bool {
            self.captured
        }

        fn let_go(&mut self) {
            self.steps.push("let go");
            if self.releases {
                self.captured = false;
            }
        }

        fn let_go_at_the_end(&mut self) {
            self.steps.push("let go at the end");
            if self.releases {
                self.captured = false;
            }
        }

        fn flush(&mut self) {
            self.steps.push("flush");
        }

        fn capture_changed(&mut self) {
            self.steps.push("capture changed");
        }

        fn holds_follow_capture(&mut self) {
            self.steps.push("holds follow");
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

    /// The person's close lets the input go and sends what it queued, then has the grab, title
    /// and cursor follow the capture it ended, and asks last, telling the host nothing yet; with
    /// no capture to end, nothing follows it
    #[test]
    fn a_close_sends_the_key_ups_and_ends_capture_before_it_asks() {
        let mut asks = close::Asks::default();
        let mut captured = Recorded::new(true);
        close_asked(&mut captured, |hears| asks.request(hears));
        assert_eq!(
            captured.steps,
            ["let go", "flush", "capture changed", "ask"]
        );
        assert!(!captured.captured);
        let mut asks = close::Asks::default();
        let mut free = Recorded::new(false);
        close_asked(&mut free, |hears| asks.request(hears));
        assert_eq!(free.steps, ["let go", "flush", "ask"]);
    }

    /// A close whose host would not hear of it lets the input go and asks nothing; once the
    /// person has chosen Turn Off, a later close tells the host with no question, and a cancelled
    /// one leaves the next close to ask again
    #[test]
    fn a_close_asks_where_the_host_hears_and_tells_it_once_turned_off() {
        let mut asks = close::Asks::default();
        let mut unheard = Recorded::new(false);
        unheard.hears = false;
        close_asked(&mut unheard, |hears| asks.request(hears));
        assert_eq!(unheard.steps, ["let go", "flush"]);

        let mut first = Recorded::new(false);
        close_asked(&mut first, |hears| asks.request(hears));
        assert_eq!(first.steps, ["let go", "flush", "ask"]);
        assert!(!asks.answered(Answer::Cancel));
        let mut again = Recorded::new(false);
        close_asked(&mut again, |hears| asks.request(hears));
        assert_eq!(again.steps, ["let go", "flush", "ask"]);
        assert!(asks.answered(Answer::TurnOff));
        let mut later = Recorded::new(false);
        close_asked(&mut later, |hears| asks.request(hears));
        assert_eq!(later.steps, ["let go", "flush", "tell host"]);
    }

    /// The display's end lets the input go and sends what it queued, then lets go of the
    /// keyboard's grab, the pointer's hold and the size's hold where capture ended; with no
    /// capture to end, nothing follows it
    #[test]
    fn the_end_lets_go_of_the_grab_and_the_holds() {
        let mut captured = Recorded::new(true);
        ended(&mut captured);
        assert_eq!(
            captured.steps,
            ["let go at the end", "flush", "holds follow"]
        );
        assert!(!captured.captured);
        let mut free = Recorded::new(false);
        ended(&mut free);
        assert_eq!(free.steps, ["let go at the end", "flush"]);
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
