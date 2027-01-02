//! The SDL window's side on Linux and Windows ([`crate::sdl::os`]): Wayland's or X11's window, or
//! Win32's, drawn through Vulkan, on the library's UI thread.
//!
//! **The screen.** The screen a window opens on is SDL's display of that ID (the host's screens
//! are SDL's on Linux and Windows, `super::ui`), else SDL's primary display. Wayland lets no
//! client place a windowed window: the compositor puts it where it likes, and only a borderless
//! window is sure to be on its screen. On Windows, where SDL's answer of the screen a window is on
//! is the window's monitor, a size the person gave is fitted in that screen's units
//! (`fit_offered`).
//!
//! **Windowed**: decorated and resizable, centred on its screen where the window system lets it
//! be placed (X11, Windows), 24 points right and down of another of ours that is there already
//! ([`Units::cascaded`]), its content shrunk to fit the screen's usable area less
//! [`TITLE_ROOM`] for the title bar and a panel, which Wayland does not tell a client. Its size
//! and its smallest are asked for in SDL's sizes (`crate::sdl::units`): points on Wayland, and on
//! X11 and Windows pixels, the desktop's content scale of them to the point.
//!
//! **The scale the guest is told** is the screen's ([`screen_scale`]): on Wayland the window's
//! pixels a point, and on X11 and Windows, where its drawable is a pixel a unit of SDL's sizes at
//! any scale, the content scale of the screen SDL has it on. The drawable, the image and the
//! pointer stay in SDL's sizes; the question a close asks in the window is laid out at the told
//! scale (`super::question`).
//!
//! **Borderless**: through the compositor's own full screen on its screen, over its panels. On
//! Windows the shell is also told the window is full screen, so a taskbar set to hide itself stays
//! down over it (`super::super::windows`, "Full screen to the shell"), until the window leaves
//! full screen or hides at the display's end ([`close()`]).
//!
//! **Full screen and back**: the full-screen chord, Ctrl+Alt+Enter (`crate::grab`), asks SDL for
//! the same full screen, or to leave it, by what SDL says the window system has the window in then
//! (`toggle_full_screen`): the chord takes a window out that the window system took in, and a
//! borderless one too. Wayland's compositor and X11's window manager answer in their own time, and
//! may refuse, so what follows a change waits for SDL's word of it (`crate::sdl::shell`, "Full
//! screen"). SDL gives a window that leaves full screen the size and place it had before, a
//! borderless one the size a titled one opens at, so it is made with that size and its shape's
//! steps too. The keyboard's grab stays as it was.
//!
//! **The surface.** The window is made for Vulkan: its render thread makes the window's Vulkan
//! surface of SDL's window (`super::render`), so SDL's window goes only once that thread has let
//! its swapchain and surface go ([`close()`], `crate::sdl::shell::released`).
//!
//! **Input** is SDL's events ([`input_event`], `super::input`). The window asks SDL for the
//! keyboard grab as it opens (`SDL_SetWindowKeyboardGrab`, [`grab_keyboard`]), so the compositor's
//! own shortcuts reach the guest while the window has the keyboard: on Wayland through the
//! compositor's shortcuts inhibitor (keyboard-shortcuts-inhibit), under XWayland through an X
//! keyboard grab, which XWayland hands the compositor (xwayland-keyboard-grab). SDL holds the grab
//! only while the window has the keyboard: it takes it each time the window gains the keyboard,
//! and lets it go as the window loses it. No click is needed, and nothing holds the pointer, so a
//! click on another window leaves. The release chord lets the grab go until the window next gains
//! the keyboard (`crate::grab`), and the display's end lets it go; each is logged with whether SDL
//! then holds the grab. Left to itself, SDL 3.4.22 opens windows through XWayland on a Wayland compositor
//! without fifo-v1 (read from its code; `crate::winsys` names Wayland there), and cosmic-comp
//! has none. Measured 2026-10-13 on cosmic-comp
//! 1.9.0, nested: through either route, with the grab, its shortcuts (Super alone, Super+Q,
//! Super+A, Alt+Tab) stay unused and their keys reach the guest, a click that focuses the window
//! included; without it, Super+Q closes the window. Measured 2026-12-03 on KWin 6.8.3 (potluck
//! jobs 85442 on Wayland and job 85443 through XWayland, titled and borderless): with
//! the grab, Super+C, V, Z, Q, W, A, Tab and Space, a bare Super, Ctrl+C, Alt+Tab and Alt+F4 each
//! reach the guest in full, and KWin asks for no permission; without it KWin takes Super+V, Q, W,
//! A and Tab, a bare Super, Alt+Tab and Alt+F4, and the guest gets the modifier alone. On Windows
//! the grab is a low-level keyboard hook on this thread, which takes the system's shortcuts while
//! the window has the keyboard (`super::super::windows`). Each gain and loss of the keyboard, and
//! each ask for the grab and its letting go, is logged at info with the window's id and the time,
//! the release chord's letting go with the chord's keys (`crate::grab::keyboard_line`).
//!
//! **The keyboard taken past the window's focus.** On X11 another client's grab of the keyboard
//! reaches the window as `FocusOut` in `NotifyGrab` mode, which SDL 3.4.22 passes over as a global
//! hot key's (read from its code, `X11_DispatchEvent`): SDL keeps the window focused and never
//! sends the ups of the keys the grab took. `super::ui` hooks SDL's X11 events for it, and the
//! window's input lifts every key and button held (`Input::keyboard_taken`). KWin's Overview
//! under XWayland sends no such event: after the release chord, Super+W left the guest's ⌘ down
//! without the hook (potluck job 85443) and with it, until the Overview closed 3.8 s later
//! (job 85904). On Wayland the compositor's keyboard leave, and on Windows `WM_KILLFOCUS`, are
//! SDL's focus loss, which lifts them too.

use std::ffi::{CStr, c_int};
use std::sync::{Arc, OnceLock};

use sdl3_sys::everything::*;

pub(crate) use super::input::Input;
use super::input::{self, At, Wheel};
use super::keymap;
use super::render::Target;
pub(crate) use super::ui::no_screens;
use crate::beyond::Hold;
use crate::close::{self, Answer};
use crate::geometry::{Lead, Rect, Shape};
#[cfg(target_os = "windows")]
use crate::grab::ProgramKey;
use crate::grab::{self, KeyboardChange};
use crate::handle::Window;
use crate::screens;
use crate::sdl::shell::{self, DEFAULT_MODE, Opened, Shell};
use crate::sdl::units::{self, Units};
use crate::sdl::{c_string, sdl_error};
use crate::told;

/// Points of a screen's height kept for a window's title bar and a panel: Wayland gives a client
/// no work area, nor the size of the compositor's decorations, and Windows's work area leaves out
/// the task bar but not a window's title bar.
pub(crate) const TITLE_ROOM: f64 = 48.0;

/// Where an open window's content starts, in SDL's sizes, for placing others.
pub(crate) type Frame = (i32, i32);

/// Where `shell`'s titled window is; `None` for one that fills its screen, and on Wayland, whose
/// compositor places the windows and says where none is.
pub(crate) fn frame_of(shell: &Shell) -> Option<Frame> {
    #[cfg(target_os = "linux")]
    if !shell.os.x11 {
        return None;
    }
    if shell.fills {
        return None;
    }
    position(shell.sdl)
}

/// Where the content of SDL's window `sdl` starts, or, of one not shown yet, where it was last
/// placed; `None` where SDL does not answer.
fn position(sdl: *mut SDL_Window) -> Option<Frame> {
    let (mut x, mut y) = (0, 0);
    // SAFETY: the window is SDL's, on this thread.
    unsafe { SDL_GetWindowPosition(sdl, &raw mut x, &raw mut y) }.then_some((x, y))
}

/// What this side keeps of a window.
pub(crate) struct State {
    /// The question a close asks in the window, while it is open ([`ask`]).
    #[cfg(target_os = "linux")]
    question: Option<super::question::Question>,
    /// The shell's mark of the window as full screen, while SDL has it so.
    #[cfg(target_os = "windows")]
    full_screen: Option<super::super::windows::FullScreenMark>,
    /// Where the window is and its content's size, in SDL's sizes, as last known ([`moved`],
    /// [`resized`]): what a resize's end tells which edges the person moved by.
    #[cfg(target_os = "windows")]
    placed: Option<((i32, i32), (i32, i32))>,
    /// The host was told that the window stands on no screen ([`moved`]).
    #[cfg(target_os = "windows")]
    off_screen_told: bool,
    /// SDL's window is X11's: a window that keeps a shape takes whole steps of it once a drag
    /// ends ([`resized`]).
    #[cfg(target_os = "linux")]
    x11: bool,
    /// A window that keeps a shape was sized off its steps while a button was held, on X11: it
    /// takes whole steps once none is ([`settle`]).
    #[cfg(target_os = "linux")]
    settling: bool,
    /// The size a window that keeps a shape last asked SDL for to be whole steps, and the size it
    /// asked from ([`take_steps`]): where the system puts the window back, it is not asked again.
    #[cfg(target_os = "linux")]
    stepped: Option<((i32, i32), (i32, i32))>,
    /// Whether SDL's warp moves the host's pointer here ([`warp_moves_the_pointer`]), answered
    /// once as the window opened: where it does not, a drag's end past the image's edge keeps
    /// the pointer away (`crate::input::Guest`'s `stays_away`), and [`put_pointer`] moves nothing.
    warps: bool,
    /// How SDL's driver reports the pointer and places a warped one ([`Pixels`]), answered once
    /// as the window opened.
    pixels: Pixels,
}

/// Windows started a modal loop over the window whose handle is `hwnd` (moving or sizing it, its
/// system menu: `super::super::windows`, "Modal loops"): its input lifts every key and button
/// held and sends their ups at once. Nothing where the windows are in use on this thread, as
/// while a close's question shows, which lifted them as it opened.
#[cfg(target_os = "windows")]
pub(crate) fn modal_loop_started(hwnd: *mut std::ffi::c_void) {
    with_window(hwnd, |shell| shell.input.modal_loop_started());
}

/// Does `f` with the open window whose handle is `hwnd`, and sends what its input then has for the
/// host: `None` where there is none, or the windows are in use on this thread.
#[cfg(target_os = "windows")]
fn with_window<R>(hwnd: *mut std::ffi::c_void, mut f: impl FnMut(&mut Shell) -> R) -> Option<R> {
    let mut done = None;
    shell::try_each_open_mut(|shell| {
        // SAFETY: SDL's window, open, on the UI thread, which made it.
        if !shell.closed && unsafe { super::super::windows::handle_of(shell.sdl) } == hwnd {
            done = Some(f(shell));
            shell.flush();
        }
    });
    done
}

/// A gesture begins on the host's touchpad with the pointer at `point` of the window whose handle is
/// `hwnd` (`super::super::windows::touchpad`): whether the window takes it
/// ([`input::Input::gesture_begins`]). The guest then has its pointer there first.
#[cfg(target_os = "windows")]
pub(crate) fn gesture_begins(hwnd: *mut std::ffi::c_void, point: (f32, f32)) -> bool {
    with_window(hwnd, |shell| {
        let at = at(shell, point);
        shell.input.gesture_begins(&at)
    })
    .unwrap_or(false)
}

/// A gesture of the shell's begins for that window: whether it takes it
/// ([`input::Input::shell_gesture_begins`]).
#[cfg(target_os = "windows")]
pub(crate) fn shell_gesture_begins(hwnd: *mut std::ffi::c_void) -> bool {
    with_window(hwnd, |shell| shell.input.shell_gesture_begins()).unwrap_or(false)
}

/// The fingers of the gesture that window took are at `fingers` ([`input::Input::fingers`]): how long
/// the guest coasts on where they lifted, in ms.
#[cfg(target_os = "windows")]
pub(crate) fn fingers(
    hwnd: *mut std::ffi::c_void,
    fingers: &[crate::touch::Finger],
    pad: (i32, i32),
    time_us: u32,
) -> Option<u32> {
    with_window(hwnd, |shell| shell.input.fingers(fingers, pad, time_us)).flatten()
}

/// A finger touched the host's touchpad as the guest coasted from a gesture that window took (`on`),
/// or lifts from the guest's again ([`input::Input::rests`]).
#[cfg(target_os = "windows")]
pub(crate) fn rests(hwnd: *mut std::ffi::c_void, on: bool) {
    with_window(hwnd, |shell| shell.input.rests(on));
}

/// The gesture that window took is Windows' no more, before its fingers lifted.
#[cfg(target_os = "windows")]
pub(crate) fn gesture_ends(hwnd: *mut std::ffi::c_void) {
    with_window(hwnd, |shell| shell.input.lift_fingers());
}

/// A key a program made this way came for the window whose handle is `hwnd`
/// (`super::super::windows`, "Which window gets a key"): logged at info the first time since the
/// window gained the keyboard, naming no key (`crate::grab::keyboard_line`).
#[cfg(target_os = "windows")]
pub(crate) fn program_key(hwnd: *mut std::ffi::c_void, key: ProgramKey) {
    shell::try_each_open_mut(|shell| {
        // SAFETY: SDL's window, open, on the UI thread, which made it.
        let its = !shell.closed && unsafe { super::super::windows::handle_of(shell.sdl) } == hwnd;
        if its && shell.input.program_key(key) {
            let (id, title) = (shell.window.id(), shell.window.title());
            let change = KeyboardChange::Program(key);
            log::info!(
                "{}",
                grab::keyboard_line(id, title, crate::native::now(), change)
            );
        }
    });
}

/// SDL's sizes on screen `display` (`crate::sdl::units`).
fn units_of(display: SDL_DisplayID) -> Units {
    // SAFETY: SDL's video runs on this thread; the mode is SDL's, read at once.
    let density =
        unsafe { SDL_GetCurrentDisplayMode(display).as_ref() }.map_or(1.0, |m| m.pixel_density);
    // SAFETY: as above.
    let content = unsafe { SDL_GetDisplayContentScale(display) };
    Units::new(density, content)
}

/// SDL's sizes of window `sdl` (`crate::sdl::units`): its own pixel density, with SDL's display
/// scale of it.
#[cfg(target_os = "linux")]
fn window_units(sdl: *mut SDL_Window) -> Units {
    // SAFETY: the window is SDL's, on this thread.
    let (density, scale) = unsafe {
        (
            SDL_GetWindowPixelDensity(sdl),
            SDL_GetWindowDisplayScale(sdl),
        )
    };
    Units::new(density, scale)
}

/// The content size, in SDL's sizes, of a windowed window for a guest mode `mode`, on screen
/// `display` (the module doc): at least `shell::MIN_CONTENT` points; for a window that keeps
/// `shape`, the most whole steps of it inside that (`units::windowed_size`).
fn windowed_size(display: SDL_DisplayID, mode: (u16, u16), shape: Option<Shape>) -> (i32, i32) {
    let mut usable = SDL_Rect {
        x: 0,
        y: 0,
        w: 0,
        h: 0,
    };
    // SAFETY: SDL's video runs on this thread.
    let known = unsafe { SDL_GetDisplayUsableBounds(display, &mut usable) };
    let usable = known.then_some((usable.w, usable.h));
    units::windowed_size(mode, usable, TITLE_ROOM, units_of(display), shape)
}

/// Makes and shows `window`'s SDL window (the module doc), and hands its render thread SDL's
/// window. A titled one opens apart from the windows open where `taken` says
/// ([`Units::cascaded`]).
pub(crate) fn open(window: &Arc<Window>, borderless: bool, taken: &[Frame]) -> Option<Opened> {
    open_for(window, borderless, taken, SDL_WINDOW_VULKAN)
}

/// [`open`], the window made for what `surface` says its surface is: Vulkan's, or in a test that
/// draws nothing none.
pub(in crate::native) fn open_for(
    window: &Arc<Window>,
    borderless: bool,
    taken: &[Frame],
    surface: SDL_WindowFlags,
) -> Option<Opened> {
    // SAFETY: SDL's video runs on this thread.
    let display = screens::screen_for_port(window.port()).map_or_else(
        || unsafe { SDL_GetPrimaryDisplay() },
        |s| SDL_DisplayID(s.id),
    );
    let mode = window.mode().or(window.offered()).unwrap_or(DEFAULT_MODE);
    let shape = window.shape();
    let size = windowed_size(display, mode, shape);
    let units = units_of(display);
    let min = shape.map_or_else(|| units.min_content(), |shape| units.fewest(shape));
    let title = c_string(window.title());
    let flags = surface | SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIDDEN;
    // SAFETY: SDL's video runs on this thread.
    let sdl = unsafe { create_window(&title, window.title(), display, size, flags) };
    if sdl.is_null() {
        let why = sdl_error();
        shell::refused("no window", window.title());
        // The opening has returned, with no window: the host is told so now, and not later that
        // the window has not opened (`super::render`).
        window.surface().unmade();
        told::unmade(window.port(), &why);
        return None;
    }
    set_icon(sdl);
    let centered = SDL_WINDOWPOS_CENTERED_DISPLAY(display);
    let driver = video_driver();
    #[cfg(target_os = "linux")]
    let x11 = driver == "x11";
    let warps = warp_moves_the_pointer(&driver, wayland_session());
    let pixels = pixels_of(&driver);
    if let Some(shape) = shape {
        #[cfg(target_os = "linux")]
        keep_shape(sdl, shape, x11);
        #[cfg(target_os = "windows")]
        super::super::windows::keep_shape(
            // SAFETY: `sdl` is the window just made, on this thread.
            unsafe { super::super::windows::handle_of(sdl) },
            shape,
            units,
        );
    }
    // SAFETY: `sdl` is the window just made, on this thread.
    unsafe {
        SDL_SetWindowMinimumSize(sdl, min.0, min.1);
        SDL_SetWindowPosition(sdl, centered, centered);
    }
    let at = position(sdl).filter(|_| !borderless);
    let apart = at.map(|at| units.cascaded(at, taken));
    // SAFETY: as above.
    unsafe {
        if let Some((x, y)) = apart.filter(|_| apart != at) {
            SDL_SetWindowPosition(sdl, x, y);
        }
        if borderless {
            SDL_SetWindowFullscreen(sdl, true);
        }
        SDL_ShowWindow(sdl);
        #[cfg(target_os = "linux")]
        super::super::listen_to_fingers(sdl);
    }
    // SAFETY: `sdl` is the window just made, on this thread; a borderless one is full screen once
    // shown (SDL applies the full screen asked of a hidden window as it shows it).
    #[cfg(target_os = "windows")]
    let full_screen = unsafe { super::super::windows::FullScreenMark::of(sdl, window.title()) };
    window.surface().set_target(Target(sdl));
    window.surface().set_visible(true);
    log::debug!("window {:?} on screen {}", window.title(), display.0);
    let callbacks = window.callbacks();
    let input = Input::with_links(
        callbacks
            .as_ref()
            .and_then(|callbacks| callbacks.beyond.clone()),
        callbacks.and_then(|callbacks| callbacks.motion),
    )
    .staying_away_after_drops(!warps);
    #[cfg(target_os = "windows")]
    let input = input.with_touchpad(super::super::windows::touchpad_is_there());
    Some(Opened {
        sdl,
        asked: size,
        input,
        state: State {
            #[cfg(target_os = "linux")]
            question: None,
            #[cfg(target_os = "windows")]
            full_screen,
            #[cfg(target_os = "windows")]
            placed: place(sdl),
            #[cfg(target_os = "windows")]
            off_screen_told: false,
            #[cfg(target_os = "linux")]
            x11,
            #[cfg(target_os = "linux")]
            settling: false,
            #[cfg(target_os = "linux")]
            stepped: None,
            warps,
            pixels,
        },
    })
}

/// Makes SDL's window titled `title` (`c_title`, the string SDL takes), its content `size` in
/// SDL's sizes, with `flags`; on Windows on screen `display` from the start (`make_on`), and
/// with the host's input method off before it can show
/// (`super::super::windows::input_method_off`), and given the touchpad's gestures
/// (`super::super::windows::touchpad`). Null where SDL refuses.
///
/// # Safety
///
/// SDL's video runs on this thread.
pub(crate) unsafe fn create_window(
    c_title: &CStr,
    title: &str,
    display: SDL_DisplayID,
    size: (i32, i32),
    flags: SDL_WindowFlags,
) -> *mut SDL_Window {
    // SAFETY: SDL's video runs on this thread (the caller's promise); the title is copied.
    #[cfg(not(target_os = "windows"))]
    let sdl = unsafe { SDL_CreateWindow(c_title.as_ptr(), size.0, size.1, flags) };
    // SAFETY: SDL's video runs on this thread (the caller's promise).
    #[cfg(target_os = "windows")]
    let sdl = unsafe { make_on(c_title, display, size, flags) };
    #[cfg(target_os = "windows")]
    if !sdl.is_null() {
        // SAFETY: the window just made, on this thread, which made it.
        unsafe {
            super::super::windows::input_method_off(sdl, title);
            let hwnd = super::super::windows::handle_of(sdl);
            super::super::windows::hold_session(hwnd);
            super::super::windows::take_gestures(hwnd);
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _ = (title, display);
    sdl
}

/// Makes SDL's window titled `title` centred on screen `display`, its content `size` in SDL's
/// sizes, with `flags`. Null where SDL refuses.
///
/// `size` is in that screen's pixels, so the window is made there: `SDL_CreateWindow` makes one
/// on the main screen, and where the two screens' scales differ, SDL's move of it to `display`
/// resizes it by their ratio (read from SDL 3.4.22's code, `WIN_SetWindowPositionInternal` and
/// its `WM_DPICHANGED`, which takes the size Windows suggests).
///
/// # Safety
///
/// SDL's video runs on this thread.
#[cfg(target_os = "windows")]
unsafe fn make_on(
    title: &CStr,
    display: SDL_DisplayID,
    size: (i32, i32),
    flags: SDL_WindowFlags,
) -> *mut SDL_Window {
    let centered = i64::from(SDL_WINDOWPOS_CENTERED_DISPLAY(display));
    let numbers = [
        (SDL_PROP_WINDOW_CREATE_X_NUMBER, centered),
        (SDL_PROP_WINDOW_CREATE_Y_NUMBER, centered),
        (SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER, i64::from(size.0)),
        (SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER, i64::from(size.1)),
        (SDL_PROP_WINDOW_CREATE_FLAGS_NUMBER, flags.0 as i64),
    ];
    // SAFETY: SDL's video runs on this thread (the caller's promise); the properties are SDL's,
    // made and destroyed here, and copy the title.
    unsafe {
        let made_with = SDL_CreateProperties();
        let kept = SDL_SetStringProperty(
            made_with,
            SDL_PROP_WINDOW_CREATE_TITLE_STRING,
            title.as_ptr(),
        ) && (numbers.into_iter())
            .all(|(name, value)| SDL_SetNumberProperty(made_with, name, value));
        let window = if kept {
            SDL_CreateWindowWithProperties(made_with)
        } else {
            std::ptr::null_mut()
        };
        SDL_DestroyProperties(made_with);
        window
    }
}

/// Has SDL's window `sdl`, windowed and hidden, keep `shape` as the person resizes it, on
/// Linux: SDL's aspect ratio, the shape's ratio as both bounds, and on X11 the shape's step as
/// the window manager's resize increments (`super::super::ask_x11_steps`), so a window manager
/// that honours both gives a drag whole steps alone. Where a size is not whole steps all the
/// same, the window takes them itself ([`resized`]).
#[cfg(target_os = "linux")]
fn keep_shape(sdl: *mut SDL_Window, shape: Shape, x11: bool) {
    let (a, b) = shape.ratio();
    let ratio = a as f32 / b as f32;
    // SAFETY: the window is SDL's, on this thread.
    if !unsafe { SDL_SetWindowAspectRatio(sdl, ratio, ratio) } {
        log::debug!("the window takes no aspect ratio ({})", sdl_error());
    }
    if x11 && !super::super::ask_x11_steps(sdl, shape.step()) {
        log::debug!(
            "the window manager is asked for no resize increments (no Xlib, or no X11 window)"
        );
    }
}

/// Gives SDL's window `sdl`, hidden, reims-vgpu's icon (`crate::icon`), which SDL keeps a copy of
/// and the task bar shows: on X11 as the window's `_NET_WM_ICON`; on Wayland through the
/// compositor's xdg-toplevel-icon-v1, as the window shows, where the compositor has it (SDL
/// refuses the icon where it does not, and the compositor has the window's app ID alone,
/// `reims-vgpu`); on Windows as the window's icon, big and small (`WM_SETICON`). Where SDL
/// cannot decode it, a warning says so, and where SDL refuses it, a debug line says why: the
/// window opens without it.
fn set_icon(sdl: *mut SDL_Window) {
    let Some(icon) = crate::icon::surface() else {
        log::warn!("the window's icon could not be decoded ({})", sdl_error());
        return;
    };
    // SAFETY: `sdl` is the window just made, on this thread; SDL copies the surface.
    let set = unsafe { SDL_SetWindowIcon(sdl, icon.as_ptr()) };
    if !set {
        log::debug!("the window takes no icon ({})", sdl_error());
    }
    // SAFETY: the surface `surface` made, which nothing else holds.
    unsafe { SDL_DestroySurface(icon.as_ptr()) };
}

/// Where SDL's window `sdl` is and its content's size, in SDL's sizes; `None` where SDL answers
/// neither.
#[cfg(windows)]
fn place(sdl: *mut SDL_Window) -> Option<((i32, i32), (i32, i32))> {
    let (mut w, mut h) = (0, 0);
    // SAFETY: the window is SDL's, on this thread.
    let known = unsafe { SDL_GetWindowSize(sdl, &raw mut w, &raw mut h) };
    Some((position(sdl)?, known.then_some((w, h))?))
}

/// The window moved. Where its content's size is still the one last known, the whole window
/// moved, and where it is now is kept; where the size changed, the person moved an edge, and the
/// place is left for the resize's own event ([`resized`]) to read the move from. The first time it
/// stands on no screen, not minimized, the host is told (`told::OFF_SCREEN`). On Windows alone.
#[cfg(windows)]
pub(crate) fn moved(shell: &mut Shell) {
    let now = place(shell.sdl);
    match (shell.os.placed, now) {
        (Some((_, was)), Some((_, size))) if was != size => {}
        _ => shell.os.placed = now,
    }
    if !shell.os.off_screen_told
        // SAFETY: the window is SDL's, open, on this thread, which made it.
        && let Some(how) = unsafe {
            super::super::windows::off_every_screen(super::super::windows::handle_of(shell.sdl))
        }
    {
        shell.os.off_screen_told = true;
        told::off_screen(shell.window.port(), &how);
    }
}

/// The window's content was resized to `size`. Where the person resized it, its size is made the
/// next smaller whose pixels the guest is offered whole ([`fit_offered`]). Answers whether it
/// asked SDL for another size, whose own resize lays the window out. On Windows alone.
#[cfg(windows)]
pub(crate) fn resized(shell: &mut Shell, size: (i32, i32)) -> bool {
    let was = shell.os.placed.map(|(position, _)| position);
    shell.os.placed = place(shell.sdl);
    // SAFETY: the window is SDL's, on this thread.
    let (hwnd, display) = unsafe {
        (
            super::super::windows::handle_of(shell.sdl),
            SDL_GetDisplayForWindow(shell.sdl),
        )
    };
    super::super::windows::shape_units(hwnd, units_of(display));
    fit_offered(shell, size, was)
}

/// The window's content was resized to `size`: a window that keeps a shape takes whole steps of
/// it, on Linux ([`take_steps`]). On Wayland at once: the compositor's size is the largest the
/// window may take during a drag (xdg-shell's resizing state), and a smaller one of whole steps
/// is the window's to answer. On X11 once the drag ends, where a button is held now: a window
/// manager that honours the window's resize increments and aspect ratio sizes it in whole steps
/// alone (`super::super::ask_x11_steps`); one that does not gets the window's size back once the
/// person lets go ([`settle`]), the window manager's own drag left alone till then. While a size
/// is off the steps, the image is the largest of whole steps that fits, centred
/// (`crate::geometry::layout_shaped`). A maximized or full-screen window keeps the size the
/// system gave it. Answers whether it asked SDL for another size, whose own resize lays the window
/// out.
#[cfg(target_os = "linux")]
pub(crate) fn resized(shell: &mut Shell, size: (i32, i32)) -> bool {
    shell.os.settling = false;
    let Some(shape) = shell.window.shape() else {
        return false;
    };
    if system_sized(shell.sdl) {
        return false;
    }
    if shell.os.x11 && buttons_held() {
        shell.os.settling = true;
        return false;
    }
    take_steps(shell, size, shape)
}

/// Whether the system sizes SDL's window `sdl`: maximized, full screen or borderless.
#[cfg(target_os = "linux")]
fn system_sized(sdl: *mut SDL_Window) -> bool {
    // SAFETY: the window is SDL's, on this thread.
    let flags = unsafe { SDL_GetWindowFlags(sdl) };
    (flags & (SDL_WINDOW_MAXIMIZED | SDL_WINDOW_FULLSCREEN | SDL_WINDOW_BORDERLESS)).0 != 0
}

/// Whether a mouse button is held, as the window system has it (`SDL_GetGlobalMouseState`, on
/// X11 the pointer's own state, `XQueryPointer`, which a window manager's grab of the pointer
/// leaves readable).
#[cfg(target_os = "linux")]
fn buttons_held() -> bool {
    // SAFETY: SDL's video runs on this thread; the position is not asked for.
    unsafe { SDL_GetGlobalMouseState(std::ptr::null_mut(), std::ptr::null_mut()) }.0 != 0
}

/// Whether the person's left button is held, as the X server has it: its own buttons, which a drag
/// of the host's leaves readable, and not the presses SDL saw.
#[cfg(target_os = "linux")]
pub(crate) fn left_button_held() -> bool {
    // SAFETY: SDL's video runs on this thread; the position is not asked for.
    let held = unsafe { SDL_GetGlobalMouseState(std::ptr::null_mut(), std::ptr::null_mut()) };
    (held & SDL_BUTTON_LMASK).0 != 0
}

/// Where the pointer is now for the window's input.
#[cfg(target_os = "linux")]
pub(crate) fn pointer_at(shell: &Shell) -> At {
    let (mut x, mut y) = (0.0, 0.0);
    // SAFETY: two values to fill, on the thread SDL's video runs on.
    unsafe { SDL_GetMouseState(&mut x, &mut y) };
    at(shell, (x, y))
}

/// Whether `surface` is the window's, on Wayland.
#[cfg(target_os = "linux")]
pub(crate) fn has_surface(shell: &Shell, surface: *mut std::ffi::c_void) -> bool {
    // SAFETY: the shell's live window, on the thread SDL's video runs on.
    unsafe { super::super::is_surface_of(shell.sdl, surface) }
}

/// Whether a window waits for the person's drag to end before it takes whole steps ([`settle`]).
#[cfg(target_os = "linux")]
pub(crate) fn settling(shell: &Shell) -> bool {
    shell.os.settling
}

/// A window that waits for the person's drag to end ([`resized`]) takes whole steps of its
/// shape once no button is held, at the size it has then.
#[cfg(target_os = "linux")]
pub(crate) fn settle(shell: &mut Shell) {
    if !shell.os.settling || buttons_held() {
        return;
    }
    shell.os.settling = false;
    let (mut w, mut h) = (0, 0);
    // SAFETY: the window is SDL's, on this thread.
    let known = unsafe { SDL_GetWindowSize(shell.sdl, &raw mut w, &raw mut h) };
    if let Some(shape) = shell.window.shape()
        && known
        && !system_sized(shell.sdl)
    {
        take_steps(shell, (w, h), shape);
    }
}

/// Asks SDL to make window `shell`, whose content is `size` in SDL's sizes, the most whole steps
/// of `shape` inside that size (`units::Units::shaped`, both sides inside it), keeping its top
/// left corner: nothing where it is whole steps already, or where the system put it back from
/// the size last asked (a window manager or compositor that keeps its own size). Answers whether
/// it asked.
#[cfg(target_os = "linux")]
fn take_steps(shell: &mut Shell, size: (i32, i32), shape: Shape) -> bool {
    let to = window_units(shell.sdl).shaped(size, shape, Lead::Both);
    match shell.os.stepped {
        _ if to == size => {
            shell.os.stepped = None;
            return false;
        }
        Some((from, asked)) if from == size && asked == to => return false,
        _ => {}
    }
    shell.os.stepped = Some((size, to));
    log::debug!(
        "window {:?}: {size:?} to whole steps of {:?}, {to:?}",
        shell.window.title(),
        shape.ratio()
    );
    // SAFETY: the window is SDL's, on this thread.
    unsafe { SDL_SetWindowSize(shell.sdl, to.0, to.1) };
    true
}

/// The host screen `shell`'s window is on, as SDL places it (`SDL_GetDisplayForWindow`). `None`
/// where SDL names none or gives it no current mode.
pub(crate) fn screen_of(shell: &Shell) -> Option<screens::HostScreen> {
    // SAFETY: the window is SDL's, on this thread.
    let display = unsafe { SDL_GetDisplayForWindow(shell.sdl) };
    if display.0 == 0 {
        return None;
    }
    super::ui::host_screen(display)
}

/// The host screen a borderless `shell`'s window fills: the one it is on ([`screen_of`]), where
/// the compositor shows it full screen, with the rates it lists at its size: on Linux SDL's
/// (`super::ui::listed_rates`), or its DRM connector's (`with_connector_rates`), on Windows the
/// system's (`super::super::windows::listed_rates`).
pub(crate) fn filled_screen(shell: &Shell) -> Option<screens::HostScreen> {
    let mut screen = screen_of(shell)?;
    let id = SDL_DisplayID(screen.id);
    #[cfg(target_os = "linux")]
    {
        screen.rates_hz = super::ui::listed_rates(id, screen.pixels);
        screen = with_connector_rates(screen);
    }
    #[cfg(target_os = "windows")]
    {
        screen.rates_hz = super::super::windows::listed_rates(id, screen.pixels, screen.refresh_hz);
    }
    Some(screen)
}

/// `screen`, where SDL lists no rate of it but its own, as on Wayland, with the rates its DRM
/// connector lists at its size, where one connector is plainly its
/// (`super::super::linux::connector_rates`), its size there turned back where the screen is turned
/// ([`is_turned`]); else `screen` as SDL lists it.
#[cfg(target_os = "linux")]
fn with_connector_rates(mut screen: screens::HostScreen) -> screens::HostScreen {
    let id = SDL_DisplayID(screen.id);
    // SAFETY: SDL's video runs on this thread; both read what SDL keeps of the display.
    let turned = unsafe {
        is_turned(
            SDL_GetNaturalDisplayOrientation(id),
            SDL_GetCurrentDisplayOrientation(id),
        )
    };
    if screen.rates_hz.len() <= 1
        && let Some(rates) = super::super::connector_rates(screen.pixels, turned, screen.refresh_hz)
    {
        screen.rates_hz = rates;
    }
    screen
}

/// Whether a screen whose own orientation is `natural` is turned a quarter to `now`, either way: one
/// lies and the other stands. Its size is then its connector's modes' the other way round, as the
/// compositor turns the picture and not the mode. False where SDL knows neither.
#[cfg(target_os = "linux")]
fn is_turned(natural: SDL_DisplayOrientation, now: SDL_DisplayOrientation) -> bool {
    let stands = |orientation| match orientation {
        SDL_ORIENTATION_LANDSCAPE | SDL_ORIENTATION_LANDSCAPE_FLIPPED => Some(false),
        SDL_ORIENTATION_PORTRAIT | SDL_ORIENTATION_PORTRAIT_FLIPPED => Some(true),
        _ => None,
    };
    matches!((stands(natural), stands(now)), (Some(natural), Some(now)) if natural != now)
}

/// After the person's resize to `size` from position `was` (SDL's sizes), makes the window the
/// next smaller size whose pixels the guest is offered whole (`units::offered_size`): the image
/// then fills the window, where a size between two leaves up to 15 columns and a row of black
/// beside it. The edges the person dragged give up the difference, so a drag of the left or top
/// edge keeps the right or bottom one where the person left it (`units::fitted_position`). A
/// maximized, full-screen, borderless or arranged window (snapped to a side or a corner of its
/// screen, `super::super::windows::is_arranged`) keeps the size the system gave it. The size is
/// fitted in the units of the screen SDL says the window is on, its monitor on Windows. On Windows
/// alone: the person's drag runs in a loop of Windows' own, and its size events reach the UI
/// thread once it is over, so the size set here follows the drag and never fights it. Answers
/// whether it asked SDL for another size.
#[cfg(windows)]
fn fit_offered(shell: &mut Shell, size: (i32, i32), was: Option<(i32, i32)>) -> bool {
    // SAFETY: the window is SDL's, on this thread.
    let (flags, display, arranged) = unsafe {
        (
            SDL_GetWindowFlags(shell.sdl),
            SDL_GetDisplayForWindow(shell.sdl),
            super::super::windows::is_arranged(shell.sdl),
        )
    };
    if (flags & SDL_WINDOW_MAXIMIZED).0 != 0
        || (flags & SDL_WINDOW_FULLSCREEN).0 != 0
        || (flags & SDL_WINDOW_BORDERLESS).0 != 0
        || arranged
    {
        return false;
    }
    let units = units_of(display);
    let fitted = match shell.window.shape() {
        Some(shape) => units.shaped(size, shape, Lead::Both),
        None => units::offered_size(size, units),
    };
    if fitted == size {
        return false;
    }
    let position = shell.os.placed.map(|(position, _)| position);
    let to = match (was, position) {
        (Some(was), Some(position)) => Some(units::fitted_position(was, position, size, fitted)),
        _ => position,
    };
    // SAFETY: the window is SDL's, on this thread.
    unsafe {
        SDL_SetWindowSize(shell.sdl, fitted.0, fitted.1);
        if let Some(to) = to.filter(|&to| Some(to) != position) {
            SDL_SetWindowPosition(shell.sdl, to.0, to.1);
        }
    }
    shell.os.placed = to.map(|to| (to, fitted));
    true
}

/// The window's size in points and its pixels per point: SDL's sizes of it in points and in
/// pixels, whose ratio is the scale, fractional ones included. `None` before it has a size.
pub(crate) fn metrics(shell: &Shell) -> Option<((f64, f64), f64)> {
    let (mut w, mut h, mut pw, mut ph) = (0, 0, 0, 0);
    // SAFETY: the window is SDL's, on this thread.
    unsafe {
        SDL_GetWindowSize(shell.sdl, &mut w, &mut h);
        SDL_GetWindowSizeInPixels(shell.sdl, &mut pw, &mut ph);
    }
    if w <= 0 || h <= 0 || pw <= 0 || ph <= 0 {
        return None;
    }
    let density = f64::from(pw) / f64::from(w);
    Some(((f64::from(pw) / density, f64::from(ph) / density), density))
}

/// The pixels a host point of the screen the window is on, which its guest is told
/// (`crate::geometry::Layout::screen_scale`), for a window of `density` pixels a unit of SDL's
/// sizes ([`metrics`]): the density on Wayland, whose sizes are points; on X11 and Windows, whose
/// sizes are pixels and whose windows have a density of 1 at any scale, SDL's display scale of
/// the window, its screen's content scale (`crate::sdl::units`): 1.5 on a Windows screen at 150%.
/// SDL tells a change of it (`SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED`), which lays the window out
/// again (`crate::sdl::shell`).
pub(crate) fn screen_scale(shell: &Shell, density: f64) -> f64 {
    // SAFETY: the window is SDL's, on this thread.
    let display_scale = unsafe { SDL_GetWindowDisplayScale(shell.sdl) };
    units::pixels_per_point(density, display_scale)
}

/// What the window knows for an event at `point` (SDL's, in points).
fn at(shell: &Shell, point: (f32, f32)) -> At {
    let at = at_no_point(shell);
    let point = pointer_point(point, shell.os.pixels, at.image);
    At {
        point: Some(point),
        ..at
    }
}

/// SDL's `point` as the window's point the pointer is at, over `image`, as SDL's driver reports
/// the pointer (`pixels`). Where the point names a pixel, the top-left corner of the pixel the
/// pointer is on, the point is that pixel's centre, but for the image's first and last row and
/// column ([`whole_pixel_point`]): on Windows every point does, a fraction or none (SDL reports
/// none), and on an X server a whole one does ([`Pixels`]). Elsewhere, and on an X server a
/// point with a fraction in either coordinate, SDL's point is the window's.
fn pointer_point(point: (f32, f32), pixels: Pixels, image: Rect) -> (f64, f64) {
    let point = (f64::from(point.0), f64::from(point.1));
    let names_a_pixel = match pixels {
        Pixels::Whole => true,
        Pixels::WholeOrExact => point.0.fract() == 0.0 && point.1.fract() == 0.0,
        Pixels::Exact => false,
    };
    if !names_a_pixel {
        return point;
    }
    (
        whole_pixel_point(point.0, image.x, image.width),
        whole_pixel_point(point.1, image.y, image.height),
    )
}

/// Whether `shell`'s SDL window is an X11 window (SDL's driver is X11/XWayland, not Wayland).
#[cfg(target_os = "linux")]
pub(crate) fn on_x11(shell: &Shell) -> bool {
    shell.os.x11
}

/// The pointer `client` (a window client pixel) over `shell`'s image, normalized as a drop's
/// point is: `(norm_x, norm_y, in_image)`.
#[cfg_attr(
    not(any(target_os = "windows", target_os = "linux")),
    allow(
        dead_code,
        reason = "only the drop targets of Windows and of an X server's windows read it"
    )
)]
pub(crate) fn drag_point(shell: &Shell, client: (f64, f64)) -> (f64, f64, bool) {
    let point = pointer_point(
        (client.0 as f32, client.1 as f32),
        shell.os.pixels,
        shell.layout.image,
    );
    crate::geometry::normalized(point, &shell.layout.image)
}

/// Registers the window's own live host-drag target where the OS has one (Windows' OLE, Linux
/// X11's XDND, Linux Wayland's `wl_data_device`), after its SDL window is open and laid out.
pub(crate) fn drag_in_install(shell: &Shell) {
    #[cfg(target_os = "windows")]
    // SAFETY: the window is SDL's, on this thread.
    super::super::windows::drop_target_install(shell.sdl, shell.window.id());
    #[cfg(target_os = "linux")]
    if shell.os.x11 {
        // SAFETY: the window is SDL's, on this thread.
        unsafe {
            super::super::linux::x11_dnd_install(shell.sdl, shell.window.id());
        }
    } else {
        // SAFETY: the window is SDL's, on this thread.
        unsafe {
            super::super::linux::wayland_dnd_install(shell.sdl, shell.window.id());
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    let _ = shell;
}

/// Revokes the window's own live host-drag target before the window goes (X11's XDND or
/// Wayland's `wl_data_device`).
pub(crate) fn drag_in_remove(shell: &Shell) {
    #[cfg(target_os = "windows")]
    // SAFETY: the window is SDL's, still alive, on this thread.
    super::super::windows::drop_target_remove(shell.sdl);
    #[cfg(target_os = "linux")]
    if shell.os.x11 {
        // SAFETY: the window is SDL's, still alive, on this thread.
        unsafe {
            super::super::linux::x11_dnd_remove(shell.sdl);
        }
    } else {
        // SAFETY: the window is SDL's, still alive, on this thread.
        unsafe {
            super::super::linux::wayland_dnd_remove(shell.sdl);
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    let _ = shell;
}

/// How far inside the image's far edge the point of its last row or column is: less than a
/// guest pixel of any mode, which is at least 1/65535 of the image across (a mode is at most
/// 65535 pixels), the image being a pixel or more, so the point is on the guest's last pixel and
/// still on the image.
const INSIDE_THE_FAR_EDGE: f64 = 1.0 / 65536.0;

/// Along one axis, the point that stands for the pixel `at` is in, for an image from `origin`,
/// `extent` long: the pixel's centre, but on the image's first pixel the image's near edge, and
/// on its last [`INSIDE_THE_FAR_EDGE`] inside its far edge, so the person reaches the guest's
/// first and last pixel by the image's first and last at any scale. On an image smaller than the
/// guest's mode a pixel shows more than one guest pixel, and the centre misses them: the first
/// pixel's from two guest pixels a pixel up, the last's above two.
fn whole_pixel_point(at: f64, origin: f64, extent: f64) -> f64 {
    let pixel = at.floor();
    let end = origin + extent;
    if pixel == origin.floor() {
        origin
    } else if pixel == end.ceil() - 1.0 {
        end - INSIDE_THE_FAR_EDGE
    } else {
        pixel + 0.5
    }
}

/// The point SDL's warp is given for the window's `point`, as SDL's driver places a warped
/// pointer (`pixels`). On Windows ([`Pixels::Whole`]) the warp puts the pointer on the pixel at
/// the point rounded (`WIN_WarpMouse`'s `SetCursorPos`), which Windows' next motion reports, and
/// reports the point itself as the warp's own motion: the point is the top-left corner of the
/// pixel it is in, so both name that pixel ([`pointer_point`]). A guest pixel's centre, `n + 0.5`
/// on an image a pixel a guest pixel, would round to the pixel after it. Elsewhere the point
/// itself: an X server truncates it to the pixel it is in ([`Pixels::WholeOrExact`]), the pixel
/// its next motion names.
fn warp_point(point: (f64, f64), pixels: Pixels) -> (f32, f32) {
    let point = if pixels == Pixels::Whole {
        (point.0.floor(), point.1.floor())
    } else {
        point
    };
    (point.0 as f32, point.1 as f32)
}

/// What the window knows, with no pointer event.
fn at_no_point(shell: &Shell) -> At {
    At {
        point: None,
        image: shell.layout.image,
        guest: shell.window.mode(),
        cursor: shell.window.shown_cursor_at(),
    }
}

/// The guest showed or hid its cursor: the input may let go of the pointer driving the guest's
/// mouse ([`input::Input::cursor_changed`]).
pub(crate) fn cursor_changed(shell: &mut Shell) {
    let at = at_no_point(shell);
    shell.input.cursor_changed(&at);
    apply_hold(shell);
}

/// The full-screen chord: asks SDL to take `shell`'s window out of full screen where SDL says the
/// window system has it there, else into it (the module doc).
fn toggle_full_screen(shell: &Shell) {
    // SAFETY: the window is SDL's, on this thread.
    let flags = unsafe { SDL_GetWindowFlags(shell.sdl) };
    let to = (flags & SDL_WINDOW_FULLSCREEN).0 == 0;
    log::debug!(
        "window {:?}: the full-screen chord, {}",
        shell.window.title(),
        if to {
            "into full screen"
        } else {
            "out of full screen"
        }
    );
    // SAFETY: as above.
    if !unsafe { SDL_SetWindowFullscreen(shell.sdl, to) } {
        shell::refused(
            if to {
                "the window does not go full screen"
            } else {
                "the window does not leave full screen"
            },
            shell.window.title(),
        );
    }
}

/// SDL said the window went full screen (`entered`) or left it, at the chord
/// ([`toggle_full_screen`]), at a borderless window's opening or as the window system did it on its
/// own: the shell's mark follows.
#[cfg(target_os = "windows")]
pub(crate) fn full_screen_changed(shell: &mut Shell, entered: bool) {
    if !entered {
        drop(shell.os.full_screen.take());
    } else if shell.os.full_screen.is_none() {
        // SAFETY: the window is SDL's, on this thread, which made it.
        shell.os.full_screen =
            unsafe { super::super::windows::FullScreenMark::of(shell.sdl, shell.window.title()) };
    }
}

/// Whether the wheel event handed over now is a touchpad's fingers', where the host says so
/// (`super::super::fingers_scrolled`): on a Wayland session, or an X server on libinput.
fn fingers_scrolled() -> bool {
    #[cfg(target_os = "linux")]
    return super::super::fingers_scrolled();
    #[cfg(not(target_os = "linux"))]
    false
}

/// An input event of type `kind` for the window: the pointer, a button, the wheel or a key, to
/// the window's input, or to the question open in the window ([`ask`]). Whether the keyboard's grab
/// or the title follows (the release chord).
pub(crate) fn input_event(shell: &mut Shell, kind: u32, event: &SDL_Event) -> bool {
    #[cfg(target_os = "linux")]
    if shell.os.question.is_some() {
        question_event(shell, kind, event);
        return false;
    }
    match kind {
        k if k == SDL_EVENT_MOUSE_MOTION.0 => {
            // SAFETY: a motion event.
            let motion = unsafe { event.motion };
            let point = (motion.x, motion.y);
            let at = at(shell, point);
            if shell.input.is_locked() {
                // The pointer is locked: SDL reports its motion alone.
                let by = (f64::from(motion.xrel), f64::from(motion.yrel));
                shell.input.moved_by(by, &at);
            } else {
                shell.input.moved(&at);
                shell.pointer_over((f64::from(point.0), f64::from(point.1)));
            }
            false
        }
        k if k == SDL_EVENT_MOUSE_BUTTON_DOWN.0 || k == SDL_EVENT_MOUSE_BUTTON_UP.0 => {
            // SAFETY: a button event.
            let b = unsafe { event.button };
            let at = at(shell, (b.x, b.y));
            let bit = input::button_bit(b.button);
            if b.down {
                shell.input.button_down(bit, &at);
            } else {
                shell.input.button_up(bit, &at);
            }
            false
        }
        k if k == SDL_EVENT_MOUSE_WHEEL.0 => {
            // SAFETY: a wheel event.
            let w = unsafe { event.wheel };
            let at = at(shell, (w.mouse_x, w.mouse_y));
            let wheel = Wheel {
                notches: (w.integer_x, w.integer_y),
                lines: (w.x, w.y),
                flipped: w.direction == SDL_MOUSEWHEEL_FLIPPED,
                at: w.timestamp,
                fingers: fingers_scrolled(),
            };
            shell.input.wheel(wheel, &at);
            false
        }
        #[cfg(target_os = "linux")]
        k if (SDL_EVENT_PINCH_BEGIN.0..=SDL_EVENT_PINCH_END.0).contains(&k) => {
            // SAFETY: a pinch's event.
            let pinch = unsafe { event.pinch };
            // SDL's nanoseconds; 0 would say none.
            let time_us = ((pinch.timestamp / 1000) as u32).max(1);
            if k == SDL_EVENT_PINCH_BEGIN.0 {
                let at = pointer_at(shell);
                shell.input.pinch_begins(&at, time_us);
            } else if k == SDL_EVENT_PINCH_UPDATE.0 {
                // SDL's header calls it the change since the last event; it passes on what Wayland
                // and the X server give, the change since the pinch began (SDL 3.4.22's
                // `handle_pinch_update` and `X11_HandleXinput2Event`).
                // How far they turned SDL leaves out, and Wayland's compositor tells with the clock.
                let turned = -super::super::pinch_around();
                shell.input.pinched(f64::from(pinch.scale), turned, time_us);
            } else {
                shell.input.lift_fingers();
            }
            false
        }
        k if k == SDL_EVENT_KEY_DOWN.0 || k == SDL_EVENT_KEY_UP.0 => {
            // SAFETY: a key event.
            let key = unsafe { event.key };
            if key.down && !key.repeat && key.scancode != SDL_SCANCODE_CAPSLOCK {
                shell
                    .input
                    .host_caps_lock((key.r#mod & SDL_KMOD_CAPS) != SDL_KMOD_NONE);
            }
            let reaction = keymap::usb_usage(key.scancode.0)
                .map(|usage| shell.input.key(usage, key.down, key.repeat))
                .unwrap_or_default();
            if reaction.full_screen {
                toggle_full_screen(shell);
            }
            reaction.held_changed
        }
        _ => false,
    }
}

/// Whether the host's Caps Lock is on, as SDL last heard of it: its window systems tell it as the
/// window gains the keyboard, and SDL keeps it as the window loses it (read from SDL 3.4.22's
/// code).
pub(crate) fn caps_lock() -> bool {
    // SAFETY: SDL's video runs on this thread.
    (unsafe { SDL_GetModState() } & SDL_KMOD_CAPS) != SDL_KMOD_NONE
}

/// Locks the host's pointer as a drag goes past the image's edge, or as it drives the guest's
/// mouse, or lets it go, as the input asks ([`input::Input::take_hold`]): SDL's relative
/// mode, which on Wayland locks the pointer (pointer-constraints' lock) and reports its motion
/// (relative-pointer), hiding it; on X11 it holds it in the window, hidden, and reports its raw
/// motion. Letting go warps the pointer to the point first, so SDL puts it there as the lock
/// ends (on Wayland the lock's cursor position hint, or pointer-warp). A lock SDL refuses gives
/// the pointer back to the window, where it was held. The title follows, naming the release chord
/// while a game's lock holds.
///
/// Gone past the edge, the motion is the host's pointer's, in the window's points, scaled as
/// the host moves its pointer (`SDL_MOUSE_RELATIVE_SYSTEM_SCALE` 1); driving the guest's mouse,
/// it is the device's own counts (0: on Wayland relative-pointer's unaccelerated motion), which
/// the guest scales as it scales a mouse's.
pub(crate) fn apply_hold(shell: &mut Shell) {
    let Some(hold) = shell.input.take_hold() else {
        return;
    };
    match hold {
        Hold::Lock | Hold::Raw => {
            let raw = hold == Hold::Raw;
            let scale = if raw { c"0" } else { c"1" };
            // SAFETY: the window is SDL's, on this thread; both strings are NUL-terminated, and
            // SDL copies them.
            let locked = unsafe {
                SDL_SetHint(c"SDL_MOUSE_RELATIVE_SYSTEM_SCALE".as_ptr(), scale.as_ptr());
                SDL_SetWindowRelativeMouseMode(shell.sdl, true)
            };
            log::debug!(
                "window {:?}: the pointer {} (locked: {locked})",
                shell.window.title(),
                if raw {
                    "drives the guest's mouse"
                } else {
                    "goes past the image's edge"
                }
            );
            if !locked {
                shell::refused(
                    if raw {
                        "no pointer lock, so a game's mouse stops at the image's edge"
                    } else {
                        "no pointer lock, so the pointer stays at the image's edge"
                    },
                    shell.window.title(),
                );
                shell.input.lock_refused();
                apply_hold(shell);
            }
        }
        Hold::Unlock(point) => {
            let (x, y) = warp_point(point, shell.os.pixels);
            // SAFETY: as above; in relative mode the warp sets where the pointer goes as it ends.
            unsafe {
                SDL_WarpMouseInWindow(shell.sdl, x, y);
                SDL_SetWindowRelativeMouseMode(shell.sdl, false);
            }
            log::debug!(
                "window {:?}: the pointer is back at {point:?}",
                shell.window.title()
            );
            shell.refresh_cursor();
        }
        Hold::Free => {
            // SAFETY: as above. No warp here: the window of the display the guest's cursor is on
            // puts the pointer over it next ([`put_pointer`]), posted behind this.
            unsafe {
                SDL_SetWindowRelativeMouseMode(shell.sdl, false);
            }
            log::debug!(
                "window {:?}: the drag past the image's edge ended, the pointer let go where it is",
                shell.window.title()
            );
            shell.refresh_cursor();
        }
    }
    shell.refresh_title();
}

/// Puts the host's pointer at `point`, in the window's points, where a drag gone past another
/// window's image's edge ended over this window's display, so that the host's pointer and the
/// guest's cursor agree (`crate::sdl::shell::pointer_dropped`): SDL's warp, which on an X server
/// moves the pointer there (`XWarpPointer`) and on Windows (`SetCursorPos`). The window the drag
/// left let the pointer go first, on this thread ([`Hold::Free`]). Not in a Wayland session
/// ([`warp_moves_the_pointer`]): on Wayland a client places the pointer only inside the surface it
/// is over (the pointer lock's cursor position hint as the lock ends, or pointer-warp with the
/// pointer's enter on that surface), and it is over the window the drag left, so the compositor
/// leaves it where that window let it go; through XWayland the warp moves XWayland's own pointer
/// and not the compositor's. There a drag's end keeps the pointer away (`crate::input::Guest`'s
/// `stays_away`, from the window's [`State`]'s `warps` as it opened), so no window drops one and
/// none comes here; one that did would move nothing.
pub(crate) fn put_pointer(shell: &mut Shell, point: (f64, f64)) {
    if !shell.os.warps {
        log::debug!(
            "window {:?}: a drag past another image's edge ended here, where no warp moves the host's pointer: it is moved nowhere",
            shell.window.title()
        );
        return;
    }
    let (x, y) = warp_point(point, shell.os.pixels);
    // SAFETY: the window is SDL's, on this thread.
    unsafe { SDL_WarpMouseInWindow(shell.sdl, x, y) };
    log::debug!(
        "window {:?}: the drag past another image's edge ended here: the pointer goes to {point:?}",
        shell.window.title()
    );
    shell.refresh_cursor();
}

/// SDL's video driver's name: `wayland` or `x11` on Linux, `windows` on Windows.
pub(super) fn video_driver() -> String {
    // SAFETY: SDL's video runs on this thread; the driver's name is a string SDL keeps.
    let name = unsafe { SDL_GetCurrentVideoDriver() };
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated string SDL keeps.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

/// Whether a Wayland compositor runs the session (`WAYLAND_DISPLAY` is set), read once for the
/// process: SDL's choice of driver logged (`super::ui`) and each window's [`State`]'s `warps`
/// take this one answer.
pub(crate) fn wayland_session() -> bool {
    static SESSION: OnceLock<bool> = OnceLock::new();
    *SESSION.get_or_init(|| std::env::var_os("WAYLAND_DISPLAY").is_some())
}

/// Whether SDL's warp moves the host's pointer, with SDL's `driver` and a Wayland compositor
/// running or not (`wayland_session`): on an X server and on Windows. Not on Wayland, and not
/// through XWayland, whose warp moves only XWayland's own pointer: the compositor's, the one the
/// person sees, stays where it was (measured on KWin 6.8.3 with Xwayland 24.1.15, potluck job
/// 86210: each of two drops' warps put XWayland's pointer over the guest's cursor and left
/// KWin's apart from it; after one, 50 points short, the next move of the mouse took XWayland's
/// back to KWin's; after the other, 168 points away, XWayland's moved on from the warp's point,
/// and the guest's cursor with it, away from the pointer the person sees).
fn warp_moves_the_pointer(driver: &str, wayland_session: bool) -> bool {
    match driver {
        "wayland" => false,
        "x11" => !wayland_session,
        _ => true,
    }
}

/// How SDL's driver reports the pointer, which the window's point is read from
/// ([`pointer_point`]), and places a warped one, which SDL's warp is given ([`warp_point`]): one
/// answer for each window, by SDL's running driver ([`pixels_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pixels {
    /// Windows': SDL reports the pointer as a whole pixel, the top-left corner of the pixel
    /// under it, and a warp as the very point it was given (`WIN_WarpMouse`), and Windows puts a
    /// warped pointer on the pixel at its point rounded.
    Whole,
    /// An X server's, XWayland's among them. SDL takes the pointer's position from XI2's
    /// `XI_Motion`, its `event_x` and `event_y`, which it selects on each window and which
    /// stand in for the core `MotionNotify` (`X11_HandleXinput2Event`,
    /// `X11_Xinput2HandlesMotionForWindow`). The X server keeps its pointer on whole pixels: a
    /// warp's point is truncated to the pixel it is in (`ProcXIWarpPointer`), and XI2's position
    /// is that pixel plus the device's own fraction (`event_set_root_coordinates`). XWayland's
    /// positions carry none (measured with Xwayland 24.1.14 under KWin, potluck job
    /// 104340: 0 of 120 motions, 28 of an absolute pointer and 92 of a relative mouse,
    /// had a fraction), so a whole position names the pixel the pointer is on, and one with a
    /// fraction is the point itself.
    WholeOrExact,
    /// Wayland's and any other driver's: SDL's point is the window's.
    Exact,
}

/// The [`Pixels`] of SDL's running `driver` ([`video_driver`]): a session's window system
/// decides it, and not the build's target, so a window on Wayland takes SDL's point as it is.
fn pixels_of(driver: &str) -> Pixels {
    match driver {
        "windows" => Pixels::Whole,
        "x11" => Pixels::WholeOrExact,
        _ => Pixels::Exact,
    }
}

/// Asks SDL for the keyboard grab (`wanted`), or lets it go (the module doc), logging what that
/// left, and where the release chord let it go, the chord's keys (`crate::grab::keyboard_line`).
pub(crate) fn grab_keyboard(shell: &mut Shell, wanted: bool) {
    // SAFETY: the window is SDL's, on this thread.
    let asked = unsafe { SDL_SetWindowKeyboardGrab(shell.sdl, wanted) };
    #[cfg(target_os = "windows")]
    if !wanted {
        super::super::windows::take_volume_keys(shell.sdl, false);
    }
    let refused = (!asked).then(crate::sdl::sdl_error);
    // SAFETY: as above.
    let held = unsafe { SDL_GetWindowKeyboardGrab(shell.sdl) };
    let outcome = grab_outcome(wanted, held, refused.as_deref());
    let chord = shell.input.take_chord();
    let change = KeyboardChange::Grab {
        outcome: &outcome,
        chord: &chord,
    };
    let (id, title) = (shell.window.id(), shell.window.title());
    log::info!(
        "{}",
        grab::keyboard_line(id, title, crate::native::now(), change)
    );
}

/// Whether SDL turns Alt+F4 into a close request (`SDL_WINDOWS_CLOSE_ON_ALT_F4`) in the window
/// that has the keyboard, `grabbed` whether it holds the keyboard grab: not while it does, so
/// Alt+F4 reaches the guest as the shell's other shortcuts do; once the release chord gives the
/// shell its keys, Alt+F4 closes the window, as the shell's own would. SDL answers a key message
/// itself and never hands it to `DefWindowProc`, so Windows' own Alt+F4 never closes the window,
/// and with the hint at its default SDL closes it at Alt+F4 even through its hook, F4 never
/// reaching the guest (read from SDL 3.4.22's code, `WIN_WindowProc`; measured on Windows 11 with
/// the grab, potluck job 85459: the guest got Alt alone, and the close's question opened).
#[cfg(any(target_os = "windows", test))]
fn close_on_alt_f4(grabbed: bool) -> &'static CStr {
    if grabbed { c"0" } else { c"1" }
}

/// What follows the keyboard's grab on Windows: the volume keys' hook
/// (`super::super::windows::take_volume_keys`), held while the window has the keyboard and holds
/// the grab, and Alt+F4 ([`close_on_alt_f4`]). SDL reads the Alt+F4 hint at each key, and the
/// hint is the process's, so it is set for the window with the keyboard, as it gains it and at
/// the release chord (`crate::sdl::shell::Shell::held_changed`).
#[cfg(target_os = "windows")]
pub(crate) fn keys_follow(shell: &Shell) {
    // SAFETY: the window is SDL's, on this thread.
    let flags = unsafe { SDL_GetWindowFlags(shell.sdl) };
    let has_focus = (flags & SDL_WINDOW_INPUT_FOCUS).0 != 0;
    super::super::windows::take_volume_keys(shell.sdl, has_focus && shell.input.holds_keyboard());
    if !has_focus {
        return;
    }
    let close = close_on_alt_f4(shell.input.holds_keyboard());
    // SAFETY: both are NUL-terminated strings SDL copies.
    unsafe { SDL_SetHint(c"SDL_WINDOWS_CLOSE_ON_ALT_F4".as_ptr(), close.as_ptr()) };
}

/// Windows gives the window the touchpad's gestures its shell acts on while the guest gets them
/// ([`input::Input::takes_shell_gestures`]), and keeps them from there on, where fingers still on the
/// guest's trackpad lift.
#[cfg(target_os = "windows")]
pub(crate) fn gestures_follow(shell: &mut Shell) {
    let takes = shell.input.takes_shell_gestures();
    // SAFETY: SDL's window, open, on the UI thread, which made it.
    let hwnd = unsafe { super::super::windows::handle_of(shell.sdl) };
    if super::super::windows::take_shell_gestures(hwnd, takes) && !takes {
        shell.input.lift_fingers();
    }
}

/// What asking for the keyboard grab (`wanted`) or letting it go left: whether SDL then holds it
/// (`held`), and the error where SDL refused it.
fn grab_outcome(wanted: bool, held: bool, refused: Option<&str>) -> String {
    match (wanted, held, refused) {
        (true, true, _) => "keyboard grabbed: SDL holds the keyboard grab, so the compositor's \
                            shortcuts go to the guest"
            .into(),
        (true, false, Some(error)) => format!(
            "SDL cannot grab the keyboard ({error}): the compositor keeps its own shortcuts"
        ),
        (true, false, None) => {
            "keyboard grab asked: SDL takes it each time the window gains the keyboard".into()
        }
        (false, _, _) => {
            "keyboard grab let go: the compositor's shortcuts are its own again".into()
        }
    }
}

/// The button of the question's Turn Off (`crate::close`).
const TURN_OFF_ID: c_int = 1;

/// The button of the question's Cancel, the default, and the answer where no button is chosen.
const CANCEL_ID: c_int = 0;

/// Asks the person whether to turn the VM off, for windows `ids` (`crate::close`), over `shell`'s
/// window: on Linux in the window itself, which the library draws (`ask_in_the_window`), and in
/// a dialog where the window cannot draw it, or first where nobody would see it there
/// (`out_of_sight`); on Windows in a dialog, the system's message box, which the window owns
/// ([`ask_in_a_dialog`]). Neither holds the UI thread.
///
/// From the close to the answer, nothing of the window's input reaches the guest
/// ([`input::Input::question_opened`]): the events at hand before the question shows, a key that
/// went down after the close's lift among them, the keys and clicks the question takes, and the
/// ups of the keys a dialog takes.
pub(crate) fn ask(shell: &mut Shell, ids: Vec<u64>) {
    shell.input.question_opened();
    #[cfg(target_os = "linux")]
    if out_of_sight(wayland_session(), shell.window.surface().is_visible()) {
        ask_in_a_dialog(shell.window.id(), ids, ask_in_the_window_after_all);
        return;
    }
    #[cfg(target_os = "linux")]
    let Err(ids) = ask_in_the_window(shell, ids) else {
        return;
    };
    ask_in_a_dialog(shell.window.id(), ids, ask_in_sdls_box);
}

/// Whether a question drawn in the window would be seen by nobody, `visible` saying whether any
/// part of the window shows: on Wayland (`wayland`) where none does, as when the window is minimized
/// or covered and closed from the task bar. A compositor tells no program that its window is
/// minimized, so SDL restores none there, and it need not raise a window for a program without the
/// focus. On X11 the window is restored and raised.
#[cfg(target_os = "linux")]
fn out_of_sight(wayland: bool, visible: bool) -> bool {
    wayland && !visible
}

/// Asks the question for windows `ids` in window `id` after all, where the dialog asked first
/// ([`out_of_sight`]) did not show, as with no zenity: it is there once the person opens the
/// window. SDL's message box where the window can't draw it either.
#[cfg(target_os = "linux")]
fn ask_in_the_window_after_all(id: u64, ids: Vec<u64>) {
    let mut left = Some(ids);
    shell::with_shell(id, |s| {
        if !s.closed
            && let Some(ids) = left.take()
        {
            left = ask_in_the_window(s, ids).err();
        }
    });
    if let Some(ids) = left {
        ask_in_sdls_box(id, ids);
    }
}

/// Asks the question in `shell`'s window (`super::question`): drawn over the frame by its render
/// thread, the window's keys and clicks going to it ([`question_event`]), the host's arrow over it
/// ([`asks`]); on X11 the window restored where it is minimized, and raised. `ids` back where the
/// window has no drawable to draw it in yet, or the GPU's device is lost. A render thread that can
/// draw no more hands the question to a dialog ([`overlay_unshown`]).
#[cfg(target_os = "linux")]
fn ask_in_the_window(shell: &mut Shell, ids: Vec<u64>) -> Result<(), Vec<u64>> {
    let layout = shell.layout;
    if layout.drawable.0 == 0 || layout.drawable.1 == 0 || close::topic() == close::Topic::GpuLost {
        return Err(ids);
    }
    let question = super::question::Question::new(ids, &layout, close::topic());
    shell.window.surface().set_overlay(Some(question.overlay()));
    shell.os.question = Some(question);
    // SAFETY: the window is SDL's, on this thread.
    unsafe {
        if (SDL_GetWindowFlags(shell.sdl) & SDL_WINDOW_MINIMIZED).0 != 0 {
            SDL_RestoreWindow(shell.sdl);
        }
        SDL_RaiseWindow(shell.sdl);
    }
    shell.refresh_cursor();
    log::info!(
        "window {:?}: {:?} shows in the window",
        shell.window.title(),
        close::topic().title()
    );
    Ok(())
}

/// An input event of type `kind` for the question open in `shell`'s window: its keys, and the
/// left button's clicks at their pixels of the drawable (`super::question`). A focus moved draws
/// it again; an answer ends it ([`answered_in_the_window`]).
#[cfg(target_os = "linux")]
fn question_event(shell: &mut Shell, kind: u32, event: &SDL_Event) {
    use super::question::Step;
    let scale = shell.layout.scale;
    let Some(question) = shell.os.question.as_mut() else {
        return;
    };
    let step = match kind {
        k if k == SDL_EVENT_KEY_DOWN.0 || k == SDL_EVENT_KEY_UP.0 => {
            // SAFETY: a key event.
            let key = unsafe { event.key };
            keymap::usb_usage(key.scancode.0).map_or(Step::Nothing, |usage| {
                question.key(usage, key.down, key.repeat)
            })
        }
        k if k == SDL_EVENT_MOUSE_BUTTON_DOWN.0 || k == SDL_EVENT_MOUSE_BUTTON_UP.0 => {
            // SAFETY: a button event.
            let b = unsafe { event.button };
            if input::button_bit(b.button) == crate::config::BUTTON_LEFT {
                let point = (f64::from(b.x) * scale, f64::from(b.y) * scale);
                question.click(b.down, point)
            } else {
                Step::Nothing
            }
        }
        _ => Step::Nothing,
    };
    match step {
        Step::Nothing => {}
        Step::Redraw => shell.window.surface().set_overlay(Some(question.overlay())),
        Step::Answer(answer) => answered_in_the_window(shell, answer),
    }
}

/// The person answered the question in `shell`'s window: it goes, the window's input goes on, and
/// the answer goes to [`shell::answered`], posted, to run with no window borrowed.
#[cfg(target_os = "linux")]
fn answered_in_the_window(shell: &mut Shell, answer: Answer) {
    let Some(question) = shell.os.question.take() else {
        return;
    };
    shell.window.surface().set_overlay(None);
    shell.input.question_answered();
    shell.refresh_cursor();
    let ids = question.ids;
    super::ui::post(move || shell::answered(&ids, answer));
}

/// Window `id`'s render thread draws nothing (its GPU device lost, its surface gone, or no
/// swapchain), so the question open in it does not show (`super::render`): it is asked in a
/// dialog instead ([`ask_in_a_dialog`]), the input held as it was.
#[cfg(target_os = "linux")]
pub(super) fn overlay_unshown(id: u64) {
    let ids = shell::with_shell(id, |s| {
        let question = s.os.question.take()?;
        s.window.surface().set_overlay(None);
        s.refresh_cursor();
        Some(question.ids)
    })
    .flatten();
    if let Some(ids) = ids {
        log::warn!(
            "the window draws nothing: the question before turning the VM off shows in a dialog"
        );
        ask_in_a_dialog(id, ids, ask_in_sdls_box);
    }
}

/// Whether a question is open in `shell`'s window, over which the host's arrow shows.
#[cfg(target_os = "linux")]
pub(crate) fn asks(shell: &Shell) -> bool {
    shell.os.question.is_some()
}

/// Whether a question is open in the window: none on Windows, whose question is a dialog.
#[cfg(not(target_os = "linux"))]
pub(crate) fn asks(_shell: &Shell) -> bool {
    false
}

/// The window was laid out again: the question open in it is laid out for the new drawable and
/// drawn again where that changed it.
#[cfg(target_os = "linux")]
pub(crate) fn laid_out(shell: &mut Shell) {
    if let Some(question) = shell.os.question.as_mut()
        && question.relayout(&shell.layout)
    {
        shell.window.surface().set_overlay(Some(question.overlay()));
    }
}

/// Asks the question for windows `ids` in a dialog over window `id`, posted to run after the
/// events at hand with no window borrowed: the OS's own on a thread of its own (`super::dialog`),
/// so the UI thread runs on while it is up, its answer posted back to [`finish`]; where it does
/// not show, `unshown` asks instead. A window whose display ended before the question showed asks
/// nothing.
fn ask_in_a_dialog(id: u64, ids: Vec<u64>, unshown: fn(u64, Vec<u64>)) {
    super::ui::post(move || {
        match shell::with_shell(id, |s| (!s.closed).then_some(s.sdl)).flatten() {
            Some(parent) => super::dialog::ask(id, parent, ids, unshown),
            None => finish(id, &ids, Answer::Cancel),
        }
    });
}

/// The question for windows `ids`, asked over window `id`, has `answer`: the window's input goes
/// on, and the answer goes to [`shell::answered`], on the UI thread.
pub(super) fn finish(id: u64, ids: &[u64], answer: Answer) {
    shell::with_shell(id, |s| s.input.question_answered());
    shell::answered(ids, answer);
}

/// Asks the question for windows `ids` in SDL's message box over window `id`, where the OS's dialog
/// did not show (`super::dialog`): on Linux SDL tries zenity's question, then its own X11 dialog,
/// which the window owns on X11 and under XWayland, and on Wayland nothing else; on Windows its own
/// dialog, which the window owns. Read from SDL 3.4.22's code. SDL's message box holds the thread it
/// runs on until it is answered, the UI thread here, which made the window, as SDL asks: the other
/// windows' events and the work posted wait meanwhile, while the render threads draw on. A window
/// whose display ended meanwhile asks nothing.
pub(super) fn ask_in_sdls_box(id: u64, ids: Vec<u64>) {
    let answer = match shell::with_shell(id, |s| (!s.closed).then_some(s.sdl)).flatten() {
        Some(parent) => {
            let (shown, answer) = question(parent);
            if !shown {
                log::warn!(
                    "the question before turning the VM off does not show ({}): the VM runs on",
                    sdl_error()
                );
            }
            answer
        }
        None => Answer::Cancel,
    };
    finish(id, &ids, answer);
}

/// Shows the question over `parent`, OK alone while the VM is being saved ([`close::Topic`]), and
/// waits for its answer ([`answer_of`]): whether SDL showed it (none on Linux with no zenity on
/// Wayland, or no X server, where the VM runs on), and the answer.
fn question(parent: *mut SDL_Window) -> (bool, Answer) {
    let topic = close::topic();
    let title = c_string(topic.title());
    let message = c_string(topic.detail());
    let turn_off = c_string(close::TURN_OFF);
    let cancel = c_string(topic.keep());
    let both = question_buttons(&turn_off, &cancel);
    let cancel_alone = [both[usize::from(cfg!(target_os = "windows"))]];
    let buttons: &[_] = if topic.turns_off() {
        &both
    } else {
        &cancel_alone
    };
    let data = SDL_MessageBoxData {
        flags: SDL_MESSAGEBOX_WARNING | SDL_MESSAGEBOX_BUTTONS_LEFT_TO_RIGHT,
        window: parent,
        title: title.as_ptr(),
        message: message.as_ptr(),
        numbuttons: if topic.turns_off() { 2 } else { 1 },
        buttons: buttons.as_ptr(),
        colorScheme: std::ptr::null(),
    };
    let mut chosen = CANCEL_ID;
    // SAFETY: SDL's video runs on this thread, which made `parent`, a window open on it; the
    // strings and the buttons outlive the call.
    let shown = unsafe { SDL_ShowMessageBox(&data, &mut chosen) };
    (shown, answer_of(shown, chosen))
}

/// The question's buttons, left to right as the OS's own dialogs place them: on Linux Cancel,
/// then Turn Off; on Windows Turn Off, then Cancel. Cancel is the default, for Return and for
/// Escape (zenity takes neither flag).
fn question_buttons(turn_off: &CStr, cancel: &CStr) -> [SDL_MessageBoxButtonData; 2] {
    let turn_off = SDL_MessageBoxButtonData {
        flags: SDL_MessageBoxButtonFlags(0),
        buttonID: TURN_OFF_ID,
        text: turn_off.as_ptr(),
    };
    let cancel = SDL_MessageBoxButtonData {
        flags: SDL_MESSAGEBOX_BUTTON_RETURNKEY_DEFAULT | SDL_MESSAGEBOX_BUTTON_ESCAPEKEY_DEFAULT,
        buttonID: CANCEL_ID,
        text: cancel.as_ptr(),
    };
    if cfg!(target_os = "windows") {
        [turn_off, cancel]
    } else {
        [cancel, turn_off]
    }
}

/// The answer of SDL's message box, `shown` or not, whose chosen button is `chosen`: Turn Off
/// only by its button; any other, the question dismissed included (`chosen` left as it was, or
/// -1 from SDL's Windows dialog), is Cancel.
fn answer_of(shown: bool, chosen: c_int) -> Answer {
    match (shown, chosen) {
        (false, _) => Answer::Unshown,
        (true, TURN_OFF_ID) => Answer::TurnOff,
        (true, _) => Answer::Cancel,
    }
}

/// The display ended: the window hides, and a question open in it ends as cancelled; on Windows
/// the shell's full-screen mark goes first. SDL's window goes once the render thread has let go
/// (`crate::sdl::shell::released`), never before.
pub(crate) fn close(shell: &mut Shell) -> bool {
    drag_in_remove(shell);
    #[cfg(target_os = "linux")]
    if let Some(question) = shell.os.question.take() {
        shell.window.surface().set_overlay(None);
        let ids = question.ids;
        super::ui::post(move || shell::answered(&ids, Answer::Cancel));
    }
    #[cfg(target_os = "windows")]
    drop(shell.os.full_screen.take());
    // SAFETY: the window is SDL's, on this thread.
    unsafe { SDL_HideWindow(shell.sdl) };
    false
}

/// The window goes: nothing of this side's stays. On Windows the window's shape is forgotten
/// (`super::super::windows::forget_shape`).
pub(crate) fn destroy(shell: Shell) {
    drag_in_remove(&shell);
    #[cfg(target_os = "windows")]
    // SAFETY: the window is SDL's, open still, on this thread.
    super::super::windows::forget_shape(unsafe { super::super::windows::handle_of(shell.sdl) });
    #[cfg(not(target_os = "windows"))]
    drop(shell);
}

#[cfg(test)]
mod tests {
    use super::input::ToHost;
    use super::*;
    use crate::input::PointerAt;
    use crate::keys::KeyEvent;

    /// A screen turned a quarter either way is turned, a panel that lies and one that stands alike;
    /// one the right way up, turned half round or of no known orientation is not
    #[cfg(target_os = "linux")]
    #[test]
    fn a_screen_is_turned_where_it_lies_and_its_panel_stands_or_the_other_way() {
        let lies = [SDL_ORIENTATION_LANDSCAPE, SDL_ORIENTATION_LANDSCAPE_FLIPPED];
        let stands = [SDL_ORIENTATION_PORTRAIT, SDL_ORIENTATION_PORTRAIT_FLIPPED];
        for a in lies {
            for b in stands {
                assert!(is_turned(a, b) && is_turned(b, a), "{} {}", a.0, b.0);
            }
        }
        for same in [lies, stands] {
            assert!(!is_turned(same[0], same[0]) && !is_turned(same[0], same[1]));
        }
        assert!(!is_turned(
            SDL_ORIENTATION_UNKNOWN,
            SDL_ORIENTATION_PORTRAIT
        ));
        assert!(!is_turned(
            SDL_ORIENTATION_LANDSCAPE,
            SDL_ORIENTATION_UNKNOWN
        ));
    }

    /// A window none of which shows on Wayland, minimized or covered, asks before it closes in a
    /// dialog first; one that shows asks in the window, and on X11 one that doesn't too, as it is
    /// restored and raised there
    #[cfg(target_os = "linux")]
    #[test]
    fn a_window_nobody_sees_on_wayland_asks_in_a_dialog_first() {
        assert!(out_of_sight(true, false));
        assert!(!out_of_sight(true, true));
        assert!(!out_of_sight(false, false) && !out_of_sight(false, true));
    }

    /// The guest pixel of a Windows pointer SDL reports at `point`, over `image` showing `mode`.
    fn windows_pointer_at(point: (f32, f32), image: Rect, mode: (u16, u16)) -> (u16, u16) {
        crate::geometry::pointer_to_guest(pointer_point(point, Pixels::Whole, image), image, mode)
    }

    /// A Windows pointer at the window's last row and column of a 2560 x 1440 image showing a
    /// 4096 x 2304 mode is at the guest's last, and at its first at the first; elsewhere SDL's
    /// point is the window's
    #[test]
    fn a_windows_pointer_is_at_the_centre_of_its_pixel() {
        let image = Rect {
            x: 0.0,
            y: 0.0,
            width: 2560.0,
            height: 1440.0,
        };
        let mode = (4096, 2304);
        let to_guest = |point| windows_pointer_at(point, image, mode);
        assert_eq!(to_guest((2559.0, 1439.0)), (4095, 2303));
        assert_eq!(to_guest((0.0, 0.0)), (0, 0));
        assert_eq!(to_guest((1280.0, 720.0)), (2048, 1152));
        assert_eq!(
            pointer_point((10.25, 3.5), Pixels::Exact, image),
            (10.25, 3.5)
        );
    }

    /// A Windows pointer at the image's first row and column reaches the guest's first, and at
    /// its last row and column the guest's last, at every downscale of a 4096 x 2304 mode: 1.6x
    /// (2560 x 1440), 2x (2048 x 1152), 2.13x (1920 x 1080) and 3.2x (1280 x 720)
    #[test]
    fn a_whole_pixel_pointer_reaches_the_guest_s_edges_at_every_downscale() {
        let mode = (4096, 2304);
        let sizes = [
            (2560_u16, 1440_u16),
            (2048, 1152),
            (1920, 1080),
            (1280, 720),
        ];
        let ends = |(width, height): (u16, u16)| {
            let image = Rect {
                x: 0.0,
                y: 0.0,
                width: f64::from(width),
                height: f64::from(height),
            };
            let to_guest = |point| windows_pointer_at(point, image, mode);
            let last = (f32::from(width - 1), f32::from(height - 1));
            ((width, height), to_guest((0.0, 0.0)), to_guest(last))
        };
        let got: Vec<_> = sizes.into_iter().map(ends).collect();
        let want: Vec<_> = sizes
            .into_iter()
            .map(|size| (size, (0, 0), (4095, 2303)))
            .collect();
        assert_eq!(got, want);
    }

    /// On an image between bars, 1280 x 720 at (128, 36) showing 4096 x 2304, a Windows pointer
    /// on the image's first and last row and column reaches the guest's first and last and is
    /// on the image, and one a pixel outside it is not
    #[test]
    fn a_whole_pixel_pointer_at_the_edges_of_an_image_between_bars_stays_on_it() {
        let image = Rect {
            x: 128.0,
            y: 36.0,
            width: 1280.0,
            height: 720.0,
        };
        let mode = (4096, 2304);
        assert_eq!(windows_pointer_at((128.0, 36.0), image, mode), (0, 0));
        assert_eq!(
            windows_pointer_at((1407.0, 755.0), image, mode),
            (4095, 2303)
        );
        let on =
            |point| crate::geometry::contains(image, pointer_point(point, Pixels::Whole, image));
        assert!(on((128.0, 36.0)));
        assert!(on((1407.0, 755.0)));
        assert!(!on((127.0, 36.0)));
        assert!(!on((128.0, 35.0)));
        assert!(!on((1408.0, 755.0)));
        assert!(!on((1407.0, 756.0)));
    }

    /// The images and modes the warp tests take, each image's size and its guest's mode: an
    /// image a pixel a guest pixel, 2x up, and 1.6x, 2x, 2.13x and 3.2x down.
    const WARP_CASES: [((u16, u16), (u16, u16)); 6] = [
        ((1920, 1080), (1920, 1080)),
        ((3840, 2160), (1920, 1080)),
        ((2560, 1440), (4096, 2304)),
        ((2048, 1152), (4096, 2304)),
        ((1920, 1080), (4096, 2304)),
        ((1280, 720), (4096, 2304)),
    ];

    /// A guest pixel of `WARP_CASES` that came back as another: the image's size, the mode, the
    /// guest pixel and the pixel it came back as.
    type WarpMiss = ((u16, u16), (u16, u16), (u16, u16), (u16, u16));

    /// The guest pixels of `WARP_CASES` that `back` does not map back to themselves: the image's
    /// corners, and inside it too where the image has a pixel or more a guest pixel. `back`
    /// takes the window's point over a guest pixel (`crate::beyond::point_of`), the image and
    /// the mode.
    fn warps_missed(back: impl Fn((f64, f64), Rect, (u16, u16)) -> (u16, u16)) -> Vec<WarpMiss> {
        let mut missed = Vec::new();
        for (size, mode) in WARP_CASES {
            let image = Rect {
                x: 0.0,
                y: 0.0,
                width: f64::from(size.0),
                height: f64::from(size.1),
            };
            let (w, h) = (mode.0 - 1, mode.1 - 1);
            let mut ats = vec![(0, 0), (w, 0), (0, h), (w, h)];
            if size.0 >= mode.0 {
                ats.extend([(1, 1), (w / 2, h / 3), (w - 1, h - 1)]);
            }
            for at in ats {
                let got = back(crate::beyond::point_of(at, image, mode), image, mode);
                if got != at {
                    missed.push((size, mode, at, got));
                }
            }
        }
        missed
    }

    /// Where a drop puts the host's pointer, the centre of the guest's pixel
    /// (`crate::beyond::point_of`), as SDL's warp on Windows reports it, the very point it was
    /// given (`WIN_WarpMouse`), maps back to that guest pixel: at the image's corners on an image
    /// a pixel a guest pixel, 2x up, and 1.6x, 2x, 2.13x and 3.2x down, and inside it too where
    /// the image has a pixel or more a guest pixel
    #[test]
    fn a_drop_s_point_as_windows_reports_it_maps_back_to_its_guest_pixel() {
        let missed = warps_missed(|point, image, mode| {
            windows_pointer_at(warp_point(point, Pixels::Whole), image, mode)
        });
        assert_eq!(missed, Vec::new());
    }

    /// The pixel a Windows warp puts the host's pointer on, its point rounded (`WIN_WarpMouse`'s
    /// `SetCursorPos`), which Windows' next motion reports, maps back to the guest pixel the drop
    /// or the game's end put it over: at the image's corners on an image a pixel a guest pixel,
    /// 2x up, and 1.6x, 2x, 2.13x and 3.2x down, and inside it too where the image has a pixel
    /// or more a guest pixel (a guest pixel's centre warped as it is, `n + 0.5`, rounds to the
    /// pixel after it). Elsewhere the warp is given the point itself
    #[test]
    fn the_pixel_a_windows_warp_lands_on_maps_back_to_its_guest_pixel() {
        let missed = warps_missed(|point, image, mode| {
            let (x, y) = warp_point(point, Pixels::Whole);
            windows_pointer_at((x.round(), y.round()), image, mode)
        });
        assert_eq!(missed, Vec::new());
        assert_eq!(warp_point((10.25, 3.5), Pixels::Exact), (10.25, 3.5));
    }

    /// The guest pixel of a pointer SDL's X11 driver reports at `point`, over `image` showing
    /// `mode`.
    fn x11_pointer_at(point: (f32, f32), image: Rect, mode: (u16, u16)) -> (u16, u16) {
        crate::geometry::pointer_to_guest(
            pointer_point(point, pixels_of("x11"), image),
            image,
            mode,
        )
    }

    /// An X server's pointer at the image's first whole row and column reaches the guest's
    /// first, and at its last the guest's last, at every downscale of a 4096 x 2304 mode: 1.6x
    /// (2560 x 1440), 2x (2048 x 1152), 2.13x (1920 x 1080) and 3.2x (1280 x 720). Taken as the
    /// point it is, the last whole pixel's top-left corner is on a guest pixel before the last
    #[test]
    fn a_whole_x11_pointer_reaches_the_guest_s_edges_at_every_downscale() {
        let mode = (4096, 2304);
        let sizes = [
            (2560_u16, 1440_u16),
            (2048, 1152),
            (1920, 1080),
            (1280, 720),
        ];
        let ends = |(width, height): (u16, u16)| {
            let image = Rect {
                x: 0.0,
                y: 0.0,
                width: f64::from(width),
                height: f64::from(height),
            };
            let to_guest = |point| x11_pointer_at(point, image, mode);
            let last = (f32::from(width - 1), f32::from(height - 1));
            ((width, height), to_guest((0.0, 0.0)), to_guest(last))
        };
        let got: Vec<_> = sizes.into_iter().map(ends).collect();
        let want: Vec<_> = sizes
            .into_iter()
            .map(|size| (size, (0, 0), (4095, 2303)))
            .collect();
        assert_eq!(got, want);
    }

    /// The pixel an X server's warp puts the pointer on, its point truncated
    /// (`ProcXIWarpPointer`), which the X server's next motion reports as a whole position, maps
    /// back to the guest pixel the drop or the game's end put it over: at the image's corners on
    /// an image a pixel a guest pixel, 2x up, and 1.6x, 2x, 2.13x and 3.2x down, and inside it
    /// too where the image has a pixel or more a guest pixel
    #[test]
    fn the_pixel_an_x_server_s_warp_lands_on_maps_back_to_its_guest_pixel() {
        let missed = warps_missed(|point, image, mode| {
            let (x, y) = warp_point(point, pixels_of("x11"));
            x11_pointer_at((x.trunc(), y.trunc()), image, mode)
        });
        assert_eq!(missed, Vec::new());
    }

    /// On an X server a position with a fraction in either coordinate, which XI2 carries where
    /// the device has one, is the point itself, and a whole one is the centre of its pixel
    #[test]
    fn an_x11_position_with_a_fraction_is_the_point_itself() {
        let image = Rect {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 50.0,
        };
        let x11 = pixels_of("x11");
        assert_eq!(pointer_point((10.25, 3.5), x11, image), (10.25, 3.5));
        assert_eq!(pointer_point((10.25, 3.0), x11, image), (10.25, 3.0));
        assert_eq!(pointer_point((10.0, 3.75), x11, image), (10.0, 3.75));
        assert_eq!(pointer_point((10.0, 3.0), x11, image), (10.5, 3.5));
    }

    /// How the pointer is read follows SDL's running driver, not the build's target: whole
    /// pixels on Windows, whole or exact on X11, and on Wayland, or any other driver, SDL's
    /// point as it is, a whole one included, and a warp given the point itself
    #[test]
    fn the_pointer_is_read_by_sdl_s_running_driver() {
        assert_eq!(pixels_of("windows"), Pixels::Whole);
        assert_eq!(pixels_of("x11"), Pixels::WholeOrExact);
        assert_eq!(pixels_of("wayland"), Pixels::Exact);
        assert_eq!(pixels_of("offscreen"), Pixels::Exact);
        let image = Rect {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 50.0,
        };
        let wayland = pixels_of("wayland");
        assert_eq!(pointer_point((10.0, 3.0), wayland, image), (10.0, 3.0));
        assert_eq!(warp_point((10.5, 3.5), wayland), (10.5, 3.5));
    }

    /// The input lets go before the shell tells the host of a close the person asks for
    /// (`shell::Shell::close_requested`): a held key and button go up, queued for the host, and
    /// the keyboard's grab stays asked for, so the input goes on as before after a cancel
    #[test]
    fn a_close_the_person_asks_for_lifts_every_key_and_keeps_the_grab() {
        let mut input = Input::new();
        input.focus_gained();
        let at = At {
            point: Some((10.0, 10.0)),
            image: Rect {
                x: 0.0,
                y: 0.0,
                width: 100.0,
                height: 50.0,
            },
            guest: Some((200, 100)),
            cursor: None,
        };
        input.button_down(crate::config::BUTTON_LEFT, &at);
        input.key(0x04, true, false);
        input.take();
        let grabbed = input.holds_keyboard();
        input.closing();
        assert_eq!(input.holds_keyboard(), grabbed);
        let pointer = ToHost::Pointer(PointerAt {
            at: (20, 20),
            mode: (200, 100),
            buttons: 0,
        });
        assert_eq!(input.take(), vec![ToHost::Key(KeyEvent::up(0x04)), pointer]);
    }

    /// The question's default, for Return and for Escape, is Cancel, and Turn Off is no default
    #[test]
    fn the_question_s_default_is_cancel() {
        let buttons = question_buttons(c"Turn Off", c"Cancel");
        let defaults =
            SDL_MESSAGEBOX_BUTTON_RETURNKEY_DEFAULT | SDL_MESSAGEBOX_BUTTON_ESCAPEKEY_DEFAULT;
        let cancel = buttons.iter().find(|b| b.buttonID == CANCEL_ID).unwrap();
        let turn_off = buttons.iter().find(|b| b.buttonID == TURN_OFF_ID).unwrap();
        assert_eq!(cancel.flags.0, defaults.0);
        assert_eq!(turn_off.flags.0, 0);
        // SAFETY: the texts are the C strings above, which live to the end of the test.
        let (cancel, turn_off) =
            unsafe { (CStr::from_ptr(cancel.text), CStr::from_ptr(turn_off.text)) };
        assert_eq!((cancel, turn_off), (c"Cancel", c"Turn Off"));
    }

    /// Only Turn Off's button is Turn Off; the question dismissed, or any other button, is
    /// Cancel, and a question that did not show is said so
    #[test]
    fn an_answer_is_turn_off_only_by_its_button() {
        assert_eq!(answer_of(true, TURN_OFF_ID), Answer::TurnOff);
        assert_eq!(answer_of(true, CANCEL_ID), Answer::Cancel);
        assert_eq!(answer_of(true, -1), Answer::Cancel);
        assert_eq!(answer_of(false, TURN_OFF_ID), Answer::Unshown);
        assert_eq!(answer_of(false, CANCEL_ID), Answer::Unshown);
    }

    /// A drop's warp places the host's pointer on an X server and on Windows, and in a Wayland
    /// session not at all, XWayland's windows included
    #[test]
    fn a_drop_places_the_pointer_only_outside_a_wayland_session() {
        assert!(warp_moves_the_pointer("x11", false));
        assert!(warp_moves_the_pointer("windows", false));
        assert!(!warp_moves_the_pointer("x11", true));
        assert!(!warp_moves_the_pointer("wayland", true));
    }

    /// Alt+F4 is the guest's while the window holds the keyboard grab, and closes the window once
    /// the release chord has let it go
    #[test]
    fn alt_f4_closes_the_window_only_without_the_grab() {
        assert_eq!(close_on_alt_f4(true), c"0");
        assert_eq!(close_on_alt_f4(false), c"1");
    }

    /// Each ask for the keyboard grab and each letting go is logged with whether SDL holds it
    #[test]
    fn each_change_of_the_grab_says_whether_sdl_holds_it() {
        assert_eq!(
            grab_outcome(true, true, None),
            "keyboard grabbed: SDL holds the keyboard grab, so the compositor's shortcuts go to \
             the guest"
        );
        assert_eq!(
            grab_outcome(true, false, None),
            "keyboard grab asked: SDL takes it each time the window gains the keyboard"
        );
        assert_eq!(
            grab_outcome(true, false, Some("no inhibitor")),
            "SDL cannot grab the keyboard (no inhibitor): the compositor keeps its own shortcuts"
        );
        assert_eq!(
            grab_outcome(false, false, None),
            "keyboard grab let go: the compositor's shortcuts are its own again"
        );
    }
}
