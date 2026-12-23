//! SDL's window's input on macOS: AppKit's events, given to AppKit's window's input
//! ([`InputState`]) by the application before it dispatches them ([`takes`]), as AppKit's view
//! would receive them, so the guest gets what it gets from AppKit's window: keys by position on
//! ISO keyboards too, ⌘ shortcuts to the guest, key-ups under ⌘, scrolling with its phases and
//! momentum, and a game's lock of the pointer.
//!
//! Which events, and when:
//! - **Keys** of the key window, where it is one of SDL's windows: those the input takes before
//!   AppKit (a key with ⌘ held) and the others alike go to the input, as the view's `keyDown:`,
//!   `keyUp:` and `flagsChanged:`, and never on to AppKit. ⌃⌘F alone goes to AppKit and not to
//!   the input: SDL's menu has it for full screen, as AppKit's window's has.
//! - **Clicks** over the content, as the view's, the click that makes a window key among them, as
//!   the view takes the first mouse. Releases, drags and the wheel go to the window they are in;
//!   moves to the key window, while the pointer is over its content, as the view's tracking area
//!   gives them.
//! - Every mouse and scroll event goes on to AppKit afterwards, which SDL's view takes and the
//!   window ignores, so AppKit's own handling (key status, cursor rectangles, the title bar) is as
//!   for any window.
//!
//! The event's point is in the content view's points, y down, as AppKit's flipped view sees it.

use std::sync::Arc;

use objc2::MainThreadMarker;
use objc2::Message;
use objc2::rc::Retained;
use objc2_app_kit::{NSEvent, NSEventType, NSWindow};
use objc2_foundation::NSPoint;
use reims_vgpu_vulkan::os::msg;

use crate::handle::Window;
use crate::native::macos::input::{self, InputState, ViewContext};
use crate::native::macos::main_thread::shared_app;
use crate::native::macos::view::global_of;
use crate::sdl::shell::{self, Shell};

/// A window's input: AppKit's window's ([`InputState`]), which calls the host's callbacks as each
/// event comes.
pub(crate) struct Input(InputState);

impl Input {
    /// The input of `window`.
    pub(crate) fn new(window: &Arc<Window>) -> Input {
        Input(InputState::new(Arc::clone(window)))
    }

    /// The window is closing: every key and button held goes up.
    pub(crate) fn closing(&mut self) {
        self.0.window_closing();
    }

    /// The person closed the window or chose Quit: as for AppKit's window, every key and button
    /// held goes up before the person is asked.
    pub(crate) fn close_requested(&mut self) {
        self.0.window_closing();
    }

    /// The pointer left the window: AppKit gives a gesture's end to the window it began in,
    /// wherever the pointer is.
    pub(crate) fn pointer_left(&mut self) {}

    /// The window gained the keyboard: the guest's Caps Lock follows the host's. Neither grab nor
    /// title does, as macOS's window holds no keyboard grab (`crate::grab`).
    pub(crate) fn focus_gained(&mut self) -> bool {
        self.0.focus_gained();
        false
    }

    /// The window lost the keyboard: every key and button held goes up, and a game's lock lets
    /// the pointer go, which the hold's own refresh of the title follows ([`apply_hold`]).
    pub(crate) fn focus_lost(&mut self) -> bool {
        self.0.focus_lost();
        false
    }

    /// No keyboard grab: macOS's window holds none (`crate::grab`).
    pub(crate) fn holds_keyboard(&self) -> bool {
        false
    }

    /// What the title ends with: ⌃⌥⌘ while a game's lock holds.
    pub(crate) fn title_suffix(&self) -> &'static str {
        self.0.title_suffix()
    }

    /// Nothing waits: the input calls the host's callbacks as each event comes.
    pub(crate) fn flush(&mut self, _window: &Window) {}
}

/// The open window whose `NSWindow` is `window`.
fn shell_of(window: &NSWindow) -> Option<u64> {
    shell::each_open(|s| std::ptr::eq(s.os.ns_window(), window).then(|| s.window.id()))
        .first()
        .copied()
}

/// The key window's open window, where it is one of SDL's.
fn key_shell(mtm: MainThreadMarker) -> Option<u64> {
    let key = msg::get("keyWindow", || shared_app(mtm).keyWindow())?;
    shell_of(&key)
}

/// What the view would know as `event` reaches it; the event's point when `located`.
fn context(shell: &Shell, event: &NSEvent, located: bool) -> ViewContext {
    let window = shell.os.ns_window();
    let point = located
        .then(|| {
            let content = msg::get("contentView", || window.contentView())?;
            let location = msg::get("locationInWindow", || event.locationInWindow());
            let point = msg::get("convertPoint:fromView:", || {
                content.convertPoint_fromView(location, None)
            });
            let height = msg::get("bounds", || content.bounds()).size.height;
            Some((point.x, height - point.y))
        })
        .flatten();
    ViewContext {
        point,
        image: shell.layout.image,
        guest: shell.window.mode(),
        window_is_key: msg::get("isKeyWindow", || window.isKeyWindow()),
        cursor: shell.window.shown_cursor_at(),
    }
}

/// The guest showed or hid its cursor: a pointer driving the guest's mouse may be the window's
/// again ([`InputState::cursor_changed`]).
pub(crate) fn cursor_changed(shell: &mut Shell) {
    let cx = ViewContext {
        point: None,
        image: shell.layout.image,
        guest: shell.window.mode(),
        window_is_key: msg::get("isKeyWindow", || shell.os.ns_window().isKeyWindow()),
        cursor: shell.window.shown_cursor_at(),
    };
    shell.input.0.cursor_changed(&cx);
    apply_hold(shell);
}

/// Holds the host's pointer still, or lets it go, as the input asks
/// ([`InputState::apply_hold`]): points in the content's points, y down. The title follows a hold
/// applied, naming the release chord while a game's lock holds.
pub(crate) fn apply_hold(shell: &mut Shell) {
    let window = shell.os.ns_window().retain();
    let applied = shell.input.0.apply_hold(|point| {
        let content = msg::get("contentView", || window.contentView())?;
        let height = msg::get("bounds", || content.bounds()).size.height;
        let in_window = msg::get("convertPoint:toView:", || {
            content.convertPoint_toView(NSPoint::new(point.0, height - point.1), None)
        });
        Some(global_of(&window, in_window))
    });
    if applied {
        shell.refresh_title();
    }
}

/// Puts the host's pointer at `point`, in the content's points, y down, as AppKit's window does
/// ([`input::put_pointer`]).
pub(crate) fn put_pointer(shell: &mut Shell, point: (f64, f64)) {
    let window = shell.os.ns_window().retain();
    let Some(content) = msg::get("contentView", || window.contentView()) else {
        return;
    };
    let height = msg::get("bounds", || content.bounds()).size.height;
    let in_window = msg::get("convertPoint:toView:", || {
        content.convertPoint_toView(NSPoint::new(point.0, height - point.1), None)
    });
    input::put_pointer(global_of(&window, in_window));
    log::debug!(
        "window {:?}: the drag past another image's edge ended here: the pointer goes to {point:?}",
        shell.window.title()
    );
}

/// Whether `point` is over `shell`'s content, in its points.
fn over_content(shell: &Shell, point: (f64, f64)) -> bool {
    let Some(content) = msg::get("contentView", || shell.os.ns_window().contentView()) else {
        return false;
    };
    let size = msg::get("bounds", || content.bounds()).size;
    (0.0..size.width).contains(&point.0) && (0.0..size.height).contains(&point.1)
}

/// The application saw `event`, before AppKit dispatches it: true where one of SDL's windows'
/// input took it, and AppKit must not see it (the module doc).
pub(crate) fn takes(event: &NSEvent, mtm: MainThreadMarker) -> bool {
    let kind = msg::get("type", || event.r#type());
    match kind {
        NSEventType::KeyDown | NSEventType::KeyUp | NSEventType::FlagsChanged => key_shell(mtm)
            .is_some_and(|id| {
                shell::with_shell(id, |shell| key(shell, event, kind)).unwrap_or(false)
            }),
        NSEventType::LeftMouseDown
        | NSEventType::RightMouseDown
        | NSEventType::OtherMouseDown
        | NSEventType::LeftMouseUp
        | NSEventType::RightMouseUp
        | NSEventType::OtherMouseUp
        | NSEventType::LeftMouseDragged
        | NSEventType::RightMouseDragged
        | NSEventType::OtherMouseDragged
        | NSEventType::MouseMoved
        | NSEventType::ScrollWheel => {
            let window: Option<Retained<NSWindow>> = msg::get("window", || event.window(mtm));
            if let Some(id) = window.as_deref().and_then(shell_of) {
                shell::with_shell(id, |shell| mouse(shell, event, kind));
            }
            false
        }
        _ => false,
    }
}

/// A key event for `shell`'s window, the key window: true, as AppKit must not see it, but for
/// ⌃⌘F ([`input::toggles_full_screen`]).
fn key(shell: &mut Shell, event: &NSEvent, kind: NSEventType) -> bool {
    if shell.closed || (kind == NSEventType::KeyDown && input::toggles_full_screen(event)) {
        return false;
    }
    let cx = context(shell, event, false);
    let input = &mut shell.input.0;
    if !input.app_send_event(event, &cx) {
        match kind {
            NSEventType::KeyDown => input.key_down(event),
            NSEventType::KeyUp => input.key_up(event),
            _ => input.flags_changed(event),
        }
    }
    apply_hold(shell);
    true
}

/// A mouse or scroll event in `shell`'s window (the module doc).
fn mouse(shell: &mut Shell, event: &NSEvent, kind: NSEventType) {
    if shell.closed {
        return;
    }
    let cx = context(shell, event, true);
    let over = cx.point.filter(|&point| over_content(shell, point));
    let input = &mut shell.input.0;
    match kind {
        NSEventType::LeftMouseDown | NSEventType::RightMouseDown | NSEventType::OtherMouseDown
            if over.is_some() =>
        {
            input.mouse_down(event, &cx);
        }
        NSEventType::LeftMouseUp | NSEventType::RightMouseUp | NSEventType::OtherMouseUp => {
            input.mouse_up(event, &cx);
        }
        NSEventType::LeftMouseDragged
        | NSEventType::RightMouseDragged
        | NSEventType::OtherMouseDragged
            if cx.window_is_key =>
        {
            input.mouse_moved(event, &cx);
        }
        NSEventType::MouseMoved if cx.window_is_key && over.is_some() => {
            input.mouse_moved(event, &cx);
        }
        NSEventType::ScrollWheel => input.scroll_wheel(event, &cx),
        _ => return,
    }
    apply_hold(shell);
    if let Some(point) = over
        && cx.window_is_key
    {
        shell.pointer_over(point);
    }
}

/// Quit: every window lets its input go, and one question, over the key window or else the first
/// opened, asks for them all whether to turn the VM off (`crate::sdl::shell::quit_asked`).
pub(crate) fn quit_requested(mtm: MainThreadMarker) {
    let key = key_shell(mtm);
    let mut ids = shell::each_open(|s| (!s.closed).then(|| s.window.id()));
    ids.sort_by_key(|&id| Some(id) != key);
    shell::quit_asked(&ids);
}
