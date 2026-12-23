//! What the windows tell the host on stderr, each line in one write (docs/api.md, "The window's
//! lines"), so that what starts the VM can say whether a window shows its screen (reims-ctl's
//! start reads them from QEMU's log):
//! - [`SHOWN`], once a window, at its first frame presented (`crate::present`): the window
//!   shows. On Wayland it is mapped only from then on, so a window not told so never appeared;
//! - [`NONE`], once a window, where it draws no more and presented no frame: its swapchain was
//!   not made, or ended again and again, or its GPU's device was lost: the window stays empty;
//!   or where its opening has not returned within [`OPEN_WAIT`] (`crate::native`'s opening
//!   watch): the window system has not shown it yet, which it does once a screen is on, or, with
//!   a screen on, may not do for this GPU's window ([`NOT_OPENED`]); or where SDL could not make
//!   it ([`UNMADE`]), with SDL's error, as its opening returns, and no line later that it has not
//!   opened;
//! - [`NONE`], once a process, where no window opens at all because the GPU presents to no
//!   window system of the host's session, or the session has none (`crate::winsys`), or SDL's
//!   video did not start, with SDL's error, or, later, where the Wayland compositor ended under the
//!   windows (`crate::native`'s UI thread). No opening is under way
//!   then, so no window's line says later that its opening has not returned.
//!
//! - [`STOPPED`], once a window, where it showed frames and draws no more: its GPU's device was lost,
//!   or its swapchain ended again and again. The window keeps its last frame, and the VM runs on.
//!
//! A no-window line ends with the reason, in words for the person at the host, and, where the window system
//! named the GPU the host's desktop is drawn on ([`desktop_is_on`]: on Linux under Wayland, the
//! compositor's), with [`DESKTOP`] and that GPU's DRM node, `<major>:<minor>`, which what starts
//! the VM can name the GPU by: one that can show a window there.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// How a window's line that it shows starts: `reims-vgpu: window shown: display <n>`.
pub(crate) const SHOWN: &str = "reims-vgpu: window shown: ";

/// How a line that a window shows nothing starts: `reims-vgpu: no window: <why>`.
pub(crate) const NONE: &str = "reims-vgpu: no window: ";

/// How a window's line starts that it draws no more after its first frame:
/// `reims-vgpu: window stopped: display <n>: <why>`.
pub(crate) const STOPPED: &str = "reims-vgpu: window stopped: ";

/// How a no-window line names the GPU the desktop is drawn on, before its DRM node's
/// `<major>:<minor>`: `...; the desktop is drawn on DRM node 226:128`.
pub(crate) const DESKTOP: &str = "; the desktop is drawn on DRM node ";

/// What a window's line says where its opening has not returned within [`OPEN_WAIT`], after the
/// display: both readings, since the library does not ask whether a screen is on. KWin shows no X
/// window while every screen is off, and SDL's opening returns once one comes on
/// (docs/lessons.md), so a blanked screen is told so as well as a GPU the window system does not
/// show.
#[cfg_attr(
    all(not(any(target_os = "linux", target_os = "windows")), not(test)),
    expect(dead_code, reason = "only SDL's windows are opened on the UI thread")
)]
pub(crate) const NOT_OPENED: &str = concat!(
    "'s window has not opened yet: it opens once a screen is on; ",
    "if a screen is on and it does not, this GPU may not show a window on this desktop"
);

/// What a window's line says where SDL could not make the window, after the display and before
/// SDL's error.
#[cfg_attr(
    all(not(any(target_os = "linux", target_os = "windows")), not(test)),
    expect(dead_code, reason = "only SDL's windows are opened on the UI thread")
)]
pub(crate) const UNMADE: &str = "'s window could not open: SDL could not make it: ";

/// How long a window's opening may take before the host is told the window has not opened: SDL's
/// opening waits, with no bound of its own, for the window system to show the window (on X11, for
/// the window manager to map it).
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows")),
    expect(dead_code, reason = "only SDL's windows are opened on the UI thread")
)]
pub(crate) const OPEN_WAIT: Duration = Duration::from_secs(10);

/// The GPU the desktop is drawn on, as the window system named it ([`desktop_is_on`]).
static DESKTOP_NODE: OnceLock<(u32, u32)> = OnceLock::new();

/// The host was told that no window opens at all ([`none`]).
static NONE_TOLD: AtomicBool = AtomicBool::new(false);

/// The window system named the GPU the host's desktop is drawn on: DRM node `node`, its major and
/// minor numbers. The first naming is kept: the session's compositor stays on its GPU.
pub(crate) fn desktop_is_on(node: (u32, u32)) {
    let _ = DESKTOP_NODE.set(node);
}

/// Display `display`'s window presented its first frame.
pub(crate) fn shown(display: u64) {
    write(&shown_line(display));
}

/// Display `display`'s window stays empty, for `why`.
pub(crate) fn empty(display: u64, why: &str) {
    write(&empty_line(display, why, DESKTOP_NODE.get().copied()));
}

/// Display `display`'s window, which showed frames, draws no more, for `why`.
pub(crate) fn stopped(display: u64, why: &str) {
    write(&stopped_line(display, why));
}

/// Display `display`'s window has not opened within [`OPEN_WAIT`]: the host is told so, and
/// true; false, and nothing written, where the host was told already that no window opens at all
/// ([`none`]), as no opening is under way then.
#[cfg_attr(
    all(not(any(target_os = "linux", target_os = "windows")), not(test)),
    expect(dead_code, reason = "only SDL's windows are opened on the UI thread")
)]
pub(crate) fn not_opened(display: u64) -> bool {
    if NONE_TOLD.load(Ordering::Acquire) {
        return false;
    }
    write(&not_opened_line(display, DESKTOP_NODE.get().copied()));
    true
}

/// Display `display`'s window could not open: SDL could not make it, for `why`, SDL's error.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows")),
    expect(dead_code, reason = "only SDL's windows are opened on the UI thread")
)]
pub(crate) fn unmade(display: u64, why: &str) {
    write(&unmade_line(display, why, DESKTOP_NODE.get().copied()));
}

/// No window opens, for `why`.
#[cfg_attr(
    all(not(any(target_os = "linux", target_os = "windows")), not(test)),
    expect(dead_code, reason = "only SDL's UI thread chooses a window system")
)]
pub(crate) fn none(why: &str) {
    NONE_TOLD.store(true, Ordering::Release);
    write(&none_line(why, DESKTOP_NODE.get().copied()));
}

/// [`shown`]'s line.
fn shown_line(display: u64) -> String {
    format!("{SHOWN}display {display}\n")
}

/// [`empty`]'s line, naming `desktop` where it is known.
fn empty_line(display: u64, why: &str, desktop: Option<(u32, u32)>) -> String {
    none_line(
        &format!("display {display}'s window stays empty: {why}"),
        desktop,
    )
}

/// [`stopped`]'s line.
fn stopped_line(display: u64, why: &str) -> String {
    format!("{STOPPED}display {display}: {why}; it keeps its last frame, and the VM runs on\n")
}

/// [`not_opened`]'s line, naming `desktop` where it is known.
#[cfg_attr(
    all(not(any(target_os = "linux", target_os = "windows")), not(test)),
    expect(dead_code, reason = "only SDL's windows are opened on the UI thread")
)]
fn not_opened_line(display: u64, desktop: Option<(u32, u32)>) -> String {
    none_line(&format!("display {display}{NOT_OPENED}"), desktop)
}

/// [`unmade`]'s line, naming `desktop` where it is known.
#[cfg_attr(
    all(not(any(target_os = "linux", target_os = "windows")), not(test)),
    expect(dead_code, reason = "only SDL's windows are opened on the UI thread")
)]
fn unmade_line(display: u64, why: &str, desktop: Option<(u32, u32)>) -> String {
    none_line(&format!("display {display}{UNMADE}{why}"), desktop)
}

/// [`none`]'s line, naming `desktop` where it is known.
fn none_line(why: &str, desktop: Option<(u32, u32)>) -> String {
    match desktop {
        Some((major, minor)) => format!("{NONE}{why}{DESKTOP}{major}:{minor}\n"),
        None => format!("{NONE}{why}\n"),
    }
}

/// Writes `line` on stderr after its time, in one write, so it never interleaves with another
/// thread's (`reims_vgpu_vulkan::core::logging::write_stderr`).
fn write(line: &str) {
    reims_vgpu_vulkan::core::logging::write_stderr(line);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lines are whole lines, starting as docs/api.md and reims-ctl's start read them, the
    /// display and the reason after
    #[test]
    fn the_window_s_lines_start_as_the_host_reads_them() {
        assert_eq!(shown_line(0), "reims-vgpu: window shown: display 0\n");
        assert_eq!(
            empty_line(1, "the GPU makes no swapchain for it", None),
            "reims-vgpu: no window: display 1's window stays empty: the GPU makes no swapchain \
             for it\n"
        );
        assert_eq!(none_line("why", None), "reims-vgpu: no window: why\n");
        assert_eq!(
            stopped_line(0, "its GPU's device is lost"),
            "reims-vgpu: window stopped: display 0: its GPU's device is lost; it keeps its last \
             frame, and the VM runs on\n"
        );
        assert_eq!(
            unmade_line(1, "Failed to load Vulkan", None),
            "reims-vgpu: no window: display 1's window could not open: SDL could not make it: \
             Failed to load Vulkan\n"
        );
    }

    /// Where the window system named the GPU the desktop is drawn on, every no-window line ends
    /// with its DRM node, as reims-ctl reads it to name that GPU; a window whose opening has not
    /// returned in time says so
    #[test]
    fn a_no_window_line_names_the_desktop_s_gpu_where_it_is_known() {
        let intel = Some((226, 128));
        assert_eq!(
            none_line("this GPU cannot show a window on this desktop", intel),
            "reims-vgpu: no window: this GPU cannot show a window on this desktop; the desktop \
             is drawn on DRM node 226:128\n"
        );
        assert_eq!(
            empty_line(0, "the GPU makes no swapchain for it", intel),
            "reims-vgpu: no window: display 0's window stays empty: the GPU makes no swapchain \
             for it; the desktop is drawn on DRM node 226:128\n"
        );
        assert_eq!(
            not_opened_line(0, intel),
            "reims-vgpu: no window: display 0's window has not opened yet: it opens once a screen \
             is on; if a screen is on and it does not, this GPU may not show a window on this \
             desktop; the desktop is drawn on DRM node 226:128\n"
        );
        assert_eq!(
            not_opened_line(2, None),
            "reims-vgpu: no window: display 2's window has not opened yet: it opens once a screen \
             is on; if a screen is on and it does not, this GPU may not show a window on this \
             desktop\n"
        );
    }

    /// Where the host was told that no window opens at all, no opening is under way: a window
    /// whose opening has not returned in time tells nothing more, and the render thread does not
    /// warn of it (`native::sdl_thread::render`). Under nextest, in a process of its own, as what
    /// the host was told is the process's
    #[test]
    fn a_window_is_not_told_late_where_no_window_opens_at_all() {
        none("there is no desktop here to show a window on");
        assert!(!not_opened(0), "no opening is under way");
    }
}
