//! What the windows tell the host on stderr, each line in one write (docs/api.md, "The window's
//! lines"), so that what starts the VM can say whether a window shows its screen (reims-ctl's
//! start reads them from QEMU's log):
//! - [`SHOWN`], once a window, at its first frame presented (`crate::present`): the window
//!   shows. On Wayland it is mapped only from then on, so a window not told so never appeared;
//! - [`NONE`], once a window, where it draws no more and presented no frame: its swapchain was
//!   not made, or ended again and again, or its GPU's device was lost: the window stays empty;
//! - [`NONE`], once a process, where no window opens at all because the GPU presents to no
//!   window system of the host's session (`crate::winsys`).
//!
//! A line ends with the reason, in words for the person at the host.

use std::io::Write as _;

/// How a window's line that it shows starts: `reims-vgpu: window shown: display <n>`.
pub(crate) const SHOWN: &str = "reims-vgpu: window shown: ";

/// How a line that a window shows nothing starts: `reims-vgpu: no window: <why>`.
pub(crate) const NONE: &str = "reims-vgpu: no window: ";

/// Display `display`'s window presented its first frame.
pub(crate) fn shown(display: u64) {
    write(&shown_line(display));
}

/// Display `display`'s window stays empty, for `why`.
pub(crate) fn empty(display: u64, why: &str) {
    write(&empty_line(display, why));
}

/// No window opens, for `why`.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows")),
    expect(dead_code, reason = "only SDL's UI thread chooses a window system")
)]
pub(crate) fn none(why: &str) {
    write(&none_line(why));
}

/// [`shown`]'s line.
fn shown_line(display: u64) -> String {
    format!("{SHOWN}display {display}\n")
}

/// [`empty`]'s line.
fn empty_line(display: u64, why: &str) -> String {
    none_line(&format!("display {display}'s window stays empty: {why}"))
}

/// [`none`]'s line.
fn none_line(why: &str) -> String {
    format!("{NONE}{why}\n")
}

/// Writes `line` on stderr in one write, so it never interleaves with another thread's.
fn write(line: &str) {
    let _ = std::io::stderr().write_all(line.as_bytes());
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
            empty_line(1, "the GPU makes no swapchain for it"),
            "reims-vgpu: no window: display 1's window stays empty: the GPU makes no swapchain \
             for it\n"
        );
        assert_eq!(none_line("why"), "reims-vgpu: no window: why\n");
    }
}
