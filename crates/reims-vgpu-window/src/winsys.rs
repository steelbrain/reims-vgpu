//! Which window system a window opens through on Linux ([`choose`]): Wayland where the GPU it
//! presents from presents to the Wayland compositor, X11 where it presents to the X server alone, and none where it presents to neither, or the session has neither.
//!
//! A host's session can have two window systems: a Wayland compositor and an X server, which
//! under a Wayland compositor is its XWayland. A GPU's Vulkan driver need not present to both: a
//! laptop's discrete GPU beside the integrated GPU its compositor runs on can present to X11 and
//! not to Wayland (an RTX 4060 Laptop GPU under KWin, NVIDIA 620.70.06 and 620.73.04, a user's
//! reports: its Wayland surface was not presented to, while its XCB and Xlib surfaces were). A
//! window opened through a window system its GPU does not present to gets no swapchain, and on
//! Wayland, which maps a window only once a frame is presented to it, never appears, its entry in
//! the task bar alone showing it. So once, before SDL's video starts, the GPU of the first
//! window's sink is asked whether it presents to a window of each of the session's window
//! systems ([`FrameSink::presents_to`](crate::FrameSink::presents_to)): a window made for the
//! question and never shown, over a connection of the asker's own to each, both destroyed after
//! it (`native/linux/winsys.rs`), of which the sink makes a Vulkan surface and asks what its
//! swapchain asks of a window's surface. Vulkan's per-platform question, which names no window,
//! is not asked: that GPU answered it yes for Wayland, and its window stayed empty. The Wayland
//! compositor is asked first, and the X server only where the GPU does not present to the
//! compositor's window, as an X server under a Wayland compositor can be started by the
//! connection (XWayland on demand). SDL then picks, or is named the window system to open through:
//!
//! | Wayland | X11 | the windows open through |
//! |---|---|---|
//! | presents, showing the newest frame, and draws title bars | not asked | Wayland ([`Choice::Wayland`]) |
//! | presents otherwise | not asked | SDL's own pick ([`Choice::Sdls`]): Wayland, or XWayland where the compositor has no fifo-v1 |
//! | does not, or no compositor | presents | X11 |
//! | does not | does not, or no X server | none: no window opens ([`Choice::Neither`]) |
//! | no compositor | does not | none |
//! | no compositor | no X server | none: no window opens ([`Choice::NoWindowSystem`]) |
//!
//! With neither a Wayland compositor nor an X server, SDL's own pick is a driver of no window
//! system: SDL 3.4.22 built where pkg-config finds `libdrm`, `gbm` and EGL has its KMS/DRM driver,
//! `kmsdrm` (its `cmake/sdlchecks.cmake`), which opens a window there. That window stays empty, as the runtime's Vulkan
//! instance has no `VK_KHR_display` to make its surface with, and while it is open SDL looks for
//! events every millisecond: `SDL_WaitEventTimeout` waits in the driver only where the driver has
//! a `WaitEventTimeout` (in 3.4.22, Wayland's, X11's, Cocoa's and Windows'; not `kmsdrm`'s) and a
//! window is open, and otherwise pumps the events and sleeps 1 ms in turn
//! (`src/events/SDL_events.c`, `SDL_WaitEventTimeoutNS` and `EVENT_POLL_INTERVAL_NS`). Measured on
//! a host with no session, under `-display none` and no `REIMS_VGPU_WINDOW`: SDL took `kmsdrm`, the
//! window stayed empty, and the UI thread woke about 990 times a second for the VM's life
//! (potluck job 99750). So no window opens there, and SDL's video does not start.
//!
//! **Where the compositor has no fifo-v1** (sway 1.10 among them), SDL 3.4.22 left to itself
//! opens through XWayland, for a program's "GPU-bound performance and frame-pacing", whose
//! swapchain could wait for the compositor there (read from its code, `Wayland_IsPreferred`). A
//! touchpad's gestures don't reach a window through XWayland, a scale is drawn by the compositor,
//! and its shortcuts may stay its own. The reason holds for frames shown in turn alone: a FIFO
//! present may then wait for a frame callback, which a window that is not shown never gets, with
//! the guest's work behind it on the queue. With MAILBOX or FIFO_LATEST_READY the newest frame
//! replaces the one before it and nothing waits (`reims_vgpu_vulkan::swapchain`, "Present mode"),
//! so there Wayland is named, X11 after it for a Wayland that SDL can't start. With FIFO alone
//! nothing is named, and SDL picks as it does on its own. So it is where the compositor lists no
//! xdg-decoration, as GNOME's: it draws no title bar on a Wayland window, which then has the one
//! libdecor draws, or none where the host has no libdecor, while on an XWayland window it does.
//! Mesa's drivers offer MAILBOX for every Wayland window, and NVIDIA's both modes. Sway tells no
//! window that it is not shown, so ours goes on presenting there: **measured** on sway 1.10,
//! headless, with MAILBOX (an RX 7900 XTX), a macOS 15.8.5 guest drew 60 frames a second through a
//! minute on another workspace, with 36 ms at most between two, and the picture was live within 0.3
//! s of the way back.
//!
//! Where the sink has no GPU to ask, SDL picks as it does on its own too. SDL's own variable
//! `SDL_VIDEO_DRIVER` still names its driver over the choice, as a hint set by the library yields
//! to the environment. On Windows there is one window system, and the choice is SDL's.

use std::ffi::CStr;

/// What the GPU a window presents from answered for each window system of the host's session:
/// whether its queue family presents to a window of it, `None` where the session has none to
/// connect to (no Wayland compositor, no X server).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Answers {
    /// The Wayland compositor's answer.
    pub wayland: Option<bool>,
    /// Whether the GPU presents to the compositor's window with the newest frame
    /// ([`PresentsTo::newest`](crate::PresentsTo::newest)).
    pub newest: bool,
    /// Whether the compositor draws its windows' title bars (it lists xdg-decoration).
    pub title_bars: bool,
    /// The X server's answer, through Xlib: `None` too where it was not asked, as the GPU
    /// presents to the compositor.
    pub x11: Option<bool>,
}

/// The window system the windows opened through ([`opened`]).
static OPENED: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// The windows open through SDL's `driver`.
#[cfg_attr(
    target_os = "macos",
    expect(dead_code, reason = "SDL's windows tell it")
)]
pub(crate) fn opens(driver: &str) {
    let _ = OPENED.set(match driver {
        "wayland" => "Wayland",
        "x11" => "X11",
        "windows" => "Windows",
        _ => "another of SDL's drivers",
    });
}

/// The name of the window system the process's windows opened through, for a diagnostic's line;
/// `None` before the first opens.
pub fn opened() -> Option<&'static str> {
    if cfg!(target_os = "macos") {
        return Some("macOS");
    }
    OPENED.get().copied()
}

/// The window system the windows open through ([`choose`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    /// SDL's own pick: the GPU presents to the Wayland compositor, but each frame in turn alone or
    /// with no title bar of the compositor's, or cannot be asked.
    Sdls,
    /// The Wayland compositor's, named to SDL whether it has fifo-v1 or not, and the X server's
    /// where SDL can't open the compositor's (the module doc).
    Wayland,
    /// The X server's, named to SDL: XWayland's under a Wayland compositor.
    X11,
    /// None: the GPU presents to no window system the session has, and no window opens.
    Neither,
    /// None: the session has neither a Wayland compositor nor an X server, and no window opens
    /// (the module doc).
    NoWindowSystem,
}

impl Choice {
    /// The SDL video drivers the choice names, tried in order, as `SDL_HINT_VIDEO_DRIVER` takes them;
    /// `None` where SDL picks, or no window opens.
    pub fn driver(self) -> Option<&'static CStr> {
        match self {
            Choice::Wayland => Some(c"wayland,x11"),
            Choice::X11 => Some(c"x11"),
            Choice::Sdls | Choice::Neither | Choice::NoWindowSystem => None,
        }
    }
}

/// The window system the windows open through, from the GPU's `answers` (the module doc's table);
/// SDL's own pick where there are none, as the GPU could not be asked.
pub fn choose(answers: Option<Answers>) -> Choice {
    let Some(Answers {
        wayland,
        newest,
        title_bars,
        x11,
    }) = answers
    else {
        return Choice::Sdls;
    };
    match (wayland, x11) {
        (Some(true), _) if newest && title_bars => Choice::Wayland,
        (Some(true), _) => Choice::Sdls,
        (_, Some(true)) => Choice::X11,
        (None, None) => Choice::NoWindowSystem,
        _ => Choice::Neither,
    }
}

/// Whether the X server is asked about, after the compositor's `wayland` answer: where the GPU
/// does not present to the compositor, or there is none.
pub fn asks_x11(wayland: Option<bool>) -> bool {
    wayland != Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The answers' pairs, each of the compositor's frames shown in turn.
    fn answers(wayland: Option<bool>, x11: Option<bool>) -> Option<Answers> {
        let newest = false;
        Some(Answers {
            wayland,
            newest,
            title_bars: true,
            x11,
        })
    }

    /// A user's report: a laptop on sway 1.10, which has no fifo-v1, so SDL opened the window
    /// through XWayland and none of the touchpad's gestures reached the guest. Where the GPU shows
    /// the compositor's window the newest frame, no present waits for the compositor, and Wayland is
    /// named, with X11 for where SDL can't open it; where it shows each frame in turn, or the
    /// compositor draws no title bar, which it does on XWayland's windows, SDL picks
    #[test]
    fn a_compositor_without_fifo_v1_gets_the_window_where_no_present_waits_for_it() {
        let of = |newest, wayland, x11| {
            choose(Some(Answers {
                wayland,
                newest,
                title_bars: true,
                x11,
            }))
        };
        assert_eq!(of(true, Some(true), None), Choice::Wayland);
        assert_eq!(Choice::Wayland.driver(), Some(c"wayland,x11"));
        assert_eq!(of(false, Some(true), None), Choice::Sdls);
        let no_title_bars = Answers {
            wayland: Some(true),
            newest: true,
            title_bars: false,
            x11: None,
        };
        assert_eq!(choose(Some(no_title_bars)), Choice::Sdls);
        assert_eq!(of(true, Some(false), Some(true)), Choice::X11);
        assert_eq!(of(true, None, Some(true)), Choice::X11);
    }

    /// The window opens through a window system its GPU presents to: SDL's own pick where it
    /// presents to the compositor each frame in turn, X11 named
    /// where it presents to the X server alone, none where it presents to neither. Each of the
    /// four answer pairs, then the session's window systems missing (where it has neither,
    /// `a_session_with_no_window_system_opens_no_window`); the X server is asked only where the
    /// GPU does not present to the compositor
    #[test]
    fn the_window_opens_through_a_window_system_its_gpu_presents_to() {
        let (yes, no) = (Some(true), Some(false));
        assert_eq!(choose(answers(yes, yes)), Choice::Sdls);
        assert_eq!(choose(answers(yes, no)), Choice::Sdls);
        assert_eq!(choose(answers(no, yes)), Choice::X11);
        assert_eq!(choose(answers(no, no)), Choice::Neither);

        assert_eq!(choose(answers(yes, None)), Choice::Sdls, "no X server");
        assert_eq!(choose(answers(no, None)), Choice::Neither, "no X server");
        assert_eq!(choose(answers(None, yes)), Choice::X11, "no compositor");
        assert_eq!(choose(answers(None, no)), Choice::Neither, "no compositor");
        assert_eq!(choose(None), Choice::Sdls, "no GPU to ask");

        assert!(!asks_x11(yes), "the compositor is presented to");
        assert!(asks_x11(no) && asks_x11(None));

        assert_eq!(Choice::X11.driver(), Some(c"x11"));
        assert_eq!(Choice::Sdls.driver(), None);
        assert_eq!(Choice::Neither.driver(), None);
    }

    /// A session with neither a Wayland compositor nor an X server opens no window, and names
    /// SDL no driver: SDL's own pick there, its KMS/DRM driver, opened a window that stayed empty
    /// and had the UI thread look for events every millisecond (the module doc)
    #[test]
    fn a_session_with_no_window_system_opens_no_window() {
        assert_eq!(choose(answers(None, None)), Choice::NoWindowSystem);
        assert_eq!(Choice::NoWindowSystem.driver(), None);
    }

    /// A user's report: a laptop's NVIDIA GPU beside the Intel GPU KWin composites on, whose
    /// driver presented to X11 and not to Wayland, so the window opened through Wayland and never
    /// appeared. Its window opens through X11, XWayland's under the compositor
    #[test]
    fn a_gpu_presenting_to_x11_alone_opens_its_window_through_x11() {
        let report = answers(Some(false), Some(true));
        assert_eq!(choose(report), Choice::X11);
        assert_eq!(choose(report).driver(), Some(c"x11"));
    }
}
