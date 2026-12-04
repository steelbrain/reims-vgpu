//! Which window system a window opens through on Linux ([`choose`]): SDL's own pick where the GPU
//! it presents from presents to the Wayland compositor, X11 where it presents to the X server
//! alone, and none where it presents to neither.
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
//! | presents | not asked | SDL's own pick ([`Choice::Sdls`]): Wayland, or XWayland where the compositor has no fifo-v1 |
//! | does not, or no compositor | presents | X11 |
//! | does not | does not, or no X server | none: no window opens ([`Choice::Neither`]) |
//! | no compositor | does not | none |
//! | no compositor | no X server | SDL's own pick ([`Choice::Sdls`]), which finds none and opens no window (logged) |
//!
//! Where the GPU presents to the compositor, nothing is named and SDL picks as it does on its own:
//! Wayland, or XWayland where the compositor has no fifo-v1 (`native/sdl_thread/sdl.rs`'s module
//! doc), so a route that shows a window today stays as it is. A window system is named only
//! where SDL's own pick could not show one: X11 where the GPU does not present to the compositor.
//! Where the sink has no GPU to ask, SDL picks as it does on its own. SDL's own variable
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
    /// The X server's answer, through Xlib: `None` too where it was not asked, as the GPU
    /// presents to the compositor.
    pub x11: Option<bool>,
}

/// The window system the windows open through ([`choose`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    /// SDL's own pick: the GPU presents to the Wayland compositor, the session has no window
    /// system to ask about, or the GPU cannot be asked.
    Sdls,
    /// The X server's, named to SDL: XWayland's under a Wayland compositor.
    X11,
    /// None: the GPU presents to no window system the session has, and no window opens.
    Neither,
}

impl Choice {
    /// The SDL video driver the choice names, as `SDL_HINT_VIDEO_DRIVER` takes it; `None` where
    /// SDL picks, or no window opens.
    pub fn driver(self) -> Option<&'static CStr> {
        match self {
            Choice::X11 => Some(c"x11"),
            Choice::Sdls | Choice::Neither => None,
        }
    }
}

/// The window system the windows open through, from the GPU's `answers` (the module doc's table);
/// SDL's own pick where there are none.
pub fn choose(answers: Option<Answers>) -> Choice {
    let Some(Answers { wayland, x11 }) = answers else {
        return Choice::Sdls;
    };
    match (wayland, x11) {
        (Some(true), _) => Choice::Sdls,
        (_, Some(true)) => Choice::X11,
        (None, None) => Choice::Sdls,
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

    /// The answers' pairs.
    fn answers(wayland: Option<bool>, x11: Option<bool>) -> Option<Answers> {
        Some(Answers { wayland, x11 })
    }

    /// The window opens through a window system its GPU presents to: SDL's own pick where it
    /// presents to the compositor (a route that shows a window today is not moved), X11 named
    /// where it presents to the X server alone, none where it presents to neither. Each of the
    /// four answer pairs, then the session's window systems missing; the X server is asked only
    /// where the GPU does not present to the compositor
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
        assert_eq!(
            choose(answers(None, None)),
            Choice::Sdls,
            "neither: SDL finds none and opens no window"
        );
        assert_eq!(choose(None), Choice::Sdls, "no GPU to ask");

        assert!(!asks_x11(yes), "the compositor is presented to");
        assert!(asks_x11(no) && asks_x11(None));

        assert_eq!(Choice::X11.driver(), Some(c"x11"));
        assert_eq!(Choice::Sdls.driver(), None);
        assert_eq!(Choice::Neither.driver(), None);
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
