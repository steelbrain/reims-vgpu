//! What a display window's frames go to the screen through ([`WindowFrames`]): the swapchain of the
//! window's Vulkan surface (`super::swapchain`), or on Windows, where the GPU's driver copies that
//! swapchain's presents and its screen refreshes at 60 Hz or less, Direct3D's
//! (`super::direct_window`, `super::screen_rate`). A presenter draws through either alike: it takes
//! a texture, records into it, waits until it may be drawn into, commits, and presents.

use super::RtObj;
use super::command::RtCommandBuffer;
#[cfg(windows)]
use super::direct_window::DirectWindow;
use super::swapchain::{Made, RtSwapchain, Shown};
use super::texture::RtTexture;
use crate::swapchain::{Acquired, Early, Frame, Present};

/// A window's frames (the module doc), on the window's render thread.
#[derive(Debug)]
pub enum WindowFrames {
    /// Through the swapchain of the window's Vulkan surface.
    Swapchain(Box<RtSwapchain>),
    /// Through Direct3D's.
    #[cfg(windows)]
    Direct(Box<DirectWindow>),
}

impl WindowFrames {
    /// Whether the window's frames go through its swapchain, whose draws and presents are the
    /// platform's queue's: Direct3D's have the render thread wait for each draw's end.
    pub fn through_swapchain(&self) -> bool {
        match self {
            WindowFrames::Swapchain(_) => true,
            #[cfg(windows)]
            WindowFrames::Direct(_) => false,
        }
    }

    /// Whether the window's frames go another way by now than this one: the presenter ends, and
    /// the next is made over that one. `direct` says whether they go through Direct3D
    /// (`super::screen_rate::ScreenRate::through_direct3d`): they do once the driver was asked and
    /// copies (`super::direct_window::asks`), and until the window is on a screen faster than
    /// 60 Hz. Where Direct3D failed (`super::direct_window::give_up`), its frames end by
    /// themselves at the next draw.
    #[cfg(windows)]
    pub fn outdated(&self, direct: bool) -> bool {
        use super::direct_window::{Route, route};
        match self {
            WindowFrames::Swapchain(_) => direct,
            WindowFrames::Direct(_) => !direct && route() == Route::Direct,
        }
    }

    /// Whether frames given to it are still to be shown, and whether the window must draw another
    /// at once, as one of them did not show (`DirectWindow::look`): through Vulkan's swapchain
    /// neither, as its present says it.
    pub fn look(&self) -> (bool, bool) {
        match self {
            WindowFrames::Swapchain(_) => (false, false),
            #[cfg(windows)]
            WindowFrames::Direct(frames) => frames.look(),
        }
    }

    /// The window's screen refreshes every `refresh` nanoseconds ([`RtSwapchain::set_refresh`],
    /// `DirectWindow::set_refresh`).
    pub fn set_refresh(&mut self, refresh: u64) {
        match self {
            WindowFrames::Swapchain(frames) => frames.set_refresh(refresh),
            #[cfg(windows)]
            WindowFrames::Direct(frames) => frames.set_refresh(refresh),
        }
    }

    /// A texture for the next frame of `size` pixels ([`RtSwapchain::acquire_deferred`],
    /// `DirectWindow::acquire_deferred`).
    pub fn acquire_deferred(&mut self, size: (u64, u64)) -> Acquired<Early> {
        match self {
            WindowFrames::Swapchain(frames) => frames.acquire_deferred(size),
            #[cfg(windows)]
            WindowFrames::Direct(frames) => frames.acquire_deferred(size),
        }
    }

    /// Whether an encode of `encode` nanoseconds begun during the wait for `early`'s texture ends
    /// the frame sooner ([`RtSwapchain::behind`]): never through Direct3D, whose texture is there
    /// once taken.
    #[must_use]
    pub fn behind(&self, early: &Early, encode: u64) -> bool {
        match self {
            WindowFrames::Swapchain(frames) => frames.behind(early, encode),
            #[cfg(windows)]
            WindowFrames::Direct(_) => false,
        }
    }

    /// Waits a little for `early`'s texture ([`RtSwapchain::there_soon`]).
    pub fn there_soon(&mut self, early: &Early) -> bool {
        match self {
            WindowFrames::Swapchain(frames) => frames.there_soon(early),
            #[cfg(windows)]
            WindowFrames::Direct(_) => true,
        }
    }

    /// Waits until `early`'s texture may be drawn into ([`RtSwapchain::wait_ready`]).
    pub fn wait_ready(&mut self, early: Early) -> Acquired {
        match self {
            WindowFrames::Swapchain(frames) => frames.wait_ready(early),
            #[cfg(windows)]
            WindowFrames::Direct(frames) => frames.wait_ready(&early),
        }
    }

    /// `early`'s texture, to record into alone ([`RtSwapchain::early_texture`]).
    pub fn early_texture(&self, early: &Early) -> Option<&RtObj<RtTexture>> {
        match self {
            WindowFrames::Swapchain(frames) => frames.early_texture(early),
            #[cfg(windows)]
            WindowFrames::Direct(frames) => frames.texture(),
        }
    }

    /// `frame`'s texture ([`RtSwapchain::texture`]).
    pub fn texture(&self, frame: Frame) -> Option<&RtObj<RtTexture>> {
        match self {
            WindowFrames::Swapchain(frames) => frames.texture(frame),
            #[cfg(windows)]
            WindowFrames::Direct(frames) => frames.texture(),
        }
    }

    /// Has `command_buffer` hand `frame` over once it has run ([`RtSwapchain::encode_ready`]);
    /// through Direct3D it has nothing to encode, as the present waits for its end.
    #[must_use]
    pub fn encode_ready(&self, frame: Frame, command_buffer: &RtCommandBuffer) -> bool {
        match self {
            WindowFrames::Swapchain(frames) => frames.encode_ready(frame, command_buffer),
            #[cfg(windows)]
            WindowFrames::Direct(_) => true,
        }
    }

    /// The last present the window system took ([`RtSwapchain::last_present`]); `None` through
    /// Direct3D, where a present's call is the whole of [`WindowFrames::present`], and a frame drawn
    /// ahead of its turn is presented by another thread.
    pub fn last_present(&self) -> Option<Made> {
        match self {
            WindowFrames::Swapchain(frames) => Some(frames.last_present()),
            #[cfg(windows)]
            WindowFrames::Direct(_) => None,
        }
    }

    /// What is known of present `number`'s showing ([`RtSwapchain::shown`]).
    pub fn shown(&self, number: u64) -> Shown {
        match self {
            WindowFrames::Swapchain(frames) => frames.shown(number),
            #[cfg(windows)]
            WindowFrames::Direct(_) => Shown::Untold,
        }
    }

    /// The name of how the frames are presented, and whether the screen shows the newest alone.
    pub fn mode(&self) -> (&'static str, bool) {
        match self {
            WindowFrames::Swapchain(frames) => frames.mode(),
            #[cfg(windows)]
            WindowFrames::Direct(_) => ("Direct3D", false),
        }
    }

    /// Presents `frame`, which `command_buffer` drew ([`RtSwapchain::present`],
    /// `DirectWindow::present`), `before` called right before the swapchain's present, on this
    /// thread ([`RtSwapchain::present_after`]); not through Direct3D.
    pub fn present(
        &mut self,
        frame: Frame,
        command_buffer: &RtCommandBuffer,
        before: &mut dyn FnMut(),
    ) -> Present {
        match self {
            WindowFrames::Swapchain(frames) => frames.present_after(frame, command_buffer, before),
            #[cfg(windows)]
            WindowFrames::Direct(frames) => frames.present(command_buffer),
        }
    }
}
