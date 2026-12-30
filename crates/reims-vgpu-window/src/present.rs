//! What a window's render thread presents through: the display's sink presents the frames itself,
//! over a Vulkan swapchain of the window's surface, on Linux, Windows and macOS. The sink makes a
//! [`Presenter`] over the window ([`VulkanTarget`]: SDL's window on Linux and Windows, the window's
//! `CAMetalLayer` on macOS), and the render thread has it draw each frame ([`Presenting`]).
//!
//! **The presenter's life.** At its first draw the render thread asks the sink for a presenter;
//! without one (no swapchain on this host) it never draws, and the window stays empty. Each draw
//! has the presenter draw the current frame into its next image and present it
//! ([`Presenter::draw`]): taking the image is the pacing, at the screen's own rate. Where no image
//! came in time the render thread tries again after [`RETRY`]. A presenter that can draw no more
//! ([`Drawn::Ended`]: its surface is lost, or a call of the window system's or the runtime's
//! failed; for a window that showed, [`Drawn::Refused`] too) is let go, and the next draw asks the
//! sink for a new one. A window that never showed a frame stays empty where the sink makes none, or
//! once its presenters ended more than [`RENEWALS`] times in a row.
//!
//! **A window that showed a frame is never given up** but for a lost device (below). Vulkan lets a
//! surface be lost, and a new one be refused, while the device lives, and says nothing of for how
//! long; the guest runs on with its sound and input, so a window that stood still from then on
//! would look like a guest that hangs. A sink that makes no presenter for it counts as a presenter
//! that ended, and past [`RENEWALS`] in a row one is asked for each [`LATER`], however often the
//! guest asks for draws, until a frame is presented.
//!
//! **A frame that did not show** is drawn again though the guest asks for no other: a guest whose
//! picture stands still (its login window, an idle desktop) presents nothing more, and its window
//! would stay as it was, or empty, until something else moved. So after a draw whose presenter
//! ended, or whose frame the window system did not take ([`Drawn::Unshown`]), the render thread
//! draws again on its own, after each of [`AGAIN`]'s waits in turn, until a frame is presented.
//! Past them a window that showed a frame draws again each [`LATER`], and one that never did waits
//! for the next draw asked for: its own draws leave the last presenter of [`RENEWALS`] to that one,
//! so a window whose surface fails for longer than they take still shows once it has something to
//! draw.
//!
//! **A frame the display was refused** ([`Drawn::Undrawn`]: the runtime had no memory for a pass, a
//! view or the scanout's import, or took no commit) is drawn again on its own too, for the same
//! idle guest: its present was answered at the next refresh, so it does not know. The draws are
//! after [`AGAIN`]'s waits and then each [`LATER`], for [`UNDRAWN_FOR`] from the first refusal in a
//! row, whether the window showed a frame yet or not; past it, the frame waits for the next draw
//! asked for, as a refusal that stands so long is not one that passes. The presenter is kept.
//!
//! **A lost device.** Where the GPU's driver reports the runtime's device lost, which nothing makes
//! again, the presenter can draw no more ([`Drawn::Lost`]): the render thread keeps it to the
//! window's end, asked to draw no more, so the window keeps the frame it shows, its swapchain made
//! no Vulkan call on the lost device since, and no presenter is made again: one would make a new
//! surface and swapchain on the lost device. It is still looked at ([`Presenter::look`]) while its
//! look waits on something of its own, which needs no draw: a window's direct route that waits on
//! the compositor's release of a surface it showed lets go of that surface's hold, which the
//! guest's release of its block waits for, before the window's end. The guest runs on meanwhile, and
//! its picture stands still, so the person is told, once a window that showed a frame
//! ([`Presenting::take_loss`], `crate::close`'s module doc).
//!
//! **What the host is told**, once a window, on stderr (`crate::told`): that the window shows, at
//! its first frame presented, or that it stays empty, where it draws no more before one (the sink
//! made no presenter, its presenters ended [`RENEWALS`] times in a row, or its device was lost); and,
//! once a window that showed, that it draws no more, its device lost.
//! A window whose surface the GPU does not present to, on Wayland, never appears at all: the
//! compositor maps a window only once a frame is presented to it. reims-ctl's start says its
//! window is open only on the first line.

use std::time::Duration;

use ash::vk;
use reims_vgpu_vulkan::core::platform::os::MonoTime;
pub use reims_vgpu_vulkan::swapchain::{PresentsTo, WindowSystem};

use crate::handle::{DrawnCursor, DrawnOverlay, ImagePlace};
use crate::native::now;
use crate::told;

/// How long the render thread waits before it draws again where no image came in time: about a
/// refresh at 120 Hz. Before it answers [`Drawn::Retry`] for want of an image, the presenter has
/// waited for one, up to 33 ms, and drawn as soon as the presentation engine gave one back
/// (`reims_vgpu_vulkan::swapchain`): where the engine has every image queued or shown, the draws
/// follow the screen's pace, not this one.
pub(crate) const RETRY: Duration = Duration::from_millis(8);

/// How many presenters in a row the render thread makes again at the next draw after one ends, with
/// no frame presented between: past that, a window that never showed stays empty, and one that did
/// asks for one each [`LATER`].
const RENEWALS: u32 = 3;

/// How long the render thread waits before each of the draws it makes on its own, with none asked
/// for, after a frame that did not show (the module doc): fewer than [`RENEWALS`].
const AGAIN: [Duration; 2] = [RETRY, Duration::from_millis(100)];
const _: () = assert!(AGAIN.len() < RENEWALS as usize);

/// How long a window that showed a frame waits between its draws past [`AGAIN`], and between the
/// presenters it asks for past [`RENEWALS`].
const LATER: Duration = Duration::from_secs(1);

/// How many presenters in a row end before the person is told that the window's picture stands still
/// ([`Presenting::is_gone`]): about 3 s after the first.
const GONE: u32 = RENEWALS + 3;

/// How long the render thread draws a refused frame again on its own, from the first refusal in a
/// row (the module doc, "A frame the display was refused"): 62 draws at most.
const UNDRAWN_FOR: Duration = Duration::from_secs(60);

/// What a draw did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drawn {
    /// The frame was drawn and presented.
    Presented,
    /// Nothing was drawn, as the display has nothing to show, or has ended. The image taken is kept
    /// for the next draw.
    Nothing,
    /// The display has something to show and was refused its draw or its commit: the image taken is
    /// kept for the next draw, which the render thread makes on its own for a while (the module
    /// doc, "A frame the display was refused").
    Undrawn,
    /// The frame was drawn and did not show: the window system did not take it (its swapchain out
    /// of date), or its commands ended without running. The next draw makes the swapchain again,
    /// and the render thread draws again on its own (the module doc, "A frame that did not show").
    Unshown,
    /// No image came in time: the draw is tried again.
    Retry,
    /// The window's surface has pixels and the window system has refused every swapchain over it for
    /// a while. A window that showed a frame takes it for [`Drawn::Ended`], as a new surface may
    /// get one; one that never did tries again as after [`Drawn::Retry`].
    Refused,
    /// The presenter can draw no more: the render thread asks the sink for a new one at its next
    /// draw (the module doc).
    Ended,
    /// The presenter can draw no more, its GPU device lost, which nothing makes again: the render
    /// thread keeps it to the window's end, and the window keeps the frame it shows (the module
    /// doc, "A lost device").
    Lost,
}

/// What a window's render thread presents through: the sink's, over the window's swapchain.
pub trait Presenter: Send {
    /// Draws the display's current frame into the next image of `drawable` pixels (width,
    /// height), `scale` of them a point of the window's screen, at `place` in it, clearing the
    /// rest, with `cursor` over it where the window draws the guest's cursor, and `overlay` over
    /// all of it where the window shows one (black under it where the display has nothing to
    /// draw), and presents it. Blocks only for the next image, up to a few frames.
    fn draw(
        &mut self,
        drawable: (u64, u64),
        scale: f64,
        place: ImagePlace,
        cursor: Option<&DrawnCursor>,
        overlay: Option<&DrawnOverlay>,
    ) -> Drawn;

    /// The window's next draw is its first since it was hidden, while which nothing was drawn. Told
    /// before that draw, on the render thread.
    fn hidden(&mut self) {}

    /// Looks at what the presenter waits on of its own while no frame is drawn, as a window's
    /// direct route waits on the compositor's releases (`reims-vgpu`'s `graphics/direct.rs`), and
    /// acts on what is due: when the render thread must look again, and whether the window must
    /// draw a frame of its own now. Nothing by default: the render thread then waits for a draw
    /// alone, as it did before looks.
    fn look(&mut self) -> Look {
        Look::default()
    }
}

/// What a presenter's look answers ([`Presenter::look`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Look {
    /// How long until the presenter must look again with no frame drawn; `None` where it waits
    /// on nothing of its own.
    pub wake_in: Option<Duration>,
    /// The window must draw a frame of its own now.
    pub redraw: bool,
}

/// What draws a display's current frame into a window: `reims-vgpu`'s, over the display. It holds
/// the display weakly: a window never keeps its display alive, except for a frame in flight, as
/// any frame does. It draws through a presenter of its own over the window's Vulkan surface
/// ([`FrameSink::presenter`]): of SDL's window on Linux, of the window's `CAMetalLayer` on macOS,
/// whose swapchain takes the layer's drawables and sets the layer up for them.
pub trait FrameSink: Send + Sync {
    /// A presenter over `target`, the window: one that makes the window's Vulkan surface on the
    /// sink's instance and a swapchain over it. `None` where there is none (the display has ended,
    /// or this host has no swapchain): a window that never showed a frame then stays empty, and one
    /// that did asks again. Where the sink's device is lost, a presenter that answers
    /// [`Drawn::Lost`].
    fn presenter(&self, target: &dyn VulkanTarget) -> Option<Box<dyn Presenter>>;

    /// Whether the GPU the sink presents from presents to `system`'s window, a window of a window
    /// system of the host's session made for the question, asked before any display's window
    /// opens (on Linux, which window system a window opens through: `crate::winsys`): what the
    /// sink's swapchain asks of a window's surface, asked of a surface of that window, and whether
    /// its frames there show the newest ([`PresentsTo`]). Why not where it does not; `None` where the
    /// sink has no GPU to ask.
    fn presents_to(&self, system: WindowSystem) -> Option<Result<PresentsTo, String>> {
        let _ = system;
        None
    }

    /// The window is shown again (shown, exposed or restored) or got the keyboard, on the UI
    /// thread, which must not wait here. A sink that chose how the window shows by what it could
    /// ask of the desktop then may ask again.
    fn shown_again(&self) {}

    /// The window moved, on the UI thread, which must not wait here. It may be on another screen
    /// by the window system's own say, whatever the window was told ([`FrameSink::screen_changed`]).
    fn moved(&self) {}

    /// The window is on another screen, fills one or leaves it, or the host's screens changed, the
    /// rate one runs at among it, on the UI thread, which must not wait here. A sink that chose how
    /// the window shows by its screen looks at the screen again.
    fn screen_changed(&self) {}
}

/// What makes a window's Vulkan surface, on its render thread: on Linux SDL's window, on macOS
/// the window's `CAMetalLayer`.
pub trait VulkanTarget {
    /// The window's surface, made on `instance` (whose commands `get_instance_proc_addr`, the
    /// loader's the instance was made with, looks up), which the caller owns from then on (and
    /// destroys before its instance), or `None` where none is made.
    fn create_surface(
        &self,
        get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
        instance: vk::Instance,
    ) -> Option<vk::SurfaceKHR>;

    /// The GPU the host's compositor composites the window on, as its DRM node's major and minor
    /// numbers: on Linux under Wayland the main device of the window's surface's dma-buf feedback
    /// (`native/linux/feedback.rs`). `None` where the window system does not say, as on X11,
    /// Windows and macOS: the window then presents from the runtime's own GPU.
    fn compositor_device(&self) -> Option<(u32, u32)> {
        None
    }

    /// The window's handle (`HWND`), which a composition of Direct3D's shows over
    /// (`reims_vgpu_vulkan::rt_platform::direct_window`): what is made over it is dropped before
    /// the window goes, as its Vulkan surface is. `None` where there is none.
    #[cfg(target_os = "windows")]
    fn native_window(&self) -> Option<*mut std::ffi::c_void> {
        None
    }

    /// A plane the compositor shows a buffer on over the window, with no draw of the window's own
    /// (`crate::direct`): on Linux under Wayland a subsurface of the window's surface, made at its
    /// first ready (`native/linux/plane.rs`), which the caller drops before the window goes, as it
    /// drops the window's Vulkan surface. `None` where the window system has none: X11.
    #[cfg(target_os = "linux")]
    fn direct_plane(&self) -> Option<Box<dyn crate::direct::DirectPlane>> {
        None
    }

    /// What the compositor says of the window's presents: on Linux under Wayland
    /// (`native/linux/presentation.rs`), which the caller drops before the window goes, as it drops
    /// the window's Vulkan surface. `None` where the window system says nothing of them: X11,
    /// Windows and macOS.
    fn present_times(&self) -> Option<Box<dyn PresentTimes>> {
        None
    }
}

/// What the compositor says of a present ([`PresentTimes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Screened {
    /// The picture it showed, as the ask named it.
    pub picture: u64,
    /// When it was asked for, right before the present, in nanoseconds of the compositor's
    /// presentation clock.
    pub asked: u64,
    /// When it was first on the screen, on that clock, and a refresh of the screen's then, 0 where
    /// the compositor names none; `None` where it was discarded, another frame shown in its place.
    pub shown: Option<(u64, u64)>,
}

/// Whether and when the compositor showed each of the window's presents. Used on the window's render
/// thread; no call waits.
pub trait PresentTimes: Send {
    /// Takes what the compositor said since the last take, each present's answer in the order of
    /// the asks.
    fn take(&mut self, each: &mut dyn FnMut(Screened));

    /// Whether the compositor tells of presents at all; `None` while that is not known yet.
    fn tells(&self) -> Option<bool>;

    /// Asks when the present about to be made, which shows `picture`, is on the screen: called right
    /// before it, with no other commit of the window's between. Whether it was asked.
    fn ask(&mut self, picture: u64) -> bool;

    /// Takes back the last ask, whose present was refused.
    fn take_back(&mut self);
}

/// A render thread's presenter, made of the sink at the first draw and made again after one ends
/// (the module doc).
#[derive(Default)]
pub(crate) struct Presenting {
    /// The display whose window it presents, which the host is told of (`crate::told`).
    display: u64,
    /// The presenter, once made.
    presenter: Option<Box<dyn Presenter>>,
    /// The window stays as it is: the presenter's device is lost ([`Drawn::Lost`]), or, before a
    /// first frame, the sink made no presenter or the presenters ended too many times in a row.
    ended: bool,
    /// When a window that showed asks for its next presenter, past [`RENEWALS`]: none is asked for
    /// before.
    later: Option<MonoTime>,
    /// The presenters made again since the last frame presented.
    renewals: Renewals,
    /// The draws in a row, since the last frame presented, whose frame did not show ([`AGAIN`]).
    unshown: usize,
    /// The refused draws in a row, and when the first was, since the last frame drawn.
    undrawn: Option<Undrawn>,
    /// What the host was told of the window, once ([`Told`]).
    told: Option<Told>,
    /// Its device was lost after a frame, which the person is not told of yet
    /// ([`Presenting::take_loss`]).
    loss: bool,
}

/// What the host is told of a window, once, on stderr (`crate::told`): the first of its first
/// frame presented and its staying empty, drawing no more without one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Told {
    /// It presented its first frame: it shows.
    Shown,
    /// It stays empty: it draws no more, and presented no frame.
    Empty,
}

impl Presenting {
    /// The presenting of display `display`'s window, with no presenter yet.
    pub(crate) fn new(display: u64) -> Presenting {
        Presenting {
            display,
            ..Presenting::default()
        }
    }

    /// Whether the next draw needs a presenter made first ([`Presenting::make`]): not while one is
    /// asked for only later ([`LATER`]).
    pub(crate) fn needs_presenter(&mut self) -> bool {
        if self.later.is_some_and(|at| at <= now()) {
            self.later = None;
        }
        !self.ended && self.presenter.is_none() && self.later.is_none()
    }

    /// Makes the presenter with `make`, the sink's. Where it makes none, a window that never showed
    /// a frame stays empty, and the host is told so with the GPU the desktop is drawn on where
    /// `desktop`, the window's target's, names it ([`VulkanTarget::compositor_device`],
    /// `crate::told`); one that did takes it for a presenter that ended, at the draw.
    pub(crate) fn make(
        &mut self,
        make: impl FnOnce() -> Option<Box<dyn Presenter>>,
        desktop: impl FnOnce() -> Option<(u32, u32)>,
    ) {
        self.presenter = make();
        if self.presenter.is_none() && !self.shown() {
            if let Some(node) = desktop() {
                told::desktop_is_on(node);
            }
            self.end("the GPU makes no swapchain for it");
        }
    }

    /// Whether the window presented its first frame ([`Told::Shown`]).
    pub(crate) fn shown(&self) -> bool {
        self.told == Some(Told::Shown)
    }

    /// The window stays as it is, drawing no more, for `why`: where it presented no frame, the
    /// host is told it stays empty, and where it showed, that it draws no more.
    fn end(&mut self, why: &str) {
        self.ended = true;
        if self.shown() {
            told::stopped(self.display, why);
        } else if self.told.is_none() {
            self.told = Some(Told::Empty);
            told::empty(self.display, why);
        }
    }

    /// Whether its device was lost since it showed frames, answered true once: the person is to be
    /// told (the module doc, "A lost device").
    pub(crate) fn take_loss(&mut self) -> bool {
        std::mem::take(&mut self.loss)
    }

    /// Whether a window that showed has had no surface to show the picture on for some seconds, and
    /// asks for one: its title says so (`crate::close`'s module doc).
    pub(crate) fn is_gone(&self) -> bool {
        !self.ended && self.shown() && self.renewals.0 >= GONE
    }

    /// Whether the window stays as it is: it draws no more, as the presenter's device is lost, or,
    /// before a first frame, the sink made no presenter or the presenters ended too many times in a
    /// row; or it showed, its surface is gone and the next is asked for only later ([`LATER`]).
    #[cfg_attr(
        not(target_os = "linux"),
        expect(
            dead_code,
            reason = "only Linux's window draws an overlay it must know shows"
        )
    )]
    pub(crate) fn is_still(&self) -> bool {
        self.ended || self.later.is_some()
    }

    /// The presenter's look ([`Presenter::look`]); nothing without a presenter. A presenter kept
    /// after its device was lost is still looked at, so what its look waits on goes before the
    /// window's end (the module doc, "A lost device"), and a frame it asks is not asked, as it
    /// can draw no more.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub(crate) fn look(&mut self) -> Look {
        let Some(presenter) = self.presenter.as_mut() else {
            return Look::default();
        };
        let look = presenter.look();
        Look {
            redraw: look.redraw && !self.ended,
            ..look
        }
    }

    /// Tells the presenter that the next draw is the first since the window was hidden
    /// ([`Presenter::hidden`]); nothing without a presenter.
    pub(crate) fn hidden(&mut self) {
        if let Some(presenter) = self.presenter.as_mut() {
            presenter.hidden();
        }
    }

    /// Has the presenter draw the current frame into an image of `drawable` pixels, `scale` of
    /// them a point, at `place`, with `cursor` and `overlay` over it: how long to wait before the
    /// draw is made again with none asked for ([`RETRY`] where no image came in time, [`AGAIN`]'s
    /// and then [`LATER`] where the frame did not show or was refused); `None` where the next draw
    /// is the next asked for. Without a presenter nothing is drawn: a window that showed a frame
    /// waits for the next it asks for.
    pub(crate) fn draw(
        &mut self,
        drawable: (u64, u64),
        scale: f64,
        place: ImagePlace,
        cursor: Option<&DrawnCursor>,
        overlay: Option<&DrawnOverlay>,
    ) -> Option<Duration> {
        if self.ended {
            return None;
        }
        if let Some(at) = self.later {
            return Some(at.saturating_duration_since(now()));
        }
        let shown = self.shown();
        let drawn = match self.presenter.as_mut() {
            Some(presenter) => presenter.draw(drawable, scale, place, cursor, overlay),
            None if shown => Drawn::Ended,
            None => return None,
        };
        let drawn = match drawn {
            Drawn::Refused if self.shown() => Drawn::Ended,
            Drawn::Refused => Drawn::Retry,
            drawn => drawn,
        };
        if drawn == Drawn::Presented && self.told.is_none() {
            self.told = Some(Told::Shown);
            told::shown(self.display);
        }
        if drawn == Drawn::Lost {
            // Kept to the window's end, asked no more, and no other made (the module doc, "A lost
            // device").
            self.end("its GPU's device is lost");
            self.loss = self.shown();
            return None;
        }
        if drawn == Drawn::Ended {
            self.presenter = None;
        }
        let failed = self.renewals.0;
        if !self.renewals.after(drawn) {
            if !self.shown() {
                log::warn!(
                    "the window's presenter ended {RENEWALS} times in a row: the window stays empty"
                );
                self.end("its swapchain ended again and again");
                return None;
            }
            // Written once, however long it lasts (`reims_vgpu_vulkan::core::logging`).
            log::warn!(
                "the window's surface is gone and the window system gives no other that shows: the \
                 window keeps its last frame, and asks again each second"
            );
            self.later = Some(now().saturating_add(LATER));
        } else if drawn == Drawn::Presented && failed > RENEWALS {
            log::info!("the window shows again, after {failed} presenters that ended");
        }
        self.again(drawn)
    }

    /// How long to wait before the render thread draws again on its own after `drawn`
    /// ([`Presenting::draw`]).
    fn again(&mut self, drawn: Drawn) -> Option<Duration> {
        if !matches!(drawn, Drawn::Undrawn | Drawn::Retry) {
            self.undrawn = None;
        }
        match drawn {
            Drawn::Retry | Drawn::Refused => Some(RETRY),
            Drawn::Undrawn => {
                let now = now();
                let undrawn = self.undrawn.get_or_insert(Undrawn {
                    since: now,
                    draws: 0,
                });
                undrawn.again(now)
            }
            Drawn::Ended | Drawn::Unshown => {
                let wait = AGAIN.get(self.unshown).copied();
                self.unshown = self.unshown.saturating_add(1);
                wait.or_else(|| self.shown().then_some(LATER))
            }
            Drawn::Presented => {
                self.unshown = 0;
                None
            }
            Drawn::Nothing | Drawn::Lost => None,
        }
    }
}

/// The draws in a row the display was refused.
struct Undrawn {
    /// When the first was refused.
    since: MonoTime,
    /// How many there were before this one.
    draws: usize,
}

impl Undrawn {
    /// Counts a draw refused at `now`: how long to wait before the next with none asked for, or
    /// `None` past [`UNDRAWN_FOR`].
    fn again(&mut self, now: MonoTime) -> Option<Duration> {
        let wait = AGAIN.get(self.draws).copied().unwrap_or(LATER);
        self.draws = self.draws.saturating_add(1);
        (now.saturating_duration_since(self.since) < UNDRAWN_FOR).then_some(wait)
    }
}

/// The presenters a render thread has made again since its last frame presented.
#[derive(Default)]
struct Renewals(u32);

impl Renewals {
    /// Counts what a draw did: whether the render thread may make a new presenter at the next draw,
    /// where it needs one.
    fn after(&mut self, drawn: Drawn) -> bool {
        match drawn {
            Drawn::Presented => self.0 = 0,
            Drawn::Ended => self.0 = self.0.saturating_add(1),
            Drawn::Nothing
            | Drawn::Undrawn
            | Drawn::Unshown
            | Drawn::Retry
            | Drawn::Refused
            | Drawn::Lost => {}
        }
        self.0 <= RENEWALS
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;
    use crate::handle::PixelRect;

    /// A presenter that answers what it is told, in order, then `Presented`.
    struct Scripted(VecDeque<Drawn>);

    impl Presenter for Scripted {
        fn draw(
            &mut self,
            _drawable: (u64, u64),
            _scale: f64,
            _place: ImagePlace,
            _cursor: Option<&DrawnCursor>,
            _overlay: Option<&DrawnOverlay>,
        ) -> Drawn {
            self.0.pop_front().unwrap_or(Drawn::Presented)
        }
    }

    /// A presenter whose GPU device is lost, counting its draws in `draws` and its drop in
    /// `dropped`.
    struct Losing {
        draws: std::sync::Arc<std::sync::atomic::AtomicU32>,
        dropped: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl Presenter for Losing {
        fn draw(
            &mut self,
            _drawable: (u64, u64),
            _scale: f64,
            _place: ImagePlace,
            _cursor: Option<&DrawnCursor>,
            _overlay: Option<&DrawnOverlay>,
        ) -> Drawn {
            self.draws.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Drawn::Lost
        }
    }

    impl Drop for Losing {
        fn drop(&mut self) {
            self.dropped
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// A presenter answering `drawn` in order.
    fn scripted(drawn: &[Drawn]) -> Option<Box<dyn Presenter>> {
        Some(Box::new(Scripted(drawn.iter().copied().collect())))
    }

    /// A place.
    const REGION: ImagePlace = ImagePlace {
        region: PixelRect {
            x: 0,
            y: 0,
            width: 4,
            height: 4,
        },
        cut: (0, 0),
    };

    /// A presenter that ends is made again, up to [`RENEWALS`] times in a row, and a frame
    /// presented starts the count again
    #[test]
    fn an_ended_presenter_is_made_again_a_few_times() {
        let mut r = Renewals::default();
        for _ in 0..RENEWALS {
            assert!(r.after(Drawn::Ended));
            assert!(r.after(Drawn::Retry) && r.after(Drawn::Nothing));
        }
        assert!(r.after(Drawn::Presented));
        for _ in 0..RENEWALS {
            assert!(r.after(Drawn::Ended));
        }
        assert!(!r.after(Drawn::Ended), "the window stays as it is");
    }

    /// The presenter is made at the first draw and kept; a draw with no image asks for a retry;
    /// one that ends asks for a draw more, which makes the presenter again; before a first frame, a
    /// sink that makes none leaves the window as it is, asked no more
    #[test]
    fn presenting_makes_keeps_and_renews_the_presenter() {
        let mut p = Presenting::default();
        assert!(p.needs_presenter());
        p.make(
            || scripted(&[Drawn::Retry, Drawn::Presented, Drawn::Ended]),
            || None,
        );
        assert!(!p.needs_presenter());
        let mut draw = || p.draw((4, 4), 1.0, REGION, None, None);
        assert_eq!(draw(), Some(RETRY), "no image: a retry");
        assert_eq!(draw(), None, "presented");
        assert_eq!(draw(), Some(AGAIN[0]), "ended: drawn again");
        assert!(p.needs_presenter(), "an ended presenter is made again");
        let mut p = Presenting::default();
        p.make(|| None, || None);
        assert!(
            !p.needs_presenter(),
            "no presenter: the window stays as it is"
        );
        assert_eq!(p.draw((4, 4), 1.0, REGION, None, None), None);
    }

    /// A guest whose picture stands still asks for no other draw, so the window draws again on
    /// its own after a presenter that ended and after a frame that did not show, a few times,
    /// until one is presented; past them it waits for the next draw asked for, which still has a
    /// presenter made for it, and one that showed a frame before draws again in a second. A frame
    /// that did not show is not one that shows the window, and a draw of a display with nothing to
    /// show is not made again on its own
    #[test]
    fn a_frame_that_did_not_show_is_drawn_again_with_none_asked_for() {
        for drawn in [Drawn::Ended, Drawn::Unshown] {
            let mut p = Presenting::default();
            let draw = |p: &mut Presenting, drawn: Drawn| {
                if p.needs_presenter() {
                    p.make(|| scripted(&[]), || None);
                }
                p.presenter = scripted(&[drawn]);
                p.draw((4, 4), 1.0, REGION, None, None)
            };
            for round in 0..2 {
                for wait in AGAIN {
                    assert_eq!(draw(&mut p, drawn), Some(wait), "{drawn:?}, round {round}");
                }
                let past = (round > 0).then_some(LATER);
                assert_eq!(draw(&mut p, drawn), past, "{drawn:?}: the next asked for");
                assert!(!p.ended, "{drawn:?}: a draw asked for is still made");
                assert_eq!(p.shown(), round > 0, "{drawn:?}: nothing showed");
                assert_eq!(draw(&mut p, Drawn::Presented), None, "{drawn:?}: it shows");
                assert!(p.shown());
            }
            assert_eq!(draw(&mut p, Drawn::Nothing), None, "nothing to show");
        }
    }

    /// A frame the display was refused, for want of memory, is drawn again with none asked for,
    /// whether the window showed one before or not, on the same presenter: soon twice, then once a
    /// second, and the first waits again after a frame presented. A window that shows so is told of
    /// as any is
    #[test]
    fn a_refused_frame_is_drawn_again_with_none_asked_for() {
        let refused = [Drawn::Undrawn; 6];
        let mut script = refused.to_vec();
        script.push(Drawn::Presented);
        script.extend(refused);
        let mut p = Presenting::default();
        p.make(|| scripted(&script), || None);
        for round in 0..2 {
            assert_eq!(p.shown(), round > 0);
            for n in 0..refused.len() {
                let wait = AGAIN.get(n).copied().unwrap_or(LATER);
                let again = p.draw((4, 4), 1.0, REGION, None, None);
                assert_eq!(again, Some(wait), "round {round}, draw {n}");
                assert!(!p.needs_presenter() && !p.ended, "the presenter is kept");
            }
            assert_eq!(p.draw((4, 4), 1.0, REGION, None, None), None, "it shows");
        }
    }

    /// A refusal that stands for a minute stops the draws made on their own, however many the guest
    /// asked for in it: 62 at most where it asked for none
    #[test]
    fn a_frame_refused_for_a_minute_waits_for_the_next_draw_asked_for() {
        let first = MonoTime::from_nanos(5);
        let mut undrawn = Undrawn {
            since: first,
            draws: 0,
        };
        let (mut at, mut draws) = (first, 0);
        while let Some(wait) = undrawn.again(at) {
            at = at.saturating_add(wait);
            draws += 1;
        }
        assert_eq!(draws, 62);
        assert_eq!(at.saturating_duration_since(first).as_secs(), 60);
        assert_eq!(undrawn.again(at), None, "one asked for since, refused too");
        // A guest that drew at every refresh until then has its last frame drawn again too.
        let mut undrawn = Undrawn {
            since: first,
            draws: 600,
        };
        assert_eq!(undrawn.again(first.saturating_add(LATER * 10)), Some(LATER));
    }

    /// A window that showed a frame is not given up, whether the sink makes it no presenter or each
    /// presenter ends: after the first few tries it asks for one each second, by itself and no more
    /// often for a guest that asks for many draws, and draws the first that shows. The host is told
    /// nothing, as the window draws on; then the first tries are quick again
    #[test]
    fn a_window_that_showed_asks_each_second_until_it_shows_again() {
        for makes in [None, Some(Drawn::Ended)] {
            let mut p = Presenting::new(0);
            let draw = |p: &mut Presenting| p.draw((4, 4), 1.0, REGION, None, None);
            p.make(|| scripted(&[Drawn::Presented, Drawn::Ended]), || None);
            assert_eq!(draw(&mut p), None);
            for spell in 0..2 {
                assert_eq!(
                    draw(&mut p),
                    Some(AGAIN[0]),
                    "spell {spell}: its surface is lost"
                );
                for n in 1..=10 {
                    assert!(p.needs_presenter(), "{makes:?}: try {n}");
                    p.make(|| makes.and_then(|drawn| scripted(&[drawn])), || None);
                    assert_eq!(p.is_gone(), n >= GONE as usize, "{makes:?}: try {n}");
                    let wait = AGAIN.get(n).copied().unwrap_or(LATER);
                    assert_eq!(draw(&mut p), Some(wait), "{makes:?}: try {n}");
                    // A question asked in the window meanwhile would not be seen.
                    #[cfg(target_os = "linux")]
                    assert_eq!(p.is_still(), n >= RENEWALS as usize, "{makes:?}: try {n}");
                    if n >= RENEWALS as usize {
                        assert!(!p.needs_presenter(), "none is asked for within the second");
                        let left = draw(&mut p).expect("the guest's draw waits for it");
                        assert!(left <= LATER && !p.needs_presenter());
                        p.later = Some(MonoTime::from_nanos(0));
                    }
                }
                assert!(p.needs_presenter() && !p.ended);
                p.make(|| scripted(&[Drawn::Presented, Drawn::Ended]), || None);
                assert_eq!(draw(&mut p), None, "{makes:?}: it shows again");
                #[cfg(target_os = "linux")]
                assert!(!p.is_still(), "{makes:?}: it shows again");
                assert!(!p.is_gone());
            }
            assert_eq!(p.told, Some(Told::Shown));
        }
    }

    /// A surface that the window system refuses every swapchain ends the presenter of a window that
    /// showed, for a new surface, and leaves one that never did trying again on it
    #[test]
    fn a_surface_refused_for_long_is_let_go_by_a_window_that_showed() {
        let mut p = Presenting::new(0);
        let draw = |p: &mut Presenting| p.draw((4, 4), 1.0, REGION, None, None);
        p.make(
            || scripted(&[Drawn::Refused, Drawn::Presented, Drawn::Refused]),
            || None,
        );
        assert_eq!(draw(&mut p), Some(RETRY));
        assert!(!p.needs_presenter(), "the same surface");
        assert_eq!(draw(&mut p), None, "it shows");
        assert_eq!(draw(&mut p), Some(AGAIN[0]));
        assert!(p.needs_presenter(), "a new surface");
    }

    /// A device lost while a window that showed has no presenter is told the person too: the sink's
    /// next presenter answers it
    #[test]
    fn a_device_lost_while_the_surface_is_gone_is_told_the_person() {
        let mut p = Presenting::new(0);
        let draw = |p: &mut Presenting| p.draw((4, 4), 1.0, REGION, None, None);
        p.make(|| scripted(&[Drawn::Presented, Drawn::Ended]), || None);
        draw(&mut p);
        draw(&mut p);
        p.make(|| None, || None);
        draw(&mut p);
        assert!(!p.take_loss() && p.needs_presenter());
        p.make(|| scripted(&[Drawn::Lost]), || None);
        assert_eq!(draw(&mut p), None);
        assert!(p.take_loss() && p.ended && !p.needs_presenter());
    }

    /// A presenter whose device is lost is kept to the window's end, so the window keeps the frame
    /// it shows, and is asked to draw no more; no presenter is made again
    #[test]
    fn a_lost_device_s_presenter_is_kept_and_asked_no_more() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        let draws = Arc::new(AtomicU32::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mut p = Presenting::default();
        let losing = Losing {
            draws: Arc::clone(&draws),
            dropped: Arc::clone(&dropped),
        };
        p.make(|| Some(Box::new(losing)), || None);
        assert_eq!(p.draw((4, 4), 1.0, REGION, None, None), None, "no retry");
        for _ in 0..100 {
            assert!(!p.needs_presenter(), "none made again");
            assert_eq!(p.draw((4, 4), 1.0, REGION, None, None), None);
        }
        assert_eq!(draws.load(Ordering::SeqCst), 1, "asked once, at the loss");
        assert!(
            p.presenter.is_some() && !dropped.load(Ordering::SeqCst),
            "kept"
        );
        drop(p);
        assert!(dropped.load(Ordering::SeqCst), "let go at the window's end");
    }

    /// A presenter whose device is lost, and whose look waits on something of its own (a window's
    /// direct route waiting on the compositor's release of a surface it showed).
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    struct LostLooking;

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    impl Presenter for LostLooking {
        fn draw(
            &mut self,
            _drawable: (u64, u64),
            _scale: f64,
            _place: ImagePlace,
            _cursor: Option<&DrawnCursor>,
            _overlay: Option<&DrawnOverlay>,
        ) -> Drawn {
            Drawn::Lost
        }

        fn look(&mut self) -> Look {
            Look {
                wake_in: Some(std::time::Duration::from_millis(5)),
                redraw: true,
            }
        }
    }

    /// A lost device's presenter, kept to the window's end, is still looked at while its look
    /// waits on something of its own, so what it holds goes before the window's end (a window's
    /// direct route lets go of a replaced surface's hold); a frame it asks is not asked of the
    /// render thread, as the presenter can draw no more
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn a_lost_device_s_presenter_still_looks_until_its_holds_go() {
        let mut p = Presenting::default();
        p.make(|| Some(Box::new(LostLooking)), || None);
        assert_eq!(p.draw((4, 4), 1.0, REGION, None, None), None);
        assert!(p.ended, "the device is lost");
        assert_eq!(
            p.look(),
            Look {
                wake_in: Some(std::time::Duration::from_millis(5)),
                redraw: false,
            }
        );
    }

    /// The host is told once whether the window shows: at its first frame presented, not before
    /// (a draw with no image presents nothing), and never again; or that it stays empty where it
    /// draws no more before a frame (no presenter made, presenters that end in a row, a lost
    /// device), but not once it has shown, after which presenters that end leave it drawing on
    #[test]
    fn the_host_is_told_once_whether_the_window_shows() {
        let mut p = Presenting::new(1);
        p.make(
            || scripted(&[Drawn::Retry, Drawn::Nothing, Drawn::Presented]),
            || None,
        );
        p.draw((4, 4), 1.0, REGION, None, None);
        p.draw((4, 4), 1.0, REGION, None, None);
        assert_eq!(p.told, None, "nothing presented yet");
        p.draw((4, 4), 1.0, REGION, None, None);
        assert_eq!(p.told, Some(Told::Shown));
        assert!(p.shown());
        for _ in 0..=RENEWALS {
            p.make(|| scripted(&[Drawn::Ended]), || None);
            p.draw((4, 4), 1.0, REGION, None, None);
        }
        assert!(!p.ended, "it asks for another");
        assert_eq!(
            p.told,
            Some(Told::Shown),
            "a window that showed stays told so"
        );

        let mut p = Presenting::new(0);
        p.make(|| None, || None);
        assert_eq!(p.told, Some(Told::Empty), "no swapchain");

        let mut p = Presenting::new(0);
        for _ in 0..=RENEWALS {
            p.make(|| scripted(&[Drawn::Ended]), || None);
            p.draw((4, 4), 1.0, REGION, None, None);
        }
        assert_eq!(p.told, Some(Told::Empty), "presenters that end in a row");

        let mut p = Presenting::new(0);
        p.make(|| scripted(&[Drawn::Lost]), || None);
        p.draw((4, 4), 1.0, REGION, None, None);
        assert_eq!(p.told, Some(Told::Empty), "a lost device");
        assert!(!p.take_loss(), "no picture stands still");
    }

    /// The person is told of a device lost after the window showed a frame, once, however often
    /// the guest asks for draws after it
    #[test]
    fn a_device_lost_after_a_frame_is_told_the_person_once() {
        let mut p = Presenting::new(0);
        p.make(|| scripted(&[Drawn::Presented, Drawn::Lost]), || None);
        let mut told = 0;
        for draw in 0..100 {
            p.draw((4, 4), 1.0, REGION, None, None);
            let loss = p.take_loss();
            assert!(!loss || draw == 1, "told at draw {draw}");
            told += u32::from(loss);
        }
        assert_eq!(told, 1);
    }

    /// Presenters that end too many times in a row before a first frame leave the window as it is
    #[test]
    fn presenters_ending_in_a_row_leave_the_window_as_it_is() {
        let mut p = Presenting::default();
        for _ in 0..=RENEWALS {
            assert!(p.needs_presenter());
            p.make(|| scripted(&[Drawn::Ended]), || None);
            p.draw((4, 4), 1.0, REGION, None, None);
        }
        assert!(!p.needs_presenter());
    }
}
