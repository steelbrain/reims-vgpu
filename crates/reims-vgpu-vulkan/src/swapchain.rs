//! What a display window's swapchain takes of the window system's rules, on Linux, Windows and
//! macOS: the surface's format, the present mode and the images asked for, the size, the take of
//! an image, the remake, the retired swapchains and the one lock over the window system's calls.
//! The rt platform's swapchain (`crate::rt_platform::swapchain`) presents through them. The
//! surface is the window's: on Linux SDL's (Wayland's or X11's), on Windows SDL's
//! (`VK_KHR_win32_surface`), on macOS one over the window's `CAMetalLayer`
//! (`VK_EXT_metal_surface`).
//!
//! **Making it.** The presenting queue's family must present to the surface, which must offer one
//! of [`FORMATS`] in `SRGB_NONLINEAR` ([`COLOR_SPACE`]): the format the display draws into, the
//! first of them offered ([`format_of`]), which the compositor reads as sRGB. That is
//! `B8G8R8A8_UNORM` wherever a surface offers it, and 10 bits a channel where it offers that alone:
//! an X11 window of a screen of 30 bits (`DefaultDepth 30`), whose surface Mesa gives the format of
//! its visual and no other (**measured**, Mesa 26.3.3 on X.Org's Xvfb at depth 30, which had no
//! visual of 24 bits to open the window with instead). Otherwise there is no swapchain, and the
//! window stays empty; the reason is logged. Its images take the usages of [`USAGE`] that the
//! surface lists (`supportedUsageFlags`), and no other ([`image_usage`]): Vulkan's create takes no
//! usage the surface does not list (`VUID-VkSwapchainCreateInfoKHR-presentMode-01427`). The input
//! attachment usage is one of them, taken on every surface that lists it, whatever the device:
//! with it rt can read a drawable as an input attachment of the pass that renders it, where the
//! device has no attachment feedback loop, rather than through an image of its own.
//!
//! **Present mode.** Never one that tears, and never one that makes the guest wait: MAILBOX where
//! the surface offers it, else FIFO_LATEST_READY (`VK_KHR_present_mode_fifo_latest_ready`, or the
//! `VK_EXT` one before it) where the device and the surface both do, each with at least four
//! images, so that taking an image rarely waits for the compositor to give one back; else FIFO,
//! with at least three, or on Windows two ([`present_mode`], [`images_for`]). With the first two the
//! newest frame that is ready at a refresh is the one shown, and a frame faster than the screen
//! replaces the one before it; with FIFO it queues behind it. The window shows up to the screen's
//! rate with each. MAILBOX goes first as it gives a replaced image back at once, where
//! FIFO_LATEST_READY gives it back at the refresh.
//!
//! On Windows no device is opened with FIFO_LATEST_READY for now, so a window there presents with
//! MAILBOX or FIFO as before: people there report that the desktop lost its smoothness, and until
//! that is settled and the mode is measured there on an AMD GPU, whose windows alone it would
//! change by what the drivers offer (below), the presents stay as they were.
//!
//! What the drivers offer: NVIDIA's for Linux both to a Wayland window, and to an X11 window
//! FIFO_LATEST_READY and no MAILBOX (**measured**, an RTX 5080 Laptop GPU, NVIDIA 615.71.09,
//! KWin's Wayland and Xwayland), and its own for Windows both (read from public reports, not run
//! here); AMD's own for Windows no MAILBOX, and a mode the reports cannot name beside the
//! extension (read the same way, its drivers 2.0.395 and 2.0.416); Mesa's MAILBOX in every window
//! system but macOS's, and never FIFO_LATEST_READY (**read from code**, Mesa 26.3.2); Intel's for a
//! UHD 630 on Windows neither (**measured**). KosmicKrisp's surface on macOS offers FIFO and
//! IMMEDIATE alone, and it lists no such extension (**read from code**, Mesa 26.3.2).
//!
//! **What FIFO_LATEST_READY gains and costs.** **Measured** 2026-12-27 with a test program that has
//! this module's images and turns, not with the library, in Wayland windows of compositors with no
//! screen, on an RTX 5080 Laptop GPU whose host was busy: from the guest's frame to the screen, and
//! the frames shown a second, medians of 3 runs at 120 Hz and of 6 at 60 Hz, the guest drawing at
//! the screen's rate:
//!
//! | the window presents with | 120 Hz (mutter) | 60 Hz (KWin) |
//! |---|---|---|
//! | FIFO_LATEST_READY | 4.3 ms, 120 | 16.7 ms, 47 |
//! | MAILBOX | 2.9 ms, 119 | 16.8 ms, 40 |
//! | FIFO, two frames waiting (below) | 25.4 ms, 95 | 33.6 ms, 43 |
//! | FIFO, one waiting (below) | 11.4 ms, 91 | 21.0 ms, 48 |
//! | FIFO with two images and no turns, as on Windows without `VK_KHR_present_wait` | 18.6 ms, 97 | 45.0 ms, 46 |
//!
//! At 60 Hz the frames a second differ by less than the runs of one mode do. FIFO_LATEST_READY left
//! out about 5 % of the frames it was given there, two having come in one refresh, as MAILBOX does,
//! where FIFO left out almost none. When an X11 window's frame reaches the screen is not measured:
//! the driver's answer to `vkWaitForPresentKHR` comes before that there.
//!
//! On a quiet host the two modes show the same at 60 Hz. **Measured** 2026-12-27 with the library
//! itself, a guest's page that moves at 60 Hz in a borderless X11 window of 3840x2160 (KWin's
//! Xwayland, no screen), on the same GPU, the host's load under 7, in three rounds of 25 s of each
//! mode by turns: FIFO showed 58.9 frames a second in each round, with 18, 19 and 16 gaps of more
//! than 25 ms, and FIFO_LATEST_READY 58.9, 58.8 and 58.9, with 16, 19 and 17. It left out one frame
//! a round at most. The page gives no more: its box stands still for two or three
//! frames each time it turns round, every 1.57 s, which makes 58.9 pictures a second and 16 gaps in
//! 25 s by its own arithmetic.
//!
//! In a window drag the two differ. **Measured** 2026-12-27 with the library itself on the same GPU
//! and in such a window, nothing else running on the host: Safari's window on macOS 26.7.2 dragged
//! level at a steady speed, two boots of each mode with five drags of 12 s, by turns, and one boot
//! in a native Wayland window. So FIFO_LATEST_READY against FIFO is known here from one card, under
//! XWayland alone, at 60 Hz and at 240 Hz (below). macOS made 60.0 frames a second throughout, with
//! no gap of more than 25 ms. A new place is a refresh that showed a newer frame of macOS's than
//! the one before it; the window draws for the pointer alone too, so its own frames say less. Which
//! frame each draw carried is worked out from the times of both, not read from pictures:
//!
//! | the window presents with, at 60 Hz (KWin) | new places a second | gaps over 25 ms in 59 s | the window's own frames a second, gaps |
//! |---|---|---|---|
//! | FIFO_LATEST_READY, X11 | 59.2, 57.6 | 46, 139 | 59.4, 58.3; 31, 99 |
//! | FIFO, X11 | 54.3, 53.6 | 333, 370 | 60.0, 60.0; none |
//! | MAILBOX, Wayland | 57.3 | 153 | 59.3; 29 |
//!
//! No gap was longer than 37 ms. FIFO's window draws once a refresh, and where macOS's frame comes
//! just after a draw, that draw shows the last one again and the next leaves one out: 19 to 102
//! gaps a drag. The two modes that show the newest frame had 0 to 28 in most drags, and 50 to 103
//! in three of 15. In the two worst, macOS's frame came about 1 ms before the compositor's refresh
//! at the median, on either side of it by turns, so two frames fell in one refresh and none in the
//! next; in the three drags with no gap on Wayland it came 14 ms before. The guest's refresh is not
//! in step with the screen's and drifts by milliseconds within a drag. FIFO's frames also reached
//! the compositor about 40 ms after their present in nine drags of ten, the mode's within 1 ms.
//!
//! At 240 Hz FIFO loses more. **Measured** 2026-12-28 on the same GPU and guest, the same drag, in
//! X11 windows of 3840x2160 under mutter's Xwayland with no screen: one boot of each mode, both at
//! once on a host that ran nothing else, five drags of 12 s each:
//!
//! | the window presents with, at 240 Hz (mutter) | macOS's frames a second | new places a second | gaps over 25 ms in 59 s | the window's own frames a second, gaps |
//! |---|---|---|---|---|
//! | FIFO_LATEST_READY, X11 | 218.6 | 214.2 | 2 | 236.2; 1 |
//! | FIFO, X11 | 221.7 | 163.0 | none | 239.8; none |
//!
//! FIFO's window showed a frame at every refresh, yet 20 to 30 % of macOS's frames never reached the
//! screen in each of the five drags, against 1 to 6 % with FIFO_LATEST_READY. FIFO's frames reached
//! the compositor 7 to 10 ms after their present at each drag's median, the mode's within 1 ms.
//!
//! **The queue in FIFO.** FIFO shows every frame presented, in order, one a refresh. A window that
//! draws faster than the screen would keep every image the swapchain has queued, so each frame
//! would be drawn that many refreshes before it shows; and a present made while the queue is full
//! waits in `vkQueuePresentKHR` where the window system holds it there (sway, 14.9 ms at the
//! median), under the lock of the queue the guest's own work is submitted on. So where the device
//! waits for a present to show (`VK_KHR_present_wait`), a draw waits before it takes its image,
//! under no lock of the queue's, until the frame before the last presented is on the screen
//! ([`Turn`]): two frames at most then wait behind the one shown. Once the screen has shown frames
//! in step for [`STEADY_FOR`], each a whole number of refreshes after the one before it, a draw
//! waits for the last frame presented instead, and one frame at most waits.
//!
//! One waiting costs a repeated frame each time the window system shows a frame late, as the next
//! draw then starts too late for its refresh, and two waiting hide it. Of the compositors measured
//! at the screen, KWin showed 7 of 8 runs of 22 s in step, to 0.3 ms at the 99th percentile, and
//! mutter showed a frame 1.8 to 2.6 ms late three times or more in each of its four (**measured**,
//! an RTX 5080 Laptop GPU and an Iris Xe, 2026-12-23). So a frame more than an eighth of a refresh
//! out of step, with either number waiting, has two wait again, and the steady time counts from
//! nothing. Where one was waiting, the time asked doubles, up to [`STEADY_FOR_AT_MOST`].
//!
//! A window system can also need two: one that picks the next frame as the screen's refresh begins,
//! and tells of the present once it is on the screen, is told of the next frame a refresh too late
//! each time. Its frames are in step, two refreshes apart. It is known by its answers: with one
//! waiting, a frame not shown 1.5 refreshes after the one before it is late, and the next draw goes
//! on without it; two in a row have two wait again, as a frame out of step does. One alone is a
//! frame that was itself drawn late (the first of a surface's, whose pipeline compiles, 15 ms on an
//! Iris Xe). With two waiting, FIFO shows a frame each refresh, so the frames then tell the
//! screen's refresh, where it is longer than the one the window was told. With MAILBOX or
//! FIFO_LATEST_READY nothing waits and no present carries a number: the newest frame replaces the
//! one before it.
//!
//! A window that is not shown is told of no present. Its wait ends after [`WAIT_NS`], and where two
//! frames wait by then the draw presents nothing and is tried again, as where no image came: a
//! present more could find the queue full, and be held in `vkQueuePresentKHR` for as long as the
//! window is not shown, with every submission of the guest's behind it. A driver may tell of no
//! present at all, so a window's draws wait for nothing until it has told of the first one shown.
//! The log says so once it has.
//!
//! On macOS no draw waits so, and no present carries a number ([`takes_turns`]): what a short queue
//! does there to the frames on the screen is not measured. KosmicKrisp's surface makes three images
//! whatever the number asked for, so two frames at most wait behind the one shown as it is. It
//! waits up to a second in `vkAcquireNextImageKHR` where the layer has no drawable free, whatever
//! the timeout asked, and ends the wait for a present as its drawable is shown
//! (`addPresentedHandler`; **read from code**, as above).
//!
//! **A compositor on another GPU (measured).** The swapchain is made on the runtime's device.
//! Where the compositor composites on another GPU (a GPU in an eGPU enclosure or an x4 slot beside
//! the integrated GPU that drives the screen, or a laptop's discrete GPU beside the panel's), each
//! present crosses the GPU's link once. An RTX 3090 on PCIe 3.0 x4 under KWin on a Radeon 780M
//! (NVIDIA 620.70.06, 2026-11-13) handed KWin four LINEAR XRGB8888 buffers of the window's size
//! (3648 x 2039, 29.75 MB), and each present moved one of them; on a desktop walk the window
//! presented 0.93 times for each of the guest's presents. The 3090's link carries 1.83 GB/s from
//! the GPU to the host, whichever queue family copies, so a present of that size takes 16.4 ms of
//! it: 61 presents a second at most, with nothing else crossing. Only its graphics family presents
//! to the surface. Where the compositor runs on the runtime's GPU (an RTX 5080 Laptop GPU driving
//! its panel), the buffers are the GPU's own tiled images, and nothing crosses.
//! docs/graphics-kext/design.md (Decided, 14) has the walks.
//!
//! **Pacing, on the render thread.** Each draw takes the next image with a fence, and before it
//! commits its frame waits for the fence, up to [`WAIT_NS`]: that is the render thread's wait for
//! the compositor, as `nextDrawable` is on a Metal window. Where the presentation engine has no
//! image to give (every one queued or shown, as a FIFO-only surface's are when frames come faster
//! than the screen shows them), the take waits for one in the window system, in calls of
//! [`TAKE_NS`] each, for up to [`WAIT_NS`] in all, read on the monotonic clock ([`take_image`]):
//! the draw goes on as the engine gives one back, at the screen's own pace, rather than after the
//! window's fixed retry (8 ms, longer than a refresh at 144 Hz and above, by when the frames queued
//! before the draw may all have been shown, and the screen shows one twice). Where none comes in
//! that time, the draw is tried again. The frame's command buffer waits on no semaphore of the
//! compositor's, so a frame the display counts as in flight completes when the GPU does, never when
//! the compositor gives an image back: a window the compositor stops showing (a closed lid, a
//! minimized window) slows its own render thread, never the guest's presents. A fence wait that
//! runs out gives [`Acquired::Retry`]: the image stays taken, and the next draw waits for it again,
//! before it encodes its frame.
//!
//! **Size.** The swapchain is made at the size the window asks for, in pixels: Wayland gives a
//! surface no size of its own and reports no out-of-date swapchain when the window's pixels
//! change, so a draw at another size makes a new one. Where the surface has a size of its own
//! (X11), the swapchain takes that one, and the window's size otherwise within the surface's
//! limits ([`extent_for`]): during a resize the window's size can be a step behind the
//! surface's. One the compositor reports out of date or suboptimal is made again at the next
//! draw. Making a new one waits for none of the old one's frames, but on macOS for all of them
//! (`crate::os`'s `SHORT_WAITS`), and passes the old one as
//! `oldSwapchain` and retires it (below), whether or not the create makes the new one: Vulkan
//! retires it either way. A driver may wait for the old frames itself: on one Intel driver for
//! Windows the new size's image came only once the old frame had ended (measured). A make refused
//! before the create (the surface has no pixels for now, as a minimized window's may, or refuses
//! its capabilities) hands Vulkan nothing, so the old one stays the current one, stale, and the
//! next draw hands it over. With none to hand over (the first make, or the one after a refused
//! create), the retired swapchains are destroyed first, waited for as at the swapchain's end
//! (below): Vulkan refuses a create with no `oldSwapchain` while the window has a swapchain, and a
//! retired one is the window's until it is destroyed (`VK_ERROR_NATIVE_WINDOW_IN_USE_KHR`, read
//! from the specification of `vkCreateSwapchainKHR` and `VkSwapchainCreateInfoKHR`). A swapchain
//! the surface refuses for now is tried again at the next draw ([`remake`]), and one with pixels
//! that is refused for a second is said to be ([`Acquired::Refused`]); only a lost surface ends the
//! swapchain's draws ([`Acquired::Failed`]), or a lost device, which ends every Vulkan call of the
//! swapchain's on it but its end's destroys ([`Acquired::Lost`], the rt platform's swapchain's
//! module doc, "A lost device").
//!
//! **Retiring one, with no wait on the queue.** A retired swapchain, its images' textures and
//! their semaphores are destroyed once nothing uses them: its frames' command buffers have
//! completed (looked for at each take, not waited for), and so has its last present, its wait on a
//! semaphore included. Where the device has present fences (`swapchainMaintenance1`,
//! [`crate::os::rt_present_fences`]), each present signals a fence of its own once the presentation
//! engine is done with its semaphore and image, which tells it exactly ([`Fences`]). Two rules of
//! Vulkan's tell it too, with no fence ([`Presents`]): an image taken again, its fence waited for,
//! has its previous present complete, the wait on its semaphore included (the Vulkan Guide's
//! "Swapchain Semaphore Reuse"); and the presents made on one queue are performed in the order
//! they were made (`vkQueuePresentKHR`), whatever the swapchain, and a present the compositor
//! rejects as out of date or lost still waits on its semaphores. So once a present made after a
//! swapchain's last is known complete, so is that one. Until then the retired swapchain is kept,
//! up to [`RETIRED`] of them. Past that (a resize dragged out over many frames retires one a
//! frame, faster than any present is known complete), and at the swapchain's end, where a present
//! is not known complete, the swapchain waits for the presents' fences, up to [`END_WAIT_NS`];
//! where it has none, or they do not signal in that time, it waits for the presenting queue to
//! idle, the only other way unextended Vulkan has, and one its specification does not cover
//! either.
//!
//! **One window-system call at a time.** Every call any swapchain of the process makes into the
//! window system (the surface's queries and its end, making and destroying swapchains, taking
//! images and presenting) runs under one lock, [`WSI`]. Measured on an RTX 5080 Laptop GPU (NVIDIA
//! 615.71.09, KWin on Wayland, two windows): `vkQueuePresentKHR` on one window's render thread
//! crashed inside the driver while the other's made its swapchain, though Vulkan allows both at
//! once. The lock is held for those calls alone, never while a draw waits for a fence or a frame
//! for the GPU. A take asks for at most [`TAKE_NS`] in one call, and between its calls the lock is
//! handed to a window waiting for it, so no window waits on another for more than a call (NVIDIA's
//! driver returns from such a call later than asked: [`TAKE_NS`]). A present takes it before the
//! presenting queue's own lock.

use std::collections::VecDeque;

use crate::core::platform::os::MonoTime;
use crate::core::sync::Mutex;
use ash::vk;

/// How long a draw waits for the compositor to give an image, in nanoseconds: about two frames
/// at 60 Hz.
pub const WAIT_NS: u64 = 33_000_000;

/// How long one take of an image asks to wait in the window system, in nanoseconds
/// ([`take_image`]): the take runs under the lock every call into the window system holds
/// ([`WSI`]), so another window's call waits for it about this long. NVIDIA's driver returns from
/// such a call with no image later than asked: after 1.9 ms on average on a nested KWin's virtual
/// output, and about 3.9 ms on KWin whose only output was off (measured on an RTX 5080 Laptop
/// GPU, NVIDIA 615.71.09, Wayland, FIFO, 2026-10-22). So the take counts its wait on the
/// monotonic clock as well as in calls.
pub(crate) const TAKE_NS: u64 = 1_000_000;

/// How long a swapchain's end waits for an image the compositor has yet to give, in
/// nanoseconds, before it leaves the fence behind rather than destroy it in use; and how long it
/// waits for presents' fences before it waits for the queue to idle (the module doc).
pub(crate) const END_WAIT_NS: u64 = 1_000_000_000;

/// How many retired swapchains are kept for their last presents to be known complete before the
/// queue is waited idle (the module doc): each keeps its images until it is destroyed.
pub(crate) const RETIRED: usize = 4;

/// The images a swapchain asks for at least, by present mode ([`images_for`]): with MAILBOX or
/// FIFO_LATEST_READY.
const NEWEST_IMAGES: u32 = 4;
/// With FIFO.
const FIFO_IMAGES: u32 = 3;
/// With FIFO on Windows.
const WINDOWS_FIFO_IMAGES: u32 = 2;

/// The formats the display draws into, the one it would rather have first (the module doc, "Making
/// it"): each has a `MTLPixelFormat` of its bytes, `BGRA8Unorm`, `BGR10A2Unorm` and `RGB10A2Unorm`.
pub(crate) const FORMATS: [vk::Format; 3] = [
    vk::Format::B8G8R8A8_UNORM,
    vk::Format::A2R10G10B10_UNORM_PACK32,
    vk::Format::A2B10G10R10_UNORM_PACK32,
];
/// The colour space the compositor reads them in.
pub(crate) const COLOR_SPACE: vk::ColorSpaceKHR = vk::ColorSpaceKHR::SRGB_NONLINEAR;

/// The format a swapchain over a surface that offers `offered` has: the first of [`FORMATS`] it
/// offers in [`COLOR_SPACE`]; `None` where it offers none of them.
pub(crate) fn format_of(offered: &[vk::SurfaceFormatKHR]) -> Option<vk::Format> {
    let offers = |format: &vk::Format| {
        (offered.iter()).any(|o| o.format == *format && o.color_space == COLOR_SPACE)
    };
    FORMATS.into_iter().find(offers)
}

/// The usages a swapchain asks its images for, of those the surface supports ([`image_usage`]):
/// a colour attachment, transfers both ways, sampling, and an input attachment (the module doc,
/// "Making it").
pub(crate) const USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw()
        | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw()
        | vk::ImageUsageFlags::SAMPLED.as_raw()
        | vk::ImageUsageFlags::INPUT_ATTACHMENT.as_raw(),
);

/// The lock every call into the window system runs under (the module doc).
pub(crate) static WSI: Mutex<()> = Mutex::new(());

/// What a draw takes: a [`Frame`], or an [`Early`] one, its image's fence not waited for.
#[derive(Debug)]
pub enum Acquired<T = Frame> {
    /// An image to draw into.
    Image(T),
    /// No image yet: the compositor has not given one back in time, or the swapchain was made
    /// again. The draw is tried again.
    Retry,
    /// No image: the surface has pixels, and the window system has refused every swapchain over it
    /// for [`REFUSED_FOR`] ([`Refusing`]). A draw tried again may still get one, and a new surface
    /// may too.
    Refused,
    /// No image, nor will there be: the surface is lost, or a call of the window system's or rt's
    /// failed. A new swapchain over a new surface may draw again.
    Failed,
    /// No image, nor will there be: the GPU device is lost, which nothing makes again. The
    /// swapchain makes no Vulkan call on it from here but its end's destroys, and nothing made on
    /// it can draw: the window keeps the frame it shows.
    Lost,
}

/// What the present of a frame did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Present {
    /// The window system took the frame.
    Taken,
    /// The frame did not show, and drawn again it may: the window system did not take it, or it
    /// ended without running. The swapchain is made again at the next draw.
    Unshown,
    /// Nothing was presented, and nothing is made again for it: the frame's commit was refused,
    /// its image kept for the next draw, or rt's device is lost.
    Nothing,
}

/// An image a draw took, until it is presented or kept for the next draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    /// Its index in the swapchain.
    index: u32,
}

impl Frame {
    /// The frame of image `index`, for the rt platform's swapchain
    /// (`crate::rt_platform::swapchain`).
    pub(crate) fn at(index: u32) -> Frame {
        Frame { index }
    }

    /// Its image's index in the swapchain.
    pub(crate) fn index(self) -> u32 {
        self.index
    }
}

#[cfg(any(test, feature = "testkit"))]
impl Frame {
    /// A frame of no swapchain's image, for the tests of what asks for one as the proof that its
    /// image is there.
    pub fn for_tests() -> Frame {
        Frame { index: 0 }
    }
}

/// An image a draw took and whose fence it may not have waited for: commands may be recorded into
/// its texture, and none that uses it committed, before its [`Frame`] is made of it
/// (`crate::rt_platform::swapchain`'s module doc, "Recording before the image is there").
#[derive(Debug)]
pub struct Early {
    /// Its image's index in the swapchain.
    index: u32,
}

impl Early {
    /// The early frame of image `index`.
    pub(crate) fn at(index: u32) -> Early {
        Early { index }
    }

    /// Its image's index in the swapchain.
    pub(crate) fn index(&self) -> u32 {
        self.index
    }
}

/// The fences of a swapchain's presents, where the device has present fences (the module doc).
#[derive(Debug, Default)]
pub(crate) struct Fences {
    /// Fences unsignalled, with no present pending on them.
    pub(crate) free: Vec<vk::Fence>,
    /// The fences of the presents not yet seen signalled, each with its present's number, in the
    /// order the presents were made.
    pub(crate) pending: VecDeque<(u64, vk::Fence)>,
}

impl Fences {
    /// A fence for a present: a free one, else a new one; none where the device makes none, and
    /// the present goes without.
    pub(crate) fn take(&mut self, vk: &ash::Device) -> Option<vk::Fence> {
        if let Some(fence) = self.free.pop() {
            return Some(fence);
        }
        // SAFETY: a valid create info, on the runtime's live device.
        match unsafe { vk.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(fence) => Some(fence),
            Err(e) => {
                log::warn!(
                    kind:? = e;
                    "vkCreateFence: {e}"
                );
                None
            }
        }
    }

    /// `fence` was chained into present number `number`, which answered `result`: pending where
    /// the present's operations were enqueued (it was taken, or rejected as out of date or for a
    /// lost surface, which still waits on its semaphores), else free again, as a present that
    /// enqueues nothing leaves its fence as it was.
    pub(crate) fn presented(
        &mut self,
        number: u64,
        fence: vk::Fence,
        result: Result<bool, vk::Result>,
    ) {
        match result {
            Ok(_)
            | Err(
                vk::Result::ERROR_OUT_OF_DATE_KHR
                | vk::Result::ERROR_SURFACE_LOST_KHR
                | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT,
            ) => self.pending.push_back((number, fence)),
            Err(_) => self.free.push(fence),
        }
    }

    /// Every fence, free or pending.
    pub(crate) fn all(&self) -> impl Iterator<Item = vk::Fence> + '_ {
        (self.free.iter().copied()).chain(self.pending.iter().map(|&(_, fence)| fence))
    }
}

/// What a swapchain knows of its presents (the module doc): they are numbered from 1 in the order
/// they are made, all on one queue, and the newest known complete, its semaphore wait included,
/// tells that every one before it is too.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Presents {
    /// The presents made.
    pub(crate) made: u64,
    /// The newest present known complete; 0 for none.
    pub(crate) complete: u64,
}

impl Presents {
    /// A present made: its number.
    pub(crate) fn make(&mut self) -> u64 {
        self.made += 1;
        self.made
    }

    /// An image taken again, its fence waited for, whose last present was number `last` (0 for
    /// none): that present is complete, and every one made before it.
    pub(crate) fn taken_again(&mut self, last: u64) {
        self.complete = self.complete.max(last);
    }

    /// Whether present number `last`, and so every one before it, is known complete.
    pub(crate) fn done(&self, last: u64) -> bool {
        last <= self.complete
    }

    /// Present number `number`'s fence signalled: it is complete, and every one made before it.
    pub(crate) fn signalled(&mut self, number: u64) {
        self.complete = self.complete.max(number);
    }

    /// The queue was waited idle: every present made is taken as complete (the module doc).
    pub(crate) fn idle(&mut self) {
        self.complete = self.made;
    }
}

/// A window of a window system of the host's session, made for a question about presenting to its
/// windows before any display's window opens (the rt platform's swapchain's `presents_to`): on
/// Linux a window of the Wayland compositor's or the X server's, which a display's windows may
/// open through, never shown. The question makes a surface of it, as a display's window's
/// swapchain makes one of the window it presents to.
#[derive(Clone, Copy, Debug)]
pub enum WindowSystem {
    /// A Wayland compositor: its `wl_display`, and a `wl_surface` of it.
    Wayland {
        /// The compositor's `wl_display`.
        display: *mut std::ffi::c_void,
        /// A `wl_surface` of the connection's, given no role, so never shown.
        surface: *mut std::ffi::c_void,
    },
    /// An X server, through Xlib: its `Display`, and a window of it.
    Xlib {
        /// The server's Xlib `Display`.
        display: *mut std::ffi::c_void,
        /// An unmapped window of the connection's, Xlib's `Window`.
        window: std::ffi::c_ulong,
    },
}

/// How a GPU presents to a window it was asked about ([`WindowSystem`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentsTo {
    /// With a mode that shows the newest frame ([`shows_newest`]), so that no present waits for the
    /// window system to show the one before it, as a window it does not show would have it do.
    pub newest: bool,
}

/// Why a swapchain is not made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused(pub String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// How long a surface with pixels is refused a swapchain before its draws say so
/// ([`Acquired::Refused`]): longer than a resize or a mode change refuses one.
const REFUSED_FOR: std::time::Duration = std::time::Duration::from_secs(1);

/// Since when a surface with pixels has been refused every swapchain asked for over it. One without
/// pixels, a minimized window's, is refused for as long as it stays so, which says nothing of the
/// surface: the time begins again after it.
#[derive(Debug, Default)]
pub(crate) struct Refusing(Option<MonoTime>);

impl Refusing {
    /// A swapchain was refused at `now`, the surface with `pixels` or none: whether it has been for
    /// [`REFUSED_FOR`].
    pub(crate) fn refused(&mut self, pixels: bool, now: MonoTime) -> bool {
        if !pixels {
            self.0 = None;
            return false;
        }
        let since = *self.0.get_or_insert(now);
        now.saturating_duration_since(since) >= REFUSED_FOR
    }

    /// A swapchain was made.
    pub(crate) fn made(&mut self) {
        self.0 = None;
    }
}

/// Why a swapchain's make made none, by whether Vulkan was asked for one with the old
/// swapchain as its `oldSwapchain`, which retires the old one whatever the answer.
#[derive(Debug)]
pub(crate) enum Unmade {
    /// Refused before the create: the old swapchain is still the window's.
    Unasked(Refused),
    /// The create, or the wrap of its images, refused: the old swapchain is retired.
    Asked(Refused),
}

/// The steps of a remake ([`remake`]), apart from the swapchain, so that their order is tested
/// without a window system.
pub(crate) trait Remaking {
    /// A swapchain.
    type Chain;
    /// Takes the current swapchain out, its frames perhaps still running.
    fn take_current(&mut self) -> Option<Self::Chain>;
    /// Whether a retired swapchain lives.
    fn has_retired(&self) -> bool;
    /// Destroys every retired swapchain, once its presents are complete.
    fn end_retired(&mut self);
    /// A new swapchain, with `old` as its `oldSwapchain`.
    fn make(&mut self, old: Option<&Self::Chain>) -> Result<Self::Chain, Unmade>;
    /// Retires `chain`: it is destroyed once its presents are complete.
    fn retire(&mut self, chain: Self::Chain);
    /// Makes `chain` the current swapchain, stale or not.
    fn set_current(&mut self, chain: Option<Self::Chain>, stale: bool);
}

/// Makes the swapchain again (the module doc, "Size"). With no current swapchain to hand over,
/// the retired ones go first: a create that passes no `oldSwapchain` is refused while one lives
/// (`VK_ERROR_NATIVE_WINDOW_IN_USE_KHR`). A make refused before the create leaves the old
/// swapchain current, stale, since Vulkan was never handed it: retired there, it would live on
/// as the window's, and every later create, with none to hand over, would be refused. One the
/// create refused, or the wrap of its images, retired the old one all the same.
pub(crate) fn remake<R: Remaking>(r: &mut R) -> Result<(), Refused> {
    let old = r.take_current();
    if old.is_none() && r.has_retired() {
        r.end_retired();
    }
    match r.make(old.as_ref()) {
        Ok(chain) => {
            if let Some(old) = old {
                r.retire(old);
            }
            r.set_current(Some(chain), false);
            Ok(())
        }
        Err(Unmade::Unasked(e)) => {
            r.set_current(old, true);
            Err(e)
        }
        Err(Unmade::Asked(e)) => {
            if let Some(old) = old {
                r.retire(old);
            }
            Err(e)
        }
    }
}

/// A refusal naming `what` failed with `result`.
pub(crate) fn refused(what: &str, result: vk::Result) -> Refused {
    Refused(format!("{what}: {result}"))
}

/// An image taken with `take`, a call of `vkAcquireNextImageKHR` that waits in the window system
/// up to the nanoseconds it is given: each call asks for [`TAKE_NS`], and one that answers no
/// image is made again, up to [`WAIT_NS`] in all (the module doc). So the draw goes on as soon as
/// the presentation engine gives an image back, rather than a retry after a sleep that knows
/// nothing of when it does. The wait ends at whichever comes first of `WAIT_NS / TAKE_NS` calls,
/// so a window system that answers at once whatever the time it is given is asked no more often,
/// and [`WAIT_NS`] passed since the take began, as `elapsed` reads it in nanoseconds, so one that
/// returns later than asked (NVIDIA's, [`TAKE_NS`]) is asked no longer. What the last call
/// answered: a timeout, or `NOT_READY`, where none came in that time.
pub(crate) fn take_image(
    mut take: impl FnMut(u64) -> Result<(u32, bool), vk::Result>,
    mut elapsed: impl FnMut() -> u64,
) -> Result<(u32, bool), vk::Result> {
    let mut calls = 0;
    loop {
        let taken = take(TAKE_NS);
        calls += 1;
        match taken {
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY)
                if calls < WAIT_NS / TAKE_NS && elapsed() < WAIT_NS => {}
            taken => return taken,
        }
    }
}

/// How long the frames of a window must show in step with its screen before one frame waits in
/// place of two ([`Turn`]), in nanoseconds between such frames; twice as long each time one waiting
/// did not do, up to [`STEADY_FOR_AT_MOST`].
const STEADY_FOR: u64 = 16_000_000_000;
/// The longest such time.
const STEADY_FOR_AT_MOST: u64 = 16 * STEADY_FOR;

/// When a draw of a window that presents with FIFO may take its image: once the frame before the
/// last presented shows, or where the screen has shown the window's frames in step for long
/// enough, the last (the module doc, "The queue in FIFO"). The presents are those [`Presents`]
/// numbers.
#[derive(Debug, Default)]
pub(crate) struct Turn {
    /// The newest present known shown, or not waited for any more.
    shown: u64,
    /// The last present whose showing ended a wait, and when, so at its refresh.
    seen: Option<(u64, u64)>,
    /// The last frame waited for with one waiting was late.
    late: bool,
    /// How long the frames have shown in step since one last did not.
    steady: u64,
    /// How long they must for one frame to wait, where that is not [`STEADY_FOR`].
    need: u64,
    /// The shortest time between two frames shown in a row since two wait: a refresh of the
    /// screen, whatever the refresh told, as FIFO then shows one each.
    apart: Option<u64>,
    /// A present was told shown, on any of the window's swapchains: no draw waits until one is.
    tells: bool,
}

impl Turn {
    /// The swapchain was made after present number `made`: its presents are the later ones.
    pub(crate) fn begin(&mut self, made: u64) {
        (self.shown, self.seen, self.late) = (made, None, false);
    }

    /// Whether the driver has told of a present shown, so that the draws wait.
    pub(crate) fn tells(&self) -> bool {
        self.tells
    }

    /// The last present whose showing ended a wait, and when it did, on [`Turn::wait`]'s clock.
    pub(crate) fn seen(&self) -> Option<(u64, u64)> {
        self.seen
    }

    /// The newest present known shown, or not waited for any more.
    pub(crate) fn shown(&self) -> u64 {
        self.shown
    }

    /// How long the frames must show in step for one frame to wait.
    fn needed(&self) -> u64 {
        self.need.max(STEADY_FOR)
    }

    /// Waits for the draw's turn, `made` presents made, on a screen refreshed every `refresh`
    /// nanoseconds, 0 where it is not known, or less often where its frames showed it. `now` is the
    /// time, and `shows` waits up to the nanoseconds it is given for a present to show: whether it
    /// does. An error of its ends the wait, and that present is waited for no more. A frame shown
    /// late ends it too, the first time. Whether the draw may present: not where [`WAIT_NS`] have
    /// passed and two frames wait still. Until the driver has told of a present shown, each draw
    /// may, and asks after the oldest without a wait.
    pub(crate) fn wait(
        &mut self,
        made: u64,
        refresh: u64,
        now: impl Fn() -> u64,
        mut shows: impl FnMut(u64, u64) -> Result<bool, vk::Result>,
    ) -> bool {
        if !self.tells {
            let oldest = self.shown + 1;
            if oldest > made {
                return true;
            }
            match shows(oldest, 0) {
                Ok(true) => (self.tells, self.shown) = (true, oldest),
                Ok(false) => return true,
                Err(_) => {
                    self.shown = oldest;
                    return true;
                }
            }
        }
        let (began, mut waited) = (now(), false);
        loop {
            let two = refresh == 0 || self.steady < self.needed();
            let number = if two { made.saturating_sub(1) } else { made };
            if number <= self.shown {
                return true;
            }
            // The first call waits for nothing, so that a frame shown before the draw came is told
            // from one the draw saw shown.
            let shown = shows(number, if waited { TAKE_NS } else { 0 });
            let at = now();
            let before = self.seen.filter(|&(seen, _)| seen + 1 == number);
            let since = before.map_or(0, |(_, seen)| at.saturating_sub(seen));
            if shown == Ok(false) && at.saturating_sub(began) < WAIT_NS {
                waited = true;
                let refresh = refresh.max(self.apart.unwrap_or(0));
                if !two && since > refresh + refresh / 2 {
                    if !std::mem::replace(&mut self.late, true) {
                        return true;
                    }
                    self.out_of_step();
                }
                continue;
            }
            if shown == Ok(false) {
                self.seen = None;
                return made.saturating_sub(1) <= self.shown;
            }
            if waited && shown == Ok(true) && since > 0 {
                if two {
                    self.apart = Some(self.apart.map_or(since, |apart| apart.min(since)));
                }
                self.showed(since, refresh.max(self.apart.unwrap_or(0)));
            }
            self.shown = number;
            self.seen = (waited && shown == Ok(true)).then_some((number, at));
            return true;
        }
    }

    /// A frame showed `since` nanoseconds after the one before it, on a screen refreshed every
    /// `refresh`: in step or not. One more than four refreshes after says neither.
    fn showed(&mut self, since: u64, refresh: u64) {
        if since > refresh.saturating_mul(4) {
            return;
        }
        let past = since % refresh;
        if past.min(refresh - past) > refresh / 8 {
            self.out_of_step();
        } else {
            self.steady = self.steady.saturating_add(since);
            self.late = false;
        }
    }

    /// The window system showed a frame out of step, or two in a row late with one waiting: two
    /// wait until the frames have shown in step again, where one waited for twice as long as the
    /// last time, or for [`STEADY_FOR`] where it did well for long.
    fn out_of_step(&mut self) {
        let needed = self.needed();
        if self.steady >= needed {
            let long = self.steady / 4 >= needed;
            let twice = needed.saturating_mul(2).min(STEADY_FOR_AT_MOST);
            self.need = if long { STEADY_FOR } else { twice };
        }
        (self.steady, self.apart, self.late) = (0, None, false);
    }
}

/// Whether the draws of a window that presents with `mode` wait for their turn ([`Turn`]), on a
/// device that waits for a present to show or not (`waits`): with FIFO alone, and where the OS has
/// its queue kept short.
pub(crate) fn takes_turns(mode: vk::PresentModeKHR, waits: bool) -> bool {
    mode == vk::PresentModeKHR::FIFO && waits && crate::os::SHORT_WAITS
}

/// `VK_PRESENT_MODE_FIFO_LATEST_READY_KHR`, and `_EXT`, which is the same value: ash has neither.
pub(crate) const FIFO_LATEST_READY: vk::PresentModeKHR =
    vk::PresentModeKHR::from_raw(1_000_361_000);

/// Whether a swapchain that presents with `mode` shows the newest frame ready at a refresh, and
/// leaves out those before it: MAILBOX's and FIFO_LATEST_READY's do.
pub(crate) fn shows_newest(mode: vk::PresentModeKHR) -> bool {
    mode == vk::PresentModeKHR::MAILBOX || mode == FIFO_LATEST_READY
}

/// The name of one of the modes [`present_mode`] picks, for the log: ash builds its enums without
/// `Debug`.
pub(crate) fn present_mode_name(mode: vk::PresentModeKHR) -> &'static str {
    if mode == FIFO_LATEST_READY {
        "FIFO_LATEST_READY"
    } else if mode == vk::PresentModeKHR::MAILBOX {
        "MAILBOX"
    } else {
        "FIFO"
    }
}

/// The present mode of a swapchain over a surface offering `modes` (the module doc): MAILBOX
/// where offered, else FIFO_LATEST_READY where offered on a device that enabled its feature
/// (`latest_ready`), else FIFO, which every surface offers.
pub(crate) fn present_mode(modes: &[vk::PresentModeKHR], latest_ready: bool) -> vk::PresentModeKHR {
    if modes.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else if latest_ready && modes.contains(&FIFO_LATEST_READY) {
        FIFO_LATEST_READY
    } else {
        vk::PresentModeKHR::FIFO
    }
}

/// The images to ask for of a surface of `caps`: one past the fewest it takes, so that a take
/// waits for no image the window system still shows, and at least the present mode's own number,
/// `newest` telling whether it shows the newest frame ([`shows_newest`]).
///
/// In FIFO on Windows two, or the fewest the surface takes. A window there presents through the
/// desktop's compositor, which shows its frames in order, so a third image is a frame more in
/// front of each new one. **Measured** by desktop duplication on a UHD 630 with a 60 Hz screen
/// (medians of four runs, 2026-12-23), from the guest's present to the desktop's frame that
/// shows it:
///
/// | the guest presents | three images | two images |
/// |---|---|---|
/// | 60 times a second | 38.1 ms | 28.4 ms |
/// | 120 times a second | 40.4 ms | 23.8 ms |
/// | 60 times, each behind 15 ms of the GPU's work | 49.1 ms | 32.2 ms |
///
/// The last case is the one where a spare image could keep a late frame's refresh: 29 of 600
/// refreshes showed no new frame with three images (27 to 33) and 35 with two (32 to 37), ranges
/// that overlap. Without such work it is one or none with either.
pub(crate) fn images_for(caps: &vk::SurfaceCapabilitiesKHR, newest: bool, windows: bool) -> u32 {
    let count = match (newest, windows) {
        (true, _) => (caps.min_image_count.saturating_add(1)).max(NEWEST_IMAGES),
        (false, true) => (caps.min_image_count).max(WINDOWS_FIFO_IMAGES),
        (false, false) => (caps.min_image_count.saturating_add(1)).max(FIFO_IMAGES),
    };
    match caps.max_image_count {
        0 => count,
        most => count.min(most),
    }
}

/// The usage of the images of a swapchain over a surface of `caps`: those of [`USAGE`] the
/// surface lists, the input attachment usage among them where it does (the module doc, "Making
/// it").
pub(crate) fn image_usage(caps: &vk::SurfaceCapabilitiesKHR) -> vk::ImageUsageFlags {
    caps.supported_usage_flags & USAGE
}

/// The size in pixels of the images of a swapchain for a window of `size` pixels on a surface
/// of `caps`: the surface's own size where it has one, else `size` within the surface's limits.
/// `None` where that has no pixel (a minimized window's surface may allow none).
pub(crate) fn extent_for(
    size: (u64, u64),
    caps: &vk::SurfaceCapabilitiesKHR,
) -> Option<vk::Extent2D> {
    let extent = if caps.current_extent.width == u32::MAX {
        let within = |wanted: u64, min: u32, max: u32| {
            u32::try_from(wanted)
                .unwrap_or(u32::MAX)
                .clamp(min, max.max(min))
        };
        vk::Extent2D {
            width: within(
                size.0,
                caps.min_image_extent.width,
                caps.max_image_extent.width,
            ),
            height: within(
                size.1,
                caps.min_image_extent.height,
                caps.max_image_extent.height,
            ),
        }
    } else {
        caps.current_extent
    };
    (extent.width > 0 && extent.height > 0).then_some(extent)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A surface with pixels that is refused swapchains for a second says so, and goes on saying it
    /// until one is made; a minimized window's says nothing however long it lasts, and its second
    /// begins as it has pixels again
    #[test]
    fn a_surface_refused_for_a_second_says_so_and_a_minimized_window_s_never() {
        let at = |ms: u64| MonoTime::from_nanos(ms * 1_000_000);
        let mut r = Refusing::default();
        assert!(!r.refused(true, at(0)) && !r.refused(true, at(999)));
        assert!(r.refused(true, at(1000)) && r.refused(true, at(1008)));
        r.made();
        assert!(!r.refused(true, at(1016)), "one was made between");
        assert!(!r.refused(false, at(1500)) && !r.refused(false, at(60_000)));
        assert!(!r.refused(true, at(60_008)) && !r.refused(true, at(61_007)));
        assert!(r.refused(true, at(61_008)));
    }

    /// A surface's capabilities: its own size (`u32::MAX` wide where it has none) and its limits.
    fn caps(current: (u32, u32), min: (u32, u32), max: (u32, u32)) -> vk::SurfaceCapabilitiesKHR {
        let extent = |(width, height)| vk::Extent2D { width, height };
        vk::SurfaceCapabilitiesKHR {
            current_extent: extent(current),
            min_image_extent: extent(min),
            max_image_extent: extent(max),
            ..vk::SurfaceCapabilitiesKHR::default()
        }
    }

    /// The pixels of an extent, for comparing.
    fn pixels(extent: Option<vk::Extent2D>) -> Option<(u32, u32)> {
        extent.map(|e| (e.width, e.height))
    }

    /// A surface's images are BGRA8 wherever it offers that, whatever it lists first, and 10 bits a
    /// channel where it offers no BGRA8, as an X11 window's of a screen of 30 bits; a surface that
    /// offers neither in the colour space the compositor reads as sRGB gets no swapchain
    #[test]
    fn a_surface_of_10_bits_alone_is_drawn_into_at_10_bits() {
        use vk::{ColorSpaceKHR as C, Format as F};
        let of = |offered: &[(F, C)]| {
            let offered: Vec<_> = (offered.iter())
                .map(|&(format, color_space)| vk::SurfaceFormatKHR {
                    format,
                    color_space,
                })
                .collect();
            format_of(&offered)
        };
        let (bgra, bgr10, rgb10) = (
            F::B8G8R8A8_UNORM,
            F::A2R10G10B10_UNORM_PACK32,
            F::A2B10G10R10_UNORM_PACK32,
        );
        let srgb = C::SRGB_NONLINEAR;
        assert!(of(&[(bgr10, srgb), (F::B8G8R8A8_SRGB, srgb), (bgra, srgb)]) == Some(bgra));
        assert!(of(&[(bgr10, srgb)]) == Some(bgr10));
        assert!(of(&[(rgb10, srgb)]) == Some(rgb10));
        assert!(of(&[(bgra, C::HDR10_ST2084_EXT), (bgr10, C::HDR10_ST2084_EXT)]).is_none());
        assert!(of(&[(F::B8G8R8A8_SRGB, srgb)]).is_none());
    }

    /// MAILBOX where the surface offers it, else FIFO_LATEST_READY where the surface offers it and
    /// the device enabled it, else FIFO; never a mode that tears
    #[test]
    fn mailbox_is_taken_where_offered_then_fifo_latest_ready_then_fifo() {
        use vk::PresentModeKHR as M;
        const LATEST: M = FIFO_LATEST_READY;
        for latest_ready in [false, true] {
            let of = |modes: &[M]| present_mode_name(present_mode(modes, latest_ready));
            assert_eq!(of(&[M::IMMEDIATE, LATEST, M::FIFO, M::MAILBOX]), "MAILBOX");
            assert_eq!(of(&[M::FIFO, M::FIFO_RELAXED, M::IMMEDIATE]), "FIFO");
            assert_eq!(of(&[M::FIFO]), "FIFO");
            let offered = of(&[M::IMMEDIATE, M::FIFO, M::FIFO_RELAXED, LATEST]);
            let expected = ["FIFO", "FIFO_LATEST_READY"][usize::from(latest_ready)];
            assert_eq!(offered, expected, "enabled: {latest_ready}");
        }
        assert!(shows_newest(M::MAILBOX) && shows_newest(LATEST) && !shows_newest(M::FIFO));
    }

    /// The images take the input attachment usage where the surface lists it, and not where it
    /// does not; never a usage the surface does not list, nor one the swapchain does not ask
    #[test]
    fn the_images_take_the_input_attachment_usage_where_the_surface_lists_it() {
        use vk::ImageUsageFlags as U;
        // The usage taken of a surface listing `listed`, as bits: ash builds its flags without
        // `Debug`.
        let taken = |listed: U| {
            let caps = vk::SurfaceCapabilitiesKHR {
                supported_usage_flags: listed,
                ..vk::SurfaceCapabilitiesKHR::default()
            };
            image_usage(&caps).as_raw()
        };
        let plain = U::COLOR_ATTACHMENT | U::TRANSFER_SRC | U::TRANSFER_DST | U::SAMPLED;
        let input = U::INPUT_ATTACHMENT;
        assert_eq!(taken(plain), plain.as_raw());
        assert_eq!(taken(plain | input), (plain | input).as_raw());
        assert_eq!(taken(plain | input | U::STORAGE), (plain | input).as_raw());
        let least = U::COLOR_ATTACHMENT;
        assert_eq!(taken(least), least.as_raw());
        assert_eq!(taken(least | input), (least | input).as_raw());
    }

    /// A present is known complete once an image presented at it or after it is taken again, and
    /// with it every present before it; a swapchain whose last present is known complete goes
    #[test]
    fn a_present_is_known_complete_once_a_later_image_is_taken_again() {
        let mut p = Presents::default();
        assert!(p.done(0), "a swapchain that presented nothing goes at once");
        let old_last = [p.make(), p.make(), p.make()][2];
        let new_first = p.make();
        assert!(!p.done(old_last));
        p.taken_again(0);
        assert!(!p.done(old_last), "an image never presented tells nothing");
        p.taken_again(new_first);
        assert!(p.done(old_last) && p.done(new_first));
        p.taken_again(1);
        assert!(
            p.done(new_first),
            "an older present taken again does not move it back"
        );
        let later = p.make();
        assert!(!p.done(later));
        p.idle();
        assert!(p.done(later), "the queue waited idle");
    }

    #[test]
    fn a_fifo_window_on_windows_asks_for_two_images_and_others_for_a_spare() {
        let asked = |min, max, newest, windows| {
            let caps = vk::SurfaceCapabilitiesKHR {
                min_image_count: min,
                max_image_count: max,
                ..vk::SurfaceCapabilitiesKHR::default()
            };
            images_for(&caps, newest, windows)
        };
        assert_eq!(asked(2, 64, false, true), 2, "FIFO on Windows");
        assert_eq!(asked(1, 0, false, true), 2, "one image would tear or stall");
        assert_eq!(asked(3, 0, false, true), 3, "the fewest the surface takes");
        assert_eq!(asked(2, 0, false, false), 3, "FIFO elsewhere");
        assert_eq!(asked(3, 0, false, false), 4, "a spare past the fewest");
        for windows in [false, true] {
            assert_eq!(
                asked(2, 0, true, windows),
                4,
                "MAILBOX and FIFO_LATEST_READY"
            );
        }
        assert_eq!(asked(2, 3, true, false), 3, "the most the surface takes");
    }

    /// A surface with a size of its own (X11's) gives the swapchain that size, whatever the
    /// window's, which can be a step behind it during a resize
    #[test]
    fn a_surface_of_its_own_size_sizes_the_swapchain() {
        let x11 = caps((800, 600), (800, 600), (800, 600));
        assert_eq!(pixels(extent_for((1024, 768), &x11)), Some((800, 600)));
        assert_eq!(pixels(extent_for((800, 600), &x11)), Some((800, 600)));
    }

    /// A surface with no size of its own (Wayland's) takes the window's, within its limits
    #[test]
    fn a_surface_without_a_size_takes_the_windows_within_its_limits() {
        let wayland = caps((u32::MAX, u32::MAX), (1, 1), (16384, 16384));
        assert_eq!(pixels(extent_for((1024, 768), &wayland)), Some((1024, 768)));
        assert_eq!(
            pixels(extent_for((20000, 768), &wayland)),
            Some((16384, 768))
        );
        assert_eq!(
            pixels(extent_for((u64::MAX, 1), &wayland)),
            Some((16384, 1))
        );
        let small = caps((u32::MAX, u32::MAX), (64, 64), (4096, 4096));
        assert_eq!(pixels(extent_for((10, 5000), &small)), Some((64, 4096)));
    }

    /// A window's draws wait for their turn with FIFO alone, where the device waits for a present
    /// to show, and on macOS never
    #[test]
    fn a_window_s_draws_take_turns_with_fifo_and_not_on_macos() {
        let (fifo, mailbox) = (vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX);
        assert_eq!(takes_turns(fifo, true), !cfg!(target_os = "macos"));
        assert!(!takes_turns(fifo, false));
        assert!(!takes_turns(mailbox, true));
        assert!(!takes_turns(FIFO_LATEST_READY, true));
    }

    /// A refresh of the screens below, in nanoseconds.
    const REFRESH: u64 = 16_000_000;

    /// A second, in nanoseconds.
    const SECOND: u64 = 1_000_000_000;

    /// A window in FIFO that draws as fast as its turns let it, on a screen that takes one frame a
    /// refresh, in order.
    struct Drawing<'a> {
        /// The screen's refresh, and the one the window is told of.
        refresh: u64,
        told: u64,
        /// How long before a refresh the screen takes its frame, and how many refreshes later it
        /// shows it.
        latch: u64,
        later: u64,
        /// The times the screen shows a frame late, and by how much.
        late: &'a [(u64, u64)],
        /// From 20 s on, a pause before every fourth frame.
        pause: u64,
        /// Each fiftieth draw takes longer than a refresh.
        slow: bool,
        span: u64,
    }

    /// Nothing late, nothing slow.
    const PLAIN: Drawing<'static> = Drawing {
        refresh: REFRESH,
        told: REFRESH,
        latch: 0,
        later: 0,
        late: &[],
        pause: 0,
        slow: false,
        span: 40 * SECOND,
    };

    impl Drawing<'_> {
        /// When each frame was drawn, and the refresh it shows at.
        fn frames(&self) -> Vec<(u64, u64)> {
            let (mut turn, clock) = (Turn::default(), std::cell::Cell::new(1));
            let mut frames: Vec<(u64, u64)> = Vec::new();
            while clock.get() < self.span {
                let shows = |number: u64, timeout: u64| {
                    let at = frames[usize::try_from(number).expect("few frames") - 1].1;
                    let late = |&&(when, _): &&(u64, u64)| (at..at + self.refresh).contains(&when);
                    let shown = at + self.late.iter().find(late).map_or(0, |&(_, by)| by);
                    let there = shown <= clock.get() + timeout;
                    clock.set(if there {
                        shown.max(clock.get())
                    } else {
                        clock.get() + timeout
                    });
                    Ok(there)
                };
                if clock.get() > 20 * SECOND && frames.len() % 4 == 3 {
                    clock.set(clock.get() + self.pause);
                }
                if !turn.wait(frames.len() as u64, self.told, || clock.get(), shows) {
                    continue;
                }
                let drawn = clock.get();
                // The draw, up to its present.
                let slow = self.slow && frames.len() % 50 == 49;
                clock.set(drawn + if slow { 20_000_000 } else { 2_000_000 });
                let taken = (clock.get() + self.latch).next_multiple_of(self.refresh);
                let after = frames.last().map_or(0, |&(_, shown)| shown + self.refresh);
                frames.push((drawn, (taken + self.later * self.refresh).max(after)));
            }
            frames
        }
    }

    /// The refreshes in which none of `frames` came to the screen, between the first and the last.
    fn lost(frames: &[(u64, u64)], refresh: u64) -> u64 {
        (frames.windows(2))
            .map(|w| (w[1].1 - w[0].1) / refresh - 1)
            .sum()
    }

    /// The frames of `frames` drawn from `from` seconds until `to`, each as how long before its
    /// refresh it was drawn.
    fn ages(frames: &[(u64, u64)], from: u64, to: u64) -> Vec<u64> {
        let within = |&&(drawn, _): &&(u64, u64)| (from * SECOND..to * SECOND).contains(&drawn);
        let ages: Vec<u64> = (frames.iter().filter(within))
            .map(|&(drawn, shown)| shown - drawn)
            .collect();
        assert!(ages.len() > 100, "{}", ages.len());
        ages
    }

    /// Where a frame presented as the last one shows is on the screen at the next refresh, a
    /// window in FIFO draws each frame two refreshes before it shows, and once 16 s of them have
    /// shown in step, one, and loses no refresh; and a window with nothing new to draw for a while
    /// takes no frame for a late one
    #[test]
    fn a_fifo_window_draws_its_next_frame_as_the_last_one_shows() {
        let frames = PLAIN.frames();
        assert_eq!(lost(&frames, REFRESH), 0);
        assert!(ages(&frames, 1, 16).iter().all(|&age| age == 2 * REFRESH));
        assert!(ages(&frames, 17, 40).iter().all(|&age| age == REFRESH));
        let pause = 3 * REFRESH;
        let frames = Drawing { pause, ..PLAIN }.frames();
        assert!(ages(&frames, 17, 40).iter().all(|&age| age <= REFRESH));
    }

    /// Where such a frame would show a refresh late, the window has two waiting: it loses two
    /// refreshes each time it tries one, and it tries less and less often
    #[test]
    fn a_fifo_window_keeps_two_frames_waiting_where_one_shows_late() {
        let late = Drawing { later: 1, ..PLAIN };
        assert_eq!(lost(&late.frames(), REFRESH), 2, "two at 16 s");
        let span = 100 * SECOND;
        let frames = Drawing { span, ..late }.frames();
        assert_eq!(lost(&frames, REFRESH), 4, "and two 32 s later");
        assert!(ages(&frames, 60, 98).iter().all(|&age| age == 2 * REFRESH));
    }

    /// A screen that shows a frame a little late every few seconds, as mutter does (its times in a
    /// run at 120 Hz on an RTX 5080 Laptop GPU), keeps two frames waiting and loses no refresh; one
    /// that does after a long time in step loses one, and has two waiting from then on
    #[test]
    fn a_fifo_window_keeps_two_frames_waiting_where_some_show_a_little_late() {
        let mutter = Drawing {
            refresh: 8_333_333,
            told: 8_333_333,
            latch: 5_000_000,
            ..PLAIN
        };
        let late = [
            (1_650_000_000, 1_930_000),
            (10_190_000_000, 1_790_000),
            (18_730_000_000, 1_880_000),
            (27_270_000_000, 1_880_000),
            (35_810_000_000, 2_570_000),
        ];
        let frames = Drawing {
            late: &late,
            ..mutter
        }
        .frames();
        assert_eq!(lost(&frames, mutter.refresh), 0);
        let one = |ages: &[u64]| ages.iter().all(|&age| age <= mutter.refresh);
        let two = |ages: &[u64]| ages.iter().all(|&age| age > mutter.refresh);
        assert!(two(&ages(&frames, 1, 39)));
        let frames = Drawing {
            late: &late[3..],
            ..mutter
        }
        .frames();
        assert_eq!(lost(&frames, mutter.refresh), 1);
        assert!(one(&ages(&frames, 17, 27)));
        assert!(two(&ages(&frames, 28, 39)));
    }

    /// The small differences between a screen's refreshes as KWin's answers tell them (0.3 ms at
    /// the 99th percentile) are in step: the window goes to one frame waiting all the same
    #[test]
    fn a_fifo_window_takes_a_small_difference_for_no_late_frame() {
        let late: Vec<(u64, u64)> = (1..40).map(|s| (s * SECOND, 300_000)).collect();
        let frames = Drawing {
            late: &late,
            ..PLAIN
        }
        .frames();
        assert_eq!(lost(&frames, REFRESH), 0);
        assert!(ages(&frames, 17, 40).iter().all(|&age| age <= REFRESH));
    }

    /// A frame drawn late now and then, as one whose pipeline compiles, is no sign of the window
    /// system's: the window keeps one frame waiting after it
    #[test]
    fn a_fifo_window_keeps_one_frame_waiting_after_a_slow_draw() {
        let frames = Drawing {
            slow: true,
            ..PLAIN
        }
        .frames();
        let ages = ages(&frames, 17, 40);
        let old = ages.iter().filter(|&&age| age > REFRESH).count();
        assert!(
            old <= 2 * (ages.len() / 50 + 1),
            "{old} of {}: but for the slow draw and the next",
            ages.len()
        );
    }

    /// A screen that refreshes less often than the window was told, which the frames themselves
    /// show, comes to one frame waiting as another does
    #[test]
    fn a_fifo_window_learns_its_screen_s_refresh_from_its_frames() {
        let told = REFRESH / 2;
        let frames = Drawing { told, ..PLAIN }.frames();
        assert_eq!(lost(&frames, REFRESH), 0);
        assert!(ages(&frames, 1, 16).iter().all(|&age| age == 2 * REFRESH));
        assert!(ages(&frames, 17, 40).iter().all(|&age| age == REFRESH));
    }

    /// Where one frame waiting did well for four times as long as it was asked to show in step, a
    /// late frame costs no longer wait than the first time
    #[test]
    fn a_fifo_window_forgets_an_old_late_frame() {
        let mut turn = Turn::default();
        for (steady, need) in [(16, 32), (32, 64), (63, 64), (256, 16), (16, 32)] {
            turn.steady = steady * SECOND;
            turn.out_of_step();
            assert_eq!((turn.steady, turn.needed()), (0, need * SECOND));
        }
        for _ in 0..8 {
            turn.steady = turn.needed();
            turn.out_of_step();
        }
        assert_eq!(turn.needed(), STEADY_FOR_AT_MOST);
    }

    /// A draw waits for no present of a swapchain before its own, for one that does not show no
    /// longer than [`WAIT_NS`], and for one it cannot wait for not at all. While none shows, two
    /// frames wait at most: the draws after them present nothing, and the first after one showed
    /// goes on
    #[test]
    fn a_fifo_window_presents_nothing_more_while_its_frames_do_not_show() {
        // One frame waits.
        let mut turn = Turn {
            steady: STEADY_FOR,
            tells: true,
            ..Turn::default()
        };
        let clock = std::cell::Cell::new(0);
        let asked = std::cell::RefCell::new(Vec::new());
        let wait = |turn: &mut Turn, made, answer| {
            asked.borrow_mut().clear();
            let shows = |number, timeout: u64| {
                asked.borrow_mut().push(number);
                clock.set(clock.get() + timeout);
                answer
            };
            let goes_on = turn.wait(made, REFRESH, || clock.get(), shows);
            (goes_on, asked.borrow().clone())
        };
        let none = Vec::new();
        turn.begin(3);
        assert_eq!(wait(&mut turn, 3, Ok(false)), (true, none.clone()));
        let (goes_on, calls) = wait(&mut turn, 4, Ok(false));
        assert_eq!((goes_on, calls[0], clock.get()), (true, 4, WAIT_NS));
        for n in 2..5 {
            let (goes_on, calls) = wait(&mut turn, 5, Ok(false));
            assert_eq!((goes_on, calls[0], clock.get()), (false, 5, n * WAIT_NS));
        }
        assert_eq!(wait(&mut turn, 5, Ok(true)), (true, vec![5]), "it shows");
        let gone = Err(vk::Result::ERROR_SURFACE_LOST_KHR);
        assert_eq!(wait(&mut turn, 6, gone), (true, vec![6]));
        assert_eq!(wait(&mut turn, 6, gone), (true, none));
        // Two may wait where the refresh is not known, and no more.
        assert!(turn.wait(
            7,
            0,
            || clock.get(),
            |number, _| panic!("waited for {number}"),
        ));
        let shows = |number: u64, timeout: u64| {
            assert_eq!(number, 7);
            clock.set(clock.get() + timeout);
            Ok(false)
        };
        // However long.
        for _ in 0..60 {
            assert!(!turn.wait(8, 0, || clock.get(), shows));
        }
    }

    /// Until the driver tells of a present shown, no draw waits and each may present, a remake's
    /// too, however many wait to show. Each asks after the oldest, as the last but one of a full
    /// queue may never be on the screen by a draw. Once one was told shown, the draws wait
    #[test]
    fn a_fifo_window_s_draws_wait_only_once_the_driver_has_told_of_a_frame_shown() {
        let mut turn = Turn::default();
        let clock = std::cell::Cell::new(5);
        // The driver tells of the presents up to `told` as shown.
        let wait = |turn: &mut Turn, made, told| {
            let shows = |number, timeout: u64| {
                clock.set(clock.get() + timeout);
                Ok(number <= told)
            };
            turn.wait(made, REFRESH, || clock.get(), shows)
        };
        for made in 0..200 {
            assert!(wait(&mut turn, made, 0), "{made}");
        }
        turn.begin(200);
        assert!(wait(&mut turn, 200, 200), "none of its own yet");
        for made in 201..204 {
            assert!(wait(&mut turn, made, 200), "{made}");
        }
        assert!(!turn.tells() && clock.get() == 5, "no wait");
        assert!(!wait(&mut turn, 204, 201), "two frames wait behind it");
        assert!(turn.tells() && clock.get() == 5 + WAIT_NS);
        assert!(wait(&mut turn, 204, 203));
        assert_eq!(turn.shown(), 203);
        // It has told: the next swapchain's draws wait too.
        turn.begin(204);
        assert!(wait(&mut turn, 205, 204), "one frame waits");
        assert!(!wait(&mut turn, 206, 204));
        // A present that cannot be waited for ends no window's draws.
        let mut turn = Turn::default();
        let gone = |_, _| Err(vk::Result::ERROR_SURFACE_LOST_KHR);
        assert!(turn.wait(2, REFRESH, || clock.get(), gone) && !turn.tells());
    }

    /// Limits the wrong way round give the smallest the surface allows, not a panic
    #[test]
    fn crossed_limits_give_the_smallest() {
        let crossed = caps((u32::MAX, u32::MAX), (100, 100), (50, 50));
        assert_eq!(pixels(extent_for((10, 1000), &crossed)), Some((100, 100)));
    }

    /// A surface with no pixels for now (a minimized window's may say 0×0) makes no swapchain:
    /// the draw is tried again
    #[test]
    fn a_surface_without_pixels_makes_no_swapchain() {
        let minimized = caps((0, 0), (0, 0), (0, 0));
        assert_eq!(pixels(extent_for((1024, 768), &minimized)), None);
        let flat = caps((u32::MAX, u32::MAX), (0, 0), (0, 4096));
        assert_eq!(pixels(extent_for((1024, 768), &flat)), None);
    }

    /// The window system's answers to the takes of one draw, in order: the last answers every
    /// take after it. What it gives back: each take's timeout.
    fn takes(
        answers: &[Result<(u32, bool), vk::Result>],
    ) -> (Result<(u32, bool), vk::Result>, Vec<u64>) {
        takes_of(answers, 0)
    }

    /// [`takes`], each call taking `call_ns` of the clock the take reads.
    fn takes_of(
        answers: &[Result<(u32, bool), vk::Result>],
        call_ns: u64,
    ) -> (Result<(u32, bool), vk::Result>, Vec<u64>) {
        let asked = std::cell::RefCell::new(Vec::new());
        let taken = take_image(
            |timeout| {
                let mut asked = asked.borrow_mut();
                let answer = answers[asked.len().min(answers.len() - 1)];
                asked.push(timeout);
                answer
            },
            || asked.borrow().len() as u64 * call_ns,
        );
        (taken, asked.into_inner())
    }

    /// Where the presentation engine has no image free, the take waits for one in the window
    /// system, a call at a time, and the draw goes on with the first one given back
    #[test]
    fn a_take_waits_in_the_window_system_for_the_next_image() {
        let none = Err(vk::Result::NOT_READY);
        let late = Err(vk::Result::TIMEOUT);
        let (taken, asked) = takes(&[none, late, late, Ok((2, false))]);
        assert_eq!(taken, Ok((2, false)));
        assert_eq!(asked, [TAKE_NS; 4]);
    }

    /// Where no image comes within the wait, the draw is tried again: the take stops after
    /// `WAIT_NS` of calls, answering the last call's timeout
    #[test]
    fn a_take_with_no_image_in_the_wait_gives_a_retry() {
        for none in [vk::Result::TIMEOUT, vk::Result::NOT_READY] {
            let (taken, asked) = takes(&[Err(none)]);
            assert_eq!(taken, Err(none));
            assert_eq!(asked.len() as u64, WAIT_NS.div_ceil(TAKE_NS));
            assert!(asked.iter().all(|&timeout| timeout == TAKE_NS));
        }
    }

    /// A window system that returns from each call later than asked, as NVIDIA's does
    /// ([`TAKE_NS`]), is asked until `WAIT_NS` of the clock has passed, not `WAIT_NS / TAKE_NS`
    /// times
    #[test]
    fn a_take_ends_once_its_wait_has_passed_on_the_clock() {
        let (taken, asked) = takes_of(&[Err(vk::Result::TIMEOUT)], 4 * TAKE_NS);
        assert_eq!(taken, Err(vk::Result::TIMEOUT));
        assert_eq!(asked.len() as u64, WAIT_NS.div_ceil(4 * TAKE_NS));
        let (taken, asked) = takes_of(&[Err(vk::Result::TIMEOUT), Ok((1, false))], 4 * TAKE_NS);
        assert_eq!((taken, asked.len()), (Ok((1, false)), 2));
    }

    /// An image, a suboptimal one included, and every other answer end the take at once
    #[test]
    fn a_take_answers_anything_but_a_wait_at_once() {
        for answer in [
            Ok((1, false)),
            Ok((0, true)),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR),
            Err(vk::Result::ERROR_SURFACE_LOST_KHR),
            Err(vk::Result::ERROR_DEVICE_LOST),
        ] {
            let (taken, asked) = takes(&[answer]);
            assert_eq!(taken, answer);
            assert_eq!(asked, [TAKE_NS]);
        }
    }

    /// A window system as a remake meets it ([`Remaking`]), where nothing tells that a retired
    /// swapchain's presents are complete (a device without present fences, the window drawing
    /// nothing new): its swapchains are numbers, and its create keeps Vulkan's rule that a window
    /// with a swapchain, a retired one included, refuses a create with no `oldSwapchain`
    #[derive(Default)]
    struct Window {
        /// Whether the surface has pixels for now.
        pixels: bool,
        /// Whether the create refuses (as for want of memory).
        refusing: bool,
        /// The swapchains the window has: made and not destroyed.
        live: Vec<u32>,
        /// The current swapchain.
        current: Option<u32>,
        /// Whether it is stale.
        stale: bool,
        /// The retired swapchains.
        retired: Vec<u32>,
        /// Each create's `oldSwapchain`.
        creates: Vec<Option<u32>>,
        /// The last swapchain made.
        made: u32,
    }

    impl Remaking for Window {
        type Chain = u32;

        fn take_current(&mut self) -> Option<u32> {
            self.current.take()
        }

        fn has_retired(&self) -> bool {
            !self.retired.is_empty()
        }

        fn end_retired(&mut self) {
            for chain in std::mem::take(&mut self.retired) {
                self.live.retain(|&c| c != chain);
            }
        }

        fn make(&mut self, old: Option<&u32>) -> Result<u32, Unmade> {
            if !self.pixels {
                return Err(Unmade::Unasked(Refused("no pixels for now".to_owned())));
            }
            self.creates.push(old.copied());
            let refusal = if old.is_none() && !self.live.is_empty() {
                Some(vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR)
            } else {
                self.refusing
                    .then_some(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
            };
            if let Some(result) = refusal {
                return Err(Unmade::Asked(refused("vkCreateSwapchainKHR", result)));
            }
            self.made += 1;
            self.live.push(self.made);
            Ok(self.made)
        }

        fn retire(&mut self, chain: u32) {
            self.retired.push(chain);
        }

        fn set_current(&mut self, chain: Option<u32>, stale: bool) {
            self.current = chain;
            self.stale = stale;
        }
    }

    /// A window whose first swapchain is made, its surface with pixels.
    fn window() -> Window {
        let mut w = Window {
            pixels: true,
            ..Window::default()
        };
        assert_eq!(remake(&mut w), Ok(()));
        assert_eq!((w.current, &w.creates[..]), (Some(1), &[None][..]));
        w
    }

    /// A make refused before the create (a surface with no pixels for now) keeps the old
    /// swapchain current and stale, so the next make hands it over as `oldSwapchain`: retired
    /// there, it stayed the window's, and every later create, with none to hand over, was refused
    /// (`VK_ERROR_NATIVE_WINDOW_IN_USE_KHR`), the window keeping its last frame for good
    #[test]
    fn a_make_refused_before_the_create_keeps_the_old_swapchain_to_hand_over() {
        let mut w = window();
        w.pixels = false;
        for _ in 0..3 {
            assert!(remake(&mut w).is_err());
            assert_eq!((w.current, w.stale), (Some(1), true));
            assert!(w.retired.is_empty());
        }
        assert_eq!(w.creates, [None], "no create was asked");
        w.pixels = true;
        assert_eq!(remake(&mut w), Ok(()));
        assert_eq!(w.creates, [None, Some(1)]);
        assert_eq!(
            (w.current, w.stale, &w.retired[..]),
            (Some(2), false, &[1][..])
        );
    }

    /// A refused create retires the old swapchain all the same, and a retired swapchain is the
    /// window's until it is destroyed: the next make, with none to hand over, destroys the
    /// retired ones first, so its create is not refused for them
    #[test]
    fn a_make_after_a_refused_create_ends_the_retired_swapchains_first() {
        let mut w = window();
        w.refusing = true;
        let out_of_memory = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        assert_eq!(
            remake(&mut w),
            Err(refused("vkCreateSwapchainKHR", out_of_memory))
        );
        assert_eq!(
            (w.current, &w.retired[..], &w.live[..]),
            (None, &[1][..], &[1][..])
        );
        w.refusing = false;
        assert_eq!(remake(&mut w), Ok(()));
        assert_eq!(w.creates, [None, Some(1), None]);
        assert_eq!((w.current, &w.live[..]), (Some(2), &[2][..]));
        assert!(w.retired.is_empty());
    }
}
