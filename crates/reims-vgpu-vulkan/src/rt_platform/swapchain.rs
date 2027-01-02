//! A display window's swapchain on the rt platform's device ([`RtSwapchain`]): what reims-vgpu's
//! window sink on the rt platform presents through. It follows rt's presenting contract (rt's
//! guide, "Presenting"): the swapchain, the surface, the acquires, the presents and their pacing
//! are ours, and rt renders into the swapchain's images, each a drawable texture of rt's
//! (`Device::new_drawable_texture`) on the process's one device. Nothing is exported, imported or
//! copied.
//!
//! **What it shares with the Vulkan platform's swapchain** (`crate::swapchain`, whose module doc
//! has the reasons and the measurements): the surface's checks and its images' format
//! ([`format_of`]), the present mode ([`present_mode`]) and the images asked for
//! ([`images_for`]), their usage ([`image_usage`]), the size ([`extent_for`]), the take of an
//! image in calls of 1 ms for up to 33 ms ([`take_image`]), the wait for its fence, the remake that
//! hands the old swapchain over as `oldSwapchain` ([`remake`]), the retired swapchains destroyed
//! once their presents are known complete, from present fences or Vulkan's rules ([`Presents`],
//! [`Fences`]), and the one lock every call into the window system runs under ([`WSI`]), which the
//! two platforms' windows share.
//!
//! **Which window systems the device presents to** is asked before a display's window opens, of a
//! window the asker makes for the question and never shows ([`RtSwapchain::presents_to`]): a
//! surface of it is made and asked what a swapchain asks of a window's surface ([`presents`]),
//! then destroyed. On Linux the windows open through a window system whose windows the device's
//! queue family presents to (reims-vgpu-window's choice), since a window whose surface it does not
//! present to gets no swapchain and stays empty.
//!
//! **The present mode is logged** at info at the first swapchain made, with the images asked
//! for and the images made; a later make logs it again only where its counts differ from the
//! last line's. Which mode a window presents with depends on what its surface offers, and no
//! other line says it.
//!
//! **Each frame, in rt's order.** With FIFO, the draw's turn ([`RtSwapchain::wait_turn`];
//! `crate::swapchain`'s module doc, "The queue in FIFO"). The take of an image with a fence
//! ([`RtSwapchain::acquire_deferred`], or with its wait in [`RtSwapchain::acquire`]); the fence
//! waited for and `drawable_acquired`, rt's part of `nextDrawable`, which moves the image to its
//! home layout in the upload of rt's next submission ([`RtSwapchain::wait_ready`]); the display's
//! encoders into the image's texture, which a draw may record before that wait too (below);
//! `present_drawable` with the image's binary semaphore ([`RtSwapchain::encode_ready`]), before
//! the commit; the commit; `wait_until_scheduled`; and, where the command buffer did not end
//! without running, `vkQueuePresentKHR` on rt's presenting queue (`Device::with_present_queue`),
//! waiting on the semaphore ([`RtSwapchain::present`]). A command buffer that ends without running
//! signals nothing: nothing is presented, and the swapchain is made again (rt's guide, "Known gaps
//! of presenting"). An image taken for a frame that then encodes nothing, or whose fence did not
//! signal in time, stays taken (pending its fence, or held with its `drawable_acquired` made) for
//! the next draw, which waits for a pending one's fence before it encodes: while the compositor
//! holds an image, one frame is encoded and dropped, not one a draw.
//!
//! **Recording before the image is there.** rt lets commands be recorded into a drawable's
//! texture before its `drawable_acquired`, but every command buffer that uses the texture must be
//! committed after that call, the presenting one or not, and the CPU's copies into and out of the
//! texture follow it too. rt does not refuse one committed before it, which could run while the
//! compositor still reads the image. So the two are two types: a take without its wait gives an
//! [`Early`] frame, whose texture ([`RtSwapchain::early_texture`]) is for recording alone, and
//! [`RtSwapchain::wait_ready`] alone makes a [`Frame`] of it, once `drawable_acquired` is made.
//! A present asks for the [`Frame`], and what records into an early one's texture keeps its
//! command buffer to itself until it is shown the [`Frame`] (`reims-vgpu`'s `graphics/sink.rs`,
//! `ScanoutDraw::still_shown`). A command buffer of other work may be committed at any time.
//!
//! **Behind the screen.** A window that draws faster than the screen shows is made to wait by the
//! window system: for an image in `vkAcquireNextImageKHR` (KWin, 6 ms of a refresh on an RTX 5080
//! Laptop GPU, 15 ms on an Iris Xe) or for its turn in `vkQueuePresentKHR` (sway, 15 ms on a Radeon
//! 780M), where a window that does not is held for under 0.7 ms in both (**measured** in FIFO on a
//! 60 Hz output, 2026-12-22, jobs 111358, 111442 and 111443). So the time
//! spent in the last present's call and in this take's says which it is ([`RtSwapchain::behind`]).
//!
//! What such a window lacks is time between its image's fence and the screen's latch of the frame
//! drawn into it. A phone's screen gives an image back as it latches the next frame, and the fence
//! signals only as that frame is shown, up to a refresh later. With N images the frame's own latch
//! is N - 1 refreshes after that take, so N - 1 refreshes less the fence's delay must hold all that
//! comes after the fence: 8.7 ms at 120 Hz with three images and a fence 8 ms late. Where the wait
//! comes first, that is the encode, the submission and the frame's GPU work, and a frame that takes
//! a little longer is latched a refresh late. So a draw behind the screen encodes in the wait
//! instead, which leaves the submission and the GPU work: it waits in steps of [`TAKE_NS`]
//! ([`RtSwapchain::there_soon`]) and encodes between them each frame the display shows anew
//! (`reims-vgpu`'s `graphics/sink.rs`, "A frame encoded ahead"). A window held for as long as an
//! encode takes, or longer, has that time to spare, and waits, then encodes.
//!
//! **The presenting queue** is the one queue rt submits all its work on, on every device, under
//! the lock every submission of rt's takes: a present holds rt's submissions while it runs, and
//! they run after it. A present takes [`WSI`] before it. No present goes on any other queue, and
//! the library takes no queue of rt's device: a present on a second queue of the family rt
//! submits on lost the device on GTX 10-series cards (docs/lessons.md). The test
//! `presents_stay_on_rt_s_one_queue` (the crate's `tests/one_queue.rs`) fails at a call of either
//! anywhere but this module's present and the VA-API arm's own device.
//!
//! **When a frame showed** ([`RtSwapchain::shown`]) is told for the last few presents whose showing
//! ended a draw's wait for its turn, for reims-vgpu's record of late frames
//! (`graphics::late_frames`), as are the times of the last present's call
//! ([`RtSwapchain::last_present`]).
//!
//! **Its calls are timed** for the host's summary, where it counts them
//! ([`super::window_times`]): each `vkAcquireNextImageKHR` call and each `vkQueuePresentKHR` call,
//! each present's wait before its call for rt's lock of the presenting queue, and each
//! `vkCreateSwapchainKHR` call.
//!
//! **Destroying a swapchain** (rt's guide, "Destroying a swapchain"). Every command buffer that
//! drew into or presented one of its images has completed, and so has each of its presents (above):
//! until then it is kept, looked at as each image is taken. An image taken and not presented since, its `drawable_acquired`
//! made (a frame that encoded nothing), has had a command buffer with commands committed after
//! that call complete, which carried its move home: the retire commits a clear of the image on an
//! rt command queue of the swapchain's own, whose work rt submits on its one queue as it does all
//! its work, and waits for it ([`RtSwapchain::settle_acquired`]). Then its images' textures go,
//! then their semaphores and the swapchain. The clear is on the device's list
//! of command buffers in flight from before its commit until the wait returns, so a loss's lines
//! name it, with the swapchain image it renders (`super::fault`'s docs, "The command buffers in
//! flight"), outside the commit order the platform's own indices go back by.
//!
//! **Without present fences** (no `swapchainMaintenance1` on the device), a retired swapchain's
//! last present is known complete from Vulkan's rules alone, and where it is not in time, the
//! swapchain waits for the presenting queue to idle ([`RtSwapchain::wait_idle`]): it submits no
//! batch with a fence of its own inside `with_present_queue`, and waits for the fence with the lock
//! let go of. Vulkan signals such a fence once all work submitted to the queue before it has
//! completed (`vkQueueSubmit`), as `vkQueueWaitIdle` waits for a fence on every submission before
//! it. That queue is the runtime's, so the wait waits for rt's submitted work too, but holds the
//! lock of rt's submissions only for the submission: rt's submit thread goes on meanwhile, where
//! `vkQueueWaitIdle` in the lock held it for the whole drain, a stall at a resize or a window's
//! close. The wait ends: rt holds a command buffer that waits for an event's value until a signal
//! of it is submitted, and submits no semaphore wait for it (rt's `encode_wait_for_event`), so
//! submitted work waits on nothing a later submission signals. Where no fence can be made, or the
//! submission is refused, it waits as before, with `vkQueueWaitIdle` inside the lock.
//!
//! **A lost device.** rt makes its device once and recovers none. Once the device is lost
//! (`RtDevice::is_lost`, rt's `Device::loss`: set at rt's own Vulkan call that met the loss, before
//! any of its command buffers ends with the device lost, or at a Vulkan call of the swapchain's
//! that answered `VK_ERROR_DEVICE_LOST`, which the swapchain reports to rt as the device's loss,
//! rt's `Device::report_loss`, so that rt ends the device's work as at a loss it meets itself), the
//! swapchain makes no Vulkan call on it but its end's destroys: no create, take, wait, present or
//! remake, and no clear of rt's at a retire. Every draw answers [`Acquired::Lost`] at once, and a
//! present presents nothing; the window keeps the frame it shows. Vulkan allows any call on a lost
//! device ("It is still legal to call any API command on the device and child objects", the
//! specification's "Lost Device"), and the calls achieve nothing there; Intel's Windows driver for
//! a UHD 630 died of an access violation inside one of them (`vkCreateSwapchainKHR`, retried at
//! every draw for about 6 minutes after the loss, **measured** 2026-11-20). The destroys are the
//! calls the specification still asks for: a lost device's objects stay valid until destroyed, and
//! are destroyed before their device, which rt destroys at the host's let-go of it. None waits
//! first: nothing runs on a lost device any more.

use ash::{khr, vk};
use metal2vulkan_runtime as rt;

use crate::core::long_waits;
use crate::core::num::{ToU64 as _, ToUsize as _};
use crate::core::platform::Handle as _;
use crate::core::platform::os::Clock as _;
use crate::core::present_call;
use crate::core::sync::MutexGuard;
use crate::core::trace;
use crate::swapchain::{
    Acquired, COLOR_SPACE, END_WAIT_NS, Early, Fences, Frame, Present, Presents, PresentsTo,
    RETIRED, Refused, Refusing, Remaking, TAKE_NS, Turn, Unmade, WAIT_NS, WSI, WindowSystem,
    extent_for, format_of, image_usage, images_for, present_mode, present_mode_name, refused,
    remake, shows_newest, take_image, takes_turns,
};

use super::RtObj;
use super::command::RtCommandBuffer;
use super::device::RtDevice;
use super::diag::Point;
use super::fault::{CommittedBy, EncoderKind, EncoderNames, Flight};
use super::texture::{self, RtTexture};
use super::unbuilt::{class, classed, rt_refused};
use super::window_times;

/// The log target.
const TARGET: &str = "reims_vgpu_vulkan::rt_swapchain";

/// The presents whose showing is kept: more than wait at once.
const SEEN: usize = 8;

/// A present the window system took ([`RtSwapchain::last_present`]), its times on rt's host clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Made {
    /// Its number among the window's.
    pub number: u64,
    /// When its call began, with rt's lock of its presenting queue held.
    pub called: u64,
    /// When the call returned.
    pub returned: u64,
}

/// What is known of a present's showing ([`RtSwapchain::shown`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shown {
    /// The driver told of it as a draw waited for it, then, on rt's host clock.
    At(u64),
    /// The driver does not tell, or it had shown when a draw first asked.
    Untold,
    /// A draw may yet wait for it.
    NotYet,
}

/// The call rt's refusals of a drawable's texture and of its acquire are counted under.
const NEXT_DRAWABLE: &str = "nextDrawable";

/// The call rt's refusals of a present are counted under.
const PRESENT_DRAWABLE: &str = "presentDrawable:";

/// A swapchain's clear at its retire of `texture`, an image's taken and not presented
/// ([`RtSwapchain::settle_acquired`]), as the device's list of command buffers in flight holds it
/// (`super::fault`'s docs, "The command buffers in flight"): a command buffer of the host's own,
/// committed now, outside the commit order, of one render pass into the image, a window's
/// swapchain image.
fn retire_clear(texture: &RtObj<RtTexture>) -> Flight {
    let clear = EncoderNames {
        attachments: vec![(Point::Color(0), texture.named().name())],
        ..EncoderNames::new(EncoderKind::Render).naming_operands(true)
    };
    Flight {
        cb: None,
        part: None,
        by: CommittedBy::SwapchainRetire,
        committed: super::fault::wall_now(),
        encoders: vec![clear],
    }
}

/// Whether queue family `family` of `physical` presents to `surface` as a swapchain over it asks
/// ([`RtSwapchain::new`], and [`RtSwapchain::presents_to`] before any window opens): the surface
/// supports presenting from the family (`vkGetPhysicalDeviceSurfaceSupportKHR`), and offers
/// a format the display draws into ([`format_of`]), which is the answer; why not where it does not.
///
/// # Safety
///
/// `surface` and `physical` are live, of the instance `api` is of.
unsafe fn presents(
    api: &khr::surface::Instance,
    physical: vk::PhysicalDevice,
    family: u32,
    surface: vk::SurfaceKHR,
) -> Result<vk::Format, Refused> {
    // SAFETY: the caller's.
    let presents = unsafe { api.get_physical_device_surface_support(physical, family, surface) }
        .map_err(|e| refused("vkGetPhysicalDeviceSurfaceSupportKHR", e))?;
    if !presents {
        return Err(Refused(format!(
            "queue family {family} does not present to the window's surface"
        )));
    }
    // SAFETY: as above.
    let formats = unsafe { api.get_physical_device_surface_formats(physical, surface) }
        .map_err(|e| refused("vkGetPhysicalDeviceSurfaceFormatsKHR", e))?;
    format_of(&formats).ok_or_else(|| {
        let offered: Vec<i32> = formats.iter().map(|f| f.format.as_raw()).collect();
        Refused(format!(
            "the window's surface offers no format the display draws into in SRGB_NONLINEAR, of \
             its VkFormats {offered:?}"
        ))
    })
}

/// [`RtSwapchain::presents_to`]'s question, on the instance whose commands `entry` and `instance`
/// load: a surface of `system`'s window (`vkCreateWaylandSurfaceKHR` or `vkCreateXlibSurfaceKHR`),
/// [`presents`] of it for queue family `family` of `physical`, then the mode a swapchain over it
/// presents with ([`present_mode`], `latest_ready` as there), and the surface destroyed, whatever
/// the answer. Why not where it does not present, or no surface is made.
///
/// # Safety
///
/// The instance is live, with the window system's surface extension enabled, `physical` is a
/// physical device of it, and `system`'s connection and window are live and used by no other
/// thread during the call.
unsafe fn presents_to_window(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    family: u32,
    latest_ready: bool,
    system: WindowSystem,
) -> Result<PresentsTo, Refused> {
    let surface = match system {
        WindowSystem::Wayland { display, surface } => {
            let info = vk::WaylandSurfaceCreateInfoKHR::default()
                .display(display)
                .surface(surface);
            let made = khr::wayland_surface::Instance::new(entry, instance);
            // SAFETY: the caller's live connection and surface, on the caller's instance.
            unsafe { made.create_wayland_surface(&info, None) }
                .map_err(|e| refused("vkCreateWaylandSurfaceKHR", e))?
        }
        WindowSystem::Xlib { display, window } => {
            let info = vk::XlibSurfaceCreateInfoKHR::default()
                .dpy(display)
                .window(window);
            let made = khr::xlib_surface::Instance::new(entry, instance);
            // SAFETY: the caller's live connection and window, on the caller's instance.
            unsafe { made.create_xlib_surface(&info, None) }
                .map_err(|e| refused("vkCreateXlibSurfaceKHR", e))?
        }
    };
    let api = khr::surface::Instance::new(entry, instance);
    // SAFETY: the surface just made, and the caller's physical device of its instance.
    let answer = unsafe { presents(&api, physical, family, surface) }.and_then(|_| {
        // SAFETY: as above.
        unsafe { api.get_physical_device_surface_present_modes(physical, surface) }
            .map_err(|e| refused("vkGetPhysicalDeviceSurfacePresentModesKHR", e))
    });
    // SAFETY: the surface is this call's, and nothing was made of it.
    unsafe { api.destroy_surface(surface, None) };
    answer.map(|modes| PresentsTo {
        newest: shows_newest(present_mode(&modes, latest_ready)),
    })
}

/// A wait for an image's fence, from its first call on.
struct Waiting {
    /// When it began.
    began: u64,
    /// Its count among the long waits.
    long: long_waits::Began,
}

impl Waiting {
    /// A wait that begins now.
    fn begin() -> Waiting {
        Waiting {
            began: trace::now(),
            long: long_waits::begin(),
        }
    }

    /// What is left of [`WAIT_NS`], in nanoseconds.
    fn left(&self) -> u64 {
        WAIT_NS.saturating_sub(trace::now().saturating_sub(self.began))
    }
}

/// One image of the swapchain.
struct Image {
    /// rt's drawable texture over it.
    texture: RtObj<RtTexture>,
    /// The semaphore its frame's command buffer signals (`present_drawable`), and its present
    /// waits on.
    ready: vk::Semaphore,
    /// The command buffer of its last frame, until the swapchain ends.
    last: Option<rt::CommandBuffer>,
    /// Its last present's number ([`Presents`]), 0 before its first.
    presented: u64,
    /// Its `drawable_acquired` was made and no committed command buffer presented it since: its
    /// move home may be owed to rt's next submission (the module doc, "Destroying a swapchain").
    acquired: bool,
}

/// A swapchain and its images.
struct Chain {
    /// The swapchain.
    raw: vk::SwapchainKHR,
    /// The size in pixels it was made for: the window's.
    size: (u64, u64),
    /// Its images' size in pixels, within the surface's limits ([`extent_for`]).
    extent: (u64, u64),
    /// Its images, by index.
    images: Vec<Image>,
}

impl Chain {
    /// Whether each of its frames has completed. One that failed has: what failed it is the
    /// display's.
    fn frames_ended(&self) -> bool {
        use rt::CommandBufferStatus::{Completed, Error};
        (self.images.iter().filter_map(|i| i.last.as_ref()))
            .all(|last| matches!(last.status(), Completed | Error))
    }

    /// Waits for each of its frames to complete ([`Chain::frames_ended`]).
    fn wait_frames(&self) {
        for last in self.images.iter().filter_map(|i| i.last.as_ref()) {
            let _ = last.wait_until_completed();
        }
    }

    /// The number of its last present, 0 where none was made.
    fn last_present(&self) -> u64 {
        self.images.iter().map(|i| i.presented).max().unwrap_or(0)
    }
}

/// A window's swapchain on the rt platform's device (the module doc), on the window's render
/// thread.
pub struct RtSwapchain {
    /// The device, whose instance the surface is of and whose presenting queue presents.
    device: RtObj<RtDevice>,
    /// rt's logical device's commands.
    vk: ash::Device,
    /// The physical device.
    physical: vk::PhysicalDevice,
    /// `VK_KHR_surface`'s commands.
    surface_api: khr::surface::Instance,
    /// `VK_KHR_swapchain`'s commands.
    swapchain_api: khr::swapchain::Device,
    /// The surface, owned.
    surface: vk::SurfaceKHR,
    /// Its images' format, the first of the display's that the surface offers ([`format_of`]).
    format: vk::Format,
    /// The present mode.
    mode: vk::PresentModeKHR,
    /// The fence each image is taken with.
    fence: vk::Fence,
    /// The swapchain, once made.
    chain: Option<Chain>,
    /// Swapchains retired, kept until nothing uses them.
    retired: Vec<Chain>,
    /// The presents made, and the newest known complete.
    presents: Presents,
    /// The presents' fences, where the device has present fences.
    fences: Option<Fences>,
    /// `VK_KHR_present_wait`'s commands, where the window's draws wait for their turn
    /// ([`takes_turns`]): each present then carries its number.
    present_wait: Option<khr::present_wait::Device>,
    /// When a draw may take its image, where it waits for that.
    turn: Turn,
    /// The last presents whose showing ended a wait ([`Turn::seen`]), each its number and when, on
    /// rt's host clock, at its number's place.
    seen: [(u64, u64); SEEN],
    /// The last present the window system took.
    made: Made,
    /// A refresh of the window's screen, in nanoseconds; 0 where it is not known
    /// ([`RtSwapchain::set_refresh`]).
    refresh: u64,
    /// The swapchain is out of date, or suboptimal: the next draw makes it again.
    stale: bool,
    /// An image taken whose fence has not signalled yet.
    pending: Option<u32>,
    /// An image taken and ready, its `drawable_acquired` made, kept for the next draw.
    held: Option<u32>,
    /// How long the window system held the render thread since the last frame, in nanoseconds: in
    /// its present's call and in each take since (the module doc, "Behind the screen").
    blocked: u64,
    /// The wait for the pending image, where a draw waited for it in steps
    /// ([`RtSwapchain::there_soon`]).
    waiting: Option<Waiting>,
    /// The surface is lost, by the answer of any call that says so: no swapchain will be made of it,
    /// and every draw answers [`Acquired::Failed`], for a new surface.
    lost: bool,
    /// The last making of the swapchain was refused, which was logged: the next refusal is not.
    refusing: bool,
    /// Since when it has been refused with the surface having pixels.
    refused: Refusing,
    /// The surface had pixels when a swapchain was last asked for.
    pixels: bool,
    /// The image counts the last line of its present mode gave: the images asked for and those
    /// made ([`RtSwapchain::make`]).
    told: Option<(u32, usize)>,
    /// The rt command queue a retire commits its clears on ([`RtSwapchain::settle_acquired`]),
    /// made at the first, whose work rt submits on its one queue as it does all its work.
    settling: Option<rt::CommandQueue>,
    /// The fence a wait for the presenting queue to idle submits with no batch and waits for
    /// ([`RtSwapchain::wait_idle`]), made at the first such wait; unsignalled, with nothing
    /// pending on it, between waits.
    drained: Option<vk::Fence>,
}

impl std::fmt::Debug for RtSwapchain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RtSwapchain")
            .field("mode", &self.mode.as_raw())
            .field("size", &self.chain.as_ref().map(|c| c.size))
            .field("stale", &self.stale)
            .finish_non_exhaustive()
    }
}

/// A remake of `swapchain` at `size` pixels ([`remake`]).
struct Remake<'a> {
    /// The swapchain.
    swapchain: &'a mut RtSwapchain,
    /// The window's size in pixels.
    size: (u64, u64),
}

impl Remaking for Remake<'_> {
    type Chain = Chain;

    fn take_current(&mut self) -> Option<Chain> {
        self.swapchain.retire()
    }

    fn has_retired(&self) -> bool {
        !self.swapchain.retired.is_empty()
    }

    fn end_retired(&mut self) {
        self.swapchain
            .end_retired("a swapchain made with none to hand over");
    }

    fn make(&mut self, old: Option<&Chain>) -> Result<Chain, Unmade> {
        let old = old.map_or(vk::SwapchainKHR::null(), |c| c.raw);
        self.swapchain.make(self.size, old)
    }

    fn retire(&mut self, chain: Chain) {
        self.swapchain.retired.push(chain);
        self.swapchain.collect();
    }

    fn set_current(&mut self, chain: Option<Chain>, stale: bool) {
        self.swapchain.chain = chain;
        self.swapchain.stale = stale;
    }
}

impl RtSwapchain {
    /// A swapchain over `surface`, presented on `device`'s presenting queue, made at the first
    /// draw. Refused, with the surface destroyed, where the device's queue family does not
    /// present to the surface, or it offers no format the display draws into ([`format_of`]).
    ///
    /// # Safety
    ///
    /// `surface` is a live surface of `device`'s instance, owned by no one else.
    pub unsafe fn new(
        device: &RtObj<RtDevice>,
        surface: vk::SurfaceKHR,
    ) -> Result<RtSwapchain, Refused> {
        let (entry, instance) = device.instance().raw();
        let surface_api = khr::surface::Instance::new(entry, instance);
        let raw = device.rt().raw();
        let (vk, physical, family) = (
            raw.device.clone(),
            raw.physical_device,
            raw.queue_family_index,
        );
        let swapchain_api = khr::swapchain::Device::new(raw.instance, raw.device);
        let wsi = WSI.lock();
        let destroy = |reason: Refused| {
            // SAFETY: the surface is this call's, and nothing was made of it.
            unsafe { surface_api.destroy_surface(surface, None) };
            reason
        };
        // SAFETY: `surface` and `physical` are live, of one instance.
        let format =
            unsafe { presents(&surface_api, physical, family, surface) }.map_err(destroy)?;
        // SAFETY: as above.
        let modes =
            unsafe { surface_api.get_physical_device_surface_present_modes(physical, surface) }
                .map_err(|e| destroy(refused("vkGetPhysicalDeviceSurfacePresentModesKHR", e)))?;
        let mode = present_mode(&modes, device.has_fifo_latest_ready());
        // SAFETY: a valid create info, on rt's live device.
        let fence = unsafe { vk.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| destroy(refused("vkCreateFence", e)))?;
        drop(wsi);
        let fences = device.has_present_fences().then(Fences::default);
        let waits = takes_turns(mode, device.has_present_wait());
        let present_wait = waits.then(|| {
            let raw = device.rt().raw();
            khr::present_wait::Device::new(raw.instance, raw.device)
        });
        Ok(RtSwapchain {
            device: device.clone_ref(),
            vk,
            physical,
            surface_api,
            swapchain_api,
            surface,
            format,
            mode,
            fence,
            chain: None,
            retired: Vec::new(),
            presents: Presents::default(),
            fences,
            present_wait,
            turn: Turn::default(),
            seen: [(0, 0); SEEN],
            made: Made::default(),
            refresh: 0,
            stale: false,
            pending: None,
            held: None,
            blocked: 0,
            waiting: None,
            lost: false,
            refusing: false,
            refused: Refusing::default(),
            pixels: true,
            told: None,
            settling: None,
            drained: None,
        })
    }

    /// A swapchain over the surface `make` makes on `device`'s instance, given the instance's
    /// `vkGetInstanceProcAddr` (its loader's) and the instance: [`RtSwapchain::new`] over it, or
    /// refused where `make` makes none.
    ///
    /// # Safety
    ///
    /// A surface `make` returns is one it made on the instance it was given, owned by no one
    /// else.
    pub unsafe fn over(
        device: &RtObj<RtDevice>,
        make: impl FnOnce(vk::PFN_vkGetInstanceProcAddr, vk::Instance) -> Option<vk::SurfaceKHR>,
    ) -> Result<RtSwapchain, Refused> {
        let (entry, instance) = device.instance().raw();
        let surface = {
            let _wsi = WSI.lock();
            make(entry.static_fn().get_instance_proc_addr, instance.handle())
        }
        .ok_or_else(|| Refused("no surface".to_owned()))?;
        // SAFETY: the caller's.
        unsafe { RtSwapchain::new(device, surface) }
    }

    /// Whether `device`'s queue family, the one a swapchain presents on ([`RtSwapchain::new`]),
    /// presents to `system`'s window, a window made for the question before any display's window
    /// opens, and whether with a mode that shows the newest frame: a surface of the window made on
    /// rt's instance, asked what a swapchain over a window's surface asks ([`presents`],
    /// [`present_mode`]), and destroyed, whatever the answer; why not where it does not. Vulkan's per-platform question (`vkGetPhysicalDeviceWaylandPresentationSupportKHR`
    /// and its Xlib twin), which names no window, can answer otherwise: in a user's report a
    /// laptop's NVIDIA GPU answered yes to it for the Wayland compositor, and no for a Wayland
    /// window's surface. Refused where rt's instance did not enable the window system's surface
    /// extension (the loader lists none), as no window of it can then have a surface on the
    /// instance. Asked under [`WSI`], as every call into the window system.
    ///
    /// # Safety
    ///
    /// `system`'s connection and window are live, and no other thread uses them during the call.
    pub unsafe fn presents_to(
        device: &RtObj<RtDevice>,
        system: WindowSystem,
    ) -> Result<PresentsTo, Refused> {
        let extension = match system {
            WindowSystem::Wayland { .. } => khr::wayland_surface::NAME,
            WindowSystem::Xlib { .. } => khr::xlib_surface::NAME,
        };
        if !(device.instance().extensions().iter()).any(|e| e.as_c_str() == extension) {
            return Err(Refused(format!(
                "the runtime's instance has no {}",
                extension.to_string_lossy()
            )));
        }
        let (entry, instance) = device.instance().raw();
        let raw = device.rt().raw();
        let _wsi = WSI.lock();
        // SAFETY: the instance is live, and so are the physical device of it and the caller's
        // window.
        unsafe {
            presents_to_window(
                entry,
                instance,
                raw.physical_device,
                raw.queue_family_index,
                device.has_fifo_latest_ready(),
                system,
            )
        }
    }

    /// Whether each present signals a fence of its own (the module doc).
    pub fn has_present_fences(&self) -> bool {
        self.fences.is_some()
    }

    /// The size in pixels of the images, once the swapchain is made: the window's, or the
    /// surface's own ([`extent_for`]).
    pub fn extent(&self) -> Option<(u64, u64)> {
        self.chain.as_ref().map(|c| c.extent)
    }

    /// The window's screen refreshes every `refresh` nanoseconds, which tells a frame shown late
    /// from one shown in time where draws wait for their turn ([`Turn`]).
    pub fn set_refresh(&mut self, refresh: u64) {
        self.refresh = refresh;
    }

    /// The next image to draw a frame of `size` pixels into: the one kept from the last draw,
    /// else the next the compositor gives, waited for up to [`WAIT_NS`] ([`take_image`]), its
    /// fence waited for up to [`WAIT_NS`] and its `drawable_acquired` made, else a retry (the
    /// module doc). Makes the swapchain first where there is none, where it is stale, or where
    /// its size is another. [`Acquired::Lost`], with no call made, once rt's device is known lost
    /// (the module doc, "A lost device").
    pub fn acquire(&mut self, size: (u64, u64)) -> Acquired {
        match self.acquire_deferred(size) {
            Acquired::Image(early) => self.wait_ready(early),
            Acquired::Retry => Acquired::Retry,
            Acquired::Refused => Acquired::Refused,
            Acquired::Failed => Acquired::Failed,
            Acquired::Lost => Acquired::Lost,
        }
    }

    /// Takes the next image for a frame of `size` pixels without waiting on its acquire fence yet,
    /// so the caller can encode into [`RtSwapchain::early_texture`] while the compositor finishes
    /// with the image, where that wins time ([`RtSwapchain::behind`]), then call
    /// [`RtSwapchain::wait_ready`] before [`RtSwapchain::encode_ready`] and commit (the module
    /// doc). An image held from an earlier draw is taken as it is, and one an earlier draw left
    /// pending its fence has it waited for here, up to [`WAIT_NS`], as in
    /// [`RtSwapchain::wait_ready`]. Remakes the swapchain first where there is none, where it is
    /// stale, or where its size changed.
    pub fn acquire_deferred(&mut self, size: (u64, u64)) -> Acquired<Early> {
        if self.device_lost() {
            return self.lost_device();
        }
        if self.lost {
            return Acquired::Failed;
        }
        if size.0 == 0 || size.1 == 0 {
            return Acquired::Retry;
        }
        let current = self.chain.as_ref().map(|c| c.size);
        if self.stale || current != Some(size) {
            match self.remake(size) {
                Ok(()) => {
                    self.refusing = false;
                    self.refused.made();
                }
                Err(_) if self.device_lost() => return self.lost_device(),
                Err(e) if self.lost => {
                    log::warn!(
                        target: TARGET, kind:? = e;
                        "no swapchain ({e}): the surface is lost"
                    );
                    return Acquired::Failed;
                }
                Err(e) => {
                    if !self.refusing {
                        log::warn!(
                            target: TARGET, kind:? = e;
                            "no swapchain yet ({e}): tried again at the next draw"
                        );
                    }
                    self.refusing = true;
                    let now = crate::os::OsClock::new().now_mono();
                    if self.refused.refused(self.pixels, now) {
                        return Acquired::Refused;
                    }
                    return Acquired::Retry;
                }
            }
        }
        if let Some(index) = self.held {
            return Acquired::Image(Early::at(index));
        }
        if let Some(index) = self.pending {
            return match self.wait_for(index) {
                Acquired::Image(frame) => Acquired::Image(Early::at(frame.index())),
                Acquired::Retry => Acquired::Retry,
                Acquired::Refused => Acquired::Refused,
                Acquired::Failed => Acquired::Failed,
                Acquired::Lost => Acquired::Lost,
            };
        }
        if !self.wait_turn() {
            return match self.device_lost() {
                true => self.lost_device(),
                false => Acquired::Retry,
            };
        }
        let Some(chain) = &self.chain else {
            return Acquired::Failed;
        };
        let clock = crate::os::OsClock::new();
        let began = clock.now_mono();
        let elapsed = || {
            let waited = clock.now_mono().saturating_duration_since(began).as_nanos();
            u64::try_from(waited).unwrap_or(u64::MAX)
        };
        let long = long_waits::begin();
        let counted = window_times::on();
        let taken = take_image(
            |timeout| {
                let asked = trace::on().then(trace::now);
                let wsi = WSI.lock();
                let timed = asked.is_some() || counted;
                let locked = timed.then(trace::now);
                // SAFETY: the swapchain and fence are live, and the fence unsignalled with nothing
                // pending on it: a take that answers no image leaves it so.
                let taken = unsafe {
                    self.swapchain_api.acquire_next_image(
                        chain.raw,
                        timeout,
                        vk::Semaphore::null(),
                        self.fence,
                    )
                };
                let returned = timed.then(trace::now);
                // Handed to a window waiting for it, if any, before this one takes it again.
                MutexGuard::unlock_fair(wsi);
                if counted && let (Some(locked), Some(returned)) = (locked, returned) {
                    window_times::acquired(returned.saturating_sub(locked));
                }
                if let (Some(asked), Some(locked), Some(returned)) = (asked, locked, returned) {
                    // winacquire (timed at the call's return): when the take of the window
                    // system's lock began, when the `vkAcquireNextImageKHR` call began, holding
                    // it, and 1 where the call answered an image, else 0
                    let image = u64::from(taken.is_ok());
                    trace::event_at(returned, "winacquire", &[asked, locked, image]);
                }
                taken
            },
            elapsed,
        );
        long.end("window-take");
        self.blocked = self.blocked.saturating_add(elapsed());
        match taken {
            Ok((index, suboptimal)) => {
                self.stale |= suboptimal;
                self.pending = Some(index);
                Acquired::Image(Early::at(index))
            }
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => Acquired::Retry,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.stale = true;
                Acquired::Retry
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.note("vkAcquireNextImageKHR", vk::Result::ERROR_DEVICE_LOST);
                self.lost_device()
            }
            Err(e) => {
                log::warn!(
                    target: TARGET, kind:? = e;
                    "vkAcquireNextImageKHR: {e}: the window's swapchain ends"
                );
                Acquired::Failed
            }
        }
    }

    /// Waits for the draw's turn ([`Turn`]), where the window's draws do ([`takes_turns`]), in the
    /// window system in calls of at most [`TAKE_NS`], as [`take_image`]: whether it came, and the
    /// device is not lost. The wait counts as the window system's ([`RtSwapchain::behind`]).
    #[must_use]
    fn wait_turn(&mut self) -> bool {
        let (Some(api), Some(chain)) = (&self.present_wait, &self.chain) else {
            return true;
        };
        let clock = crate::os::OsClock::new();
        let now = || clock.now_mono().as_nanos();
        let (began, long) = (now(), long_waits::begin());
        let mut failed = None;
        let shows = |number, timeout| {
            let wsi = WSI.lock();
            // SAFETY: the swapchain is live, and used by this thread alone.
            let waited = unsafe { api.wait_for_present(chain.raw, number, timeout) };
            MutexGuard::unlock_fair(wsi);
            match waited {
                Ok(()) | Err(vk::Result::SUBOPTIMAL_KHR) => Ok(true),
                Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => Ok(false),
                Err(e) => {
                    failed = Some(e);
                    Err(e)
                }
            }
        };
        let told = self.turn.tells();
        let came = (self.turn).wait(self.presents.made, self.refresh, now, shows);
        if self.turn.tells() && !told {
            log::info!(
                target: TARGET,
                "the driver tells when a frame is shown: the window's draws wait for that"
            );
        }
        long.end("window-turn");
        let ended = now();
        self.blocked = self.blocked.saturating_add(ended.saturating_sub(began));
        if let Some((number, at)) = self.turn.seen()
            && let Some(slot) = self.seen.get_mut((number % SEEN.to_u64()).to_usize())
            && slot.0 != number
        {
            // The wait's clock is the platform's, which counts a sleep of the host's.
            *slot = (
                number,
                trace::now().saturating_sub(ended.saturating_sub(at)),
            );
        }
        if let Some(e) = failed {
            // The take answers what else it says of the swapchain.
            self.note("vkWaitForPresentKHR", e);
        }
        came && !self.device_lost()
    }

    /// Waits up to [`WAIT_NS`] for `early`'s acquire fence and calls rt's `drawable_acquired`
    /// where [`RtSwapchain::acquire_deferred`] left it pending; returns immediately where it is
    /// already held. The [`Frame`] it answers is what [`RtSwapchain::encode_ready`] and the commit
    /// of what was recorded into the image ask for (the module doc, "Recording before the image is
    /// there").
    pub fn wait_ready(&mut self, early: Early) -> Acquired {
        if self.device_lost() {
            return self.lost_device();
        }
        let index = early.index();
        if self.held == Some(index) {
            return Acquired::Image(Frame::at(index));
        }
        if self.pending == Some(index) {
            return self.wait_for(index);
        }
        Acquired::Failed
    }

    /// Whether an encode of `encode` nanoseconds, begun now rather than after the wait for
    /// `early`'s image, ends the frame sooner: the window is behind the screen, and the compositor
    /// still holds the image (the module doc, "Behind the screen"). An error of the fence's is the
    /// wait's to answer.
    #[must_use]
    pub fn behind(&self, early: &Early, encode: u64) -> bool {
        // SAFETY: the fence is live.
        let signalled = || unsafe { self.vk.get_fence_status(self.fence) };
        self.blocked < encode
            && self.pending == Some(early.index())
            && !self.device_lost()
            && signalled() == Ok(false)
    }

    /// Waits for `early`'s image for up to [`TAKE_NS`], for a draw that looks between such waits
    /// for something new to encode: whether the wait is over, the image there, [`WAIT_NS`] gone
    /// since the first such wait or the wait's answer another, which [`RtSwapchain::wait_ready`]
    /// gives.
    pub fn there_soon(&mut self, early: &Early) -> bool {
        if self.pending != Some(early.index()) || self.device_lost() {
            return true;
        }
        let left = self.waiting.get_or_insert_with(Waiting::begin).left();
        // SAFETY: the fence is live, and the image's acquire signals it.
        let waited = unsafe {
            self.vk
                .wait_for_fences(&[self.fence], true, left.min(TAKE_NS))
        };
        waited != Err(vk::Result::TIMEOUT) || left <= TAKE_NS
    }

    /// Whether rt's device is lost (the module doc, "A lost device"): the swapchain makes no
    /// Vulkan call on it from then on but its end's destroys.
    fn device_lost(&self) -> bool {
        self.device.is_lost()
    }

    /// The answer of a draw once rt's device is known lost: [`Acquired::Lost`], logged.
    fn lost_device<T>(&self) -> Acquired<T> {
        log::warn!(
            target: TARGET,
            "rt's device is lost, which nothing makes again: the window stops presenting and keeps \
             the frame it shows, and its swapchain makes no Vulkan call on the device but its \
             end's destroys"
        );
        Acquired::Lost
    }

    /// Notes `result`, the answer of the swapchain's Vulkan call `call` on rt's device
    /// ([`answer_seen`]).
    fn note(&self, call: &'static str, result: vk::Result) {
        answer_seen(&self.device, call, result);
    }

    /// Waits for image `index`'s fence, up to [`WAIT_NS`] since the wait for it began: the image, its `drawable_acquired`
    /// made, or a retry with it pending.
    fn wait_for(&mut self, index: u32) -> Acquired {
        let began = self.waiting.take().unwrap_or_else(Waiting::begin);
        // SAFETY: the fence is live, and image `index`'s acquire signals it.
        let waited = unsafe { self.vk.wait_for_fences(&[self.fence], true, began.left()) };
        began.long.end("window-fence");
        if trace::on() {
            // winfence (timed at the wait's return): when the wait for a taken image's fence
            // began, and 1 where the fence signalled, else 0
            trace::event("winfence", &[began.began, u64::from(waited.is_ok())]);
        }
        match waited {
            Ok(()) => {
                // SAFETY: the fence has signalled, and nothing else waits on it.
                if let Err(e) = unsafe { self.vk.reset_fences(&[self.fence]) } {
                    self.note("vkResetFences", e);
                    if self.device_lost() {
                        return self.lost_device();
                    }
                    log::warn!(target: TARGET, kind:? = e; "vkResetFences: {e}");
                    return Acquired::Failed;
                }
                self.pending = None;
                self.taken_again(index);
                self.collect();
                self.acquired(index)
            }
            Err(vk::Result::TIMEOUT) => {
                self.pending = Some(index);
                Acquired::Retry
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.note("vkWaitForFences", vk::Result::ERROR_DEVICE_LOST);
                self.lost_device()
            }
            Err(e) => {
                log::warn!(target: TARGET, kind:? = e; "vkWaitForFences: {e}");
                Acquired::Failed
            }
        }
    }

    /// Image `index`, taken, its fence waited for: held once rt's `drawable_acquired` of its
    /// texture is made; the swapchain's draws end where rt refuses it, counted.
    fn acquired(&mut self, index: u32) -> Acquired {
        let Some(image) = self.image_mut(index) else {
            return Acquired::Failed;
        };
        // SAFETY: the image was taken from the swapchain since its texture was made or last
        // presented, its fence waited for, and the swapchain lives.
        match unsafe { image.texture.rt().drawable_acquired() } {
            Ok(()) => {
                image.acquired = true;
                self.held = Some(index);
                Acquired::Image(Frame::at(index))
            }
            Err(_) if self.device_lost() => self.lost_device(),
            Err(e) => {
                rt_refused(NEXT_DRAWABLE, &e);
                log::warn!(
                    target: TARGET, kind:% = class(&e);
                    "rt refused a window image's acquire ({e}): the window's swapchain ends"
                );
                Acquired::Failed
            }
        }
    }

    /// The texture over `frame`'s image, which the display's draw draws into. A recorded stream
    /// makes it before its first use, as the Vulkan platform's swapchain's
    /// (`crate::recorder::adopt_rt_texture`).
    pub fn texture(&self, frame: Frame) -> Option<&RtObj<RtTexture>> {
        self.adopted_texture(frame.index())
    }

    /// The texture over `early`'s image, to record commands into alone: what uses it is committed
    /// only once [`RtSwapchain::wait_ready`] made a [`Frame`] of `early` (the module doc,
    /// "Recording before the image is there").
    pub fn early_texture(&self, early: &Early) -> Option<&RtObj<RtTexture>> {
        self.adopted_texture(early.index())
    }

    /// The texture over image `index`, made in a recorded stream ([`RtSwapchain::texture`]).
    fn adopted_texture(&self, index: u32) -> Option<&RtObj<RtTexture>> {
        let texture = self.image(index).map(|i| &i.texture);
        if let Some(t) = texture {
            crate::recorder::adopt_rt_texture(t);
        }
        texture
    }

    /// Has `command_buffer` present `frame`'s image once its commands have run, signalling the
    /// image's semaphore (rt's `present_drawable`), after what it encoded and before its commit:
    /// false where rt refuses it, counted.
    #[must_use]
    pub fn encode_ready(&self, frame: Frame, command_buffer: &RtCommandBuffer) -> bool {
        let Some(image) = self.image(frame.index()) else {
            return false;
        };
        // SAFETY: the semaphore is a binary semaphore of rt's device. It is unsignalled with
        // nothing pending on it: the last frame that signalled it was presented, its present
        // waiting on it, and that present is complete, as the image was taken again since and its
        // fence waited for (the Vulkan Guide's "Swapchain Semaphore Reuse"); a frame that ended
        // without running signalled nothing. It lives until the swapchain's end, after the command
        // buffer completes ([`RtSwapchain::retire`]), and only this swapchain's present waits on
        // it.
        let made =
            unsafe { (command_buffer.rt()).present_drawable(image.texture.rt(), image.ready) };
        match made {
            Ok(()) => true,
            Err(e) => {
                rt_refused(PRESENT_DRAWABLE, &e);
                false
            }
        }
    }

    /// Presents `frame`, whose command buffer `command_buffer` was committed with its
    /// [`RtSwapchain::encode_ready`]: once rt has scheduled it, on rt's presenting queue, with a
    /// fence of its own where the device has present fences. A swapchain the compositor reports
    /// out of date or suboptimal, or whose frame ended without running, is made again at the next
    /// draw. Waits for the scheduling alone. Whether the frame showed ([`Present`]): not where the
    /// compositor did not take it or the frame ended without running, which a draw more may show,
    /// and nothing was presented where the commit was refused (counted, `RtCommandBuffer`'s
    /// commit), the image kept for the next draw, or where rt's device is lost, as it is before
    /// any frame ends with rt's error naming a lost device (the module doc, "A lost device").
    pub fn present(&mut self, frame: Frame, command_buffer: &RtCommandBuffer) -> Present {
        self.present_after(frame, command_buffer, &mut || {})
    }

    /// [`RtSwapchain::present`], `before` called right before its `vkQueuePresentKHR`, with rt's
    /// lock of the presenting queue held: what a caller asks the window system of the commit the
    /// call makes. Not called where no present is made.
    pub fn present_after(
        &mut self,
        frame: Frame,
        command_buffer: &RtCommandBuffer,
        before: &mut dyn FnMut(),
    ) -> Present {
        let raw = command_buffer.rt().clone();
        if matches!(
            raw.status(),
            rt::CommandBufferStatus::NotEnqueued | rt::CommandBufferStatus::Enqueued
        ) {
            // Not committed: its present goes with it, and the image stays taken for the next
            // draw (rt's guide, "Presenting").
            return Present::Nothing;
        }
        self.held = None;
        let index = frame.index();
        let Some(chain) = self.chain.as_mut() else {
            return Present::Nothing;
        };
        let Some(image) = usize::try_from(index)
            .ok()
            .and_then(|i| chain.images.get_mut(i))
        else {
            return Present::Nothing;
        };
        // The image's frame is waited for before its swapchain goes, presented or not.
        image.last = Some(raw.clone());
        image.acquired = false;
        let scheduling = trace::on().then(trace::now);
        let began = long_waits::begin();
        let scheduled = raw.wait_until_scheduled();
        began.end("window-scheduled");
        if scheduled.is_err() || raw.status() == rt::CommandBufferStatus::Error {
            if self.device.is_lost() {
                // rt's loss, set before the frame ended with it: nothing is presented or made
                // again (the module doc, "A lost device").
                return Present::Nothing;
            }
            // It signals nothing, and the image stays taken, its move home perhaps not run: the
            // swapchain is made again, its retire settling the image (the module doc).
            let kind = match &scheduled {
                Ok(()) => "a status of Error".to_owned(),
                Err(e) => class(e),
            };
            log::warn!(
                target: TARGET, kind:% = kind;
                "a window frame ended without running ({scheduled:?}): the swapchain is made again"
            );
            image.acquired = true;
            self.stale = true;
            return Present::Unshown;
        }
        if self.device.is_lost() {
            // Lost since the take: nothing is presented (the module doc, "A lost device").
            return Present::Nothing;
        }
        let waits = [image.ready];
        let chains = [chain.raw];
        let indices = [index];
        let fence = self.fences.as_mut().and_then(|f| f.take(&self.vk));
        let fences = [fence.unwrap_or_default()];
        let mut fenced = vk::SwapchainPresentFenceInfoEXT::default().fences(&fences);
        // Numbered whatever the compositor answers: a present it rejects still waits on its
        // semaphore.
        image.presented = self.presents.make();
        let ids = [image.presented];
        let mut numbered = vk::PresentIdKHR::default().present_ids(&ids);
        let mut info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&chains)
            .image_indices(&indices);
        if self.present_wait.is_some() {
            info = info.push_next(&mut numbered);
        }
        if fence.is_some() {
            info = info.push_next(&mut fenced);
        }
        let api = &self.swapchain_api;
        let counted = window_times::on();
        let mode = present_mode_name(self.mode);
        let mut called = 0;
        let mut call_returned = 0;
        let mut held = None;
        let present = |queue: vk::Queue| {
            before();
            called = trace::now();
            let call = present_call::begin(mode);
            // SAFETY: the present is the only call on rt's presenting queue, inside its lock; the
            // image was taken from this swapchain and its semaphore's signal is submitted, as its
            // command buffer is scheduled. A fence is chained only where the device enabled
            // `swapchainMaintenance1`, and is unsignalled with nothing pending on it; a number,
            // above every one before it, only where the device enabled `presentId`.
            let presented = unsafe { api.queue_present(queue, &info) };
            call_returned = trace::now();
            held = call.end();
            presented
        };
        let asked = scheduling.map(|_| trace::now());
        let began = long_waits::begin();
        let wsi = WSI.lock();
        let locking = counted.then(trace::now);
        let presented = self.device.rt().with_present_queue(present);
        let returned = scheduling.map(|_| trace::now());
        drop(wsi);
        present_call::say_returned(held);
        began.end("window-present");
        self.blocked = call_returned.saturating_sub(called);
        if let Some(locking) = locking {
            // From the window system's lock taken to the call's start, rt's lock of its
            // presenting queue; then the call.
            window_times::presented(
                called.saturating_sub(locking),
                call_returned.saturating_sub(called),
            );
        }
        if let (Some(scheduling), Some(asked), Some(returned)) = (scheduling, asked, returned) {
            // winpresent (timed at the call's return): when the wait for the frame's command
            // buffer to be scheduled began, when the take of the window system's lock began, when
            // the `vkQueuePresentKHR` call began, holding it and rt's lock of its presenting
            // queue, and 1 where the call answered success, else 0
            let ok = u64::from(presented.is_ok());
            trace::event_at(returned, "winpresent", &[scheduling, asked, called, ok]);
        }
        if let (Some(fences), Some(fence)) = (self.fences.as_mut(), fence) {
            fences.presented(image.presented, fence, presented);
        }
        match presented {
            Ok(suboptimal) => {
                self.stale |= suboptimal;
                self.made = Made {
                    number: image.presented,
                    called,
                    returned: call_returned,
                };
                return Present::Taken;
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {}
            Err(e) => {
                self.lost |= e == vk::Result::ERROR_SURFACE_LOST_KHR;
                self.note("vkQueuePresentKHR", e);
                log::warn!(target: TARGET, kind:? = e; "vkQueuePresentKHR: {e}");
            }
        }
        self.stale = true;
        Present::Unshown
    }

    /// The last present the window system took.
    pub fn last_present(&self) -> Made {
        self.made
    }

    /// Whether present number `number` is known to have shown, and when.
    pub fn shown(&self, number: u64) -> Shown {
        let seen = self.seen.get((number % SEEN.to_u64()).to_usize());
        match seen {
            Some(&(seen, at)) if seen == number && number != 0 => Shown::At(at),
            _ if self.present_wait.is_none() || !self.turn.tells() => Shown::Untold,
            _ if self.turn.shown() >= number => Shown::Untold,
            _ => Shown::NotYet,
        }
    }

    /// The name of its present mode, and whether that shows the newest frame alone.
    pub fn mode(&self) -> (&'static str, bool) {
        (present_mode_name(self.mode), shows_newest(self.mode))
    }

    /// Image `index` of the current swapchain.
    fn image(&self, index: u32) -> Option<&Image> {
        let chain = self.chain.as_ref()?;
        chain.images.get(usize::try_from(index).ok()?)
    }

    /// Image `index` of the current swapchain, to change.
    fn image_mut(&mut self, index: u32) -> Option<&mut Image> {
        let chain = self.chain.as_mut()?;
        chain.images.get_mut(usize::try_from(index).ok()?)
    }

    /// Makes the swapchain again at `size` pixels, after the old one's frames ([`remake`]).
    fn remake(&mut self, size: (u64, u64)) -> Result<(), Refused> {
        remake(&mut Remake {
            swapchain: self,
            size,
        })
    }

    /// Destroys every retired swapchain once its presents and its frames are known complete,
    /// waiting for the frames, and for the presents' fences, or where they do not tell it, for the
    /// presenting queue to idle (the module doc);
    /// `why` is logged where it waits for the queue. With rt's device known lost, it waits for
    /// nothing (the module doc, "A lost device").
    fn end_retired(&mut self, why: &str) {
        let newest = self.retired.iter().map(Chain::last_present).max();
        if let Some(newest) = newest
            && !self.device_lost()
            && !self.wait_fences(newest)
        {
            self.wait_idle(why);
        }
        for chain in std::mem::take(&mut self.retired) {
            chain.wait_frames();
            self.destroy(chain);
        }
    }

    /// Takes the swapchain out, its frames perhaps still running, but on macOS completed
    /// (`crate::os`'s `SHORT_WAITS`), once every image taken has its move home run
    /// ([`RtSwapchain::settle_acquired`]), waiting on nothing else; its images' textures and
    /// semaphores stay until [`RtSwapchain::destroy`].
    fn retire(&mut self) -> Option<Chain> {
        let mut chain = self.chain.take()?;
        if !crate::os::SHORT_WAITS {
            chain.wait_frames();
        }
        self.settle_acquired(&mut chain);
        if let Some(index) = self.settle_fence()
            && let Some(image) = usize::try_from(index)
                .ok()
                .and_then(|i| chain.images.get(i))
        {
            self.presents.taken_again(image.presented);
        }
        self.held = None;
        Some(chain)
    }

    /// Commits a clear of each image of `chain` whose `drawable_acquired` was made and that no
    /// committed command buffer presented since, on an rt command queue of the swapchain's own
    /// (whose work rt submits on its one queue as it does all its work), and waits for it: a
    /// command buffer with commands committed after the call has then completed, which
    /// carried the image's move home (the module doc, "Destroying a swapchain"). What the image
    /// held is never shown: the swapchain goes. A clear rt refuses is logged, and the swapchain
    /// goes all the same. With rt's device known lost, none is committed: nothing runs there any
    /// more, a move home included (the module doc, "A lost device").
    fn settle_acquired(&mut self, chain: &mut Chain) {
        if self.device_lost() {
            return;
        }
        for image in chain.images.iter_mut().filter(|i| i.acquired) {
            image.acquired = false;
            if let Err(e) = self.clear(&image.texture) {
                log::warn!(
                    target: TARGET, kind:% = class(&e);
                    "rt refused the clear of a window image taken and not presented ({e}), which \
                     settles its move home before its swapchain goes"
                );
            }
        }
    }

    /// A clear of `texture` in a command buffer of the swapchain's own rt command queue, committed
    /// and waited for: listed among the device's command buffers committed and not complete, for a loss's
    /// lines, from before its commit until the wait returns (`super::fault`'s docs, "The command
    /// buffers in flight"; [`retire_clear`]), which changes nothing it commits or when.
    fn clear(&mut self, texture: &RtObj<RtTexture>) -> Result<(), rt::Error> {
        let queue = match &self.settling {
            Some(queue) => queue.clone(),
            None => {
                let queue = self.device.rt_host().new_command_queue(1)?;
                self.settling = Some(queue.clone());
                queue
            }
        };
        let command_buffer = queue.command_buffer()?;
        let mut pass = rt::RenderPassDescriptor::default();
        let attachment = &mut pass.color_attachments[0];
        attachment.texture = Some(texture.rt().clone());
        attachment.load_action = rt::LoadAction::Clear;
        attachment.store_action = rt::StoreAction::Store;
        command_buffer.render_command_encoder(&pass)?.end_encoding();
        let _listed = self.device.loss().listing(retire_clear(texture));
        command_buffer.commit()?;
        let waited = command_buffer.wait_until_completed();
        // Its GPU times join the pacing line's GPU time (`crate::pacing`).
        crate::pacing::gpu_ran(
            command_buffer.gpu_start_time(),
            command_buffer.gpu_end_time(),
        );
        waited
    }

    /// Image `index` of the swapchain was taken again, its fence waited for: its last present is
    /// complete ([`Presents::taken_again`]).
    fn taken_again(&mut self, index: u32) {
        if let Some(last) = self.image(index).map(|i| i.presented) {
            self.presents.taken_again(last);
        }
    }

    /// Destroys the retired swapchains whose frames have completed and whose last present is known
    /// complete; past [`RETIRED`] kept, waits first for the oldest one's frames, and for its
    /// presents' fences, or where they do not tell it, for the presenting queue to idle (the module
    /// doc). With rt's device known lost, it does
    /// nothing: the end destroys them (the module doc, "A lost device").
    fn collect(&mut self) {
        if self.device_lost() {
            return;
        }
        self.poll_fences();
        if self.retired.len() > RETIRED {
            let oldest = self.retired.first().map_or(0, Chain::last_present);
            if !self.wait_fences(oldest) {
                self.wait_idle("more retired swapchains than are kept");
            }
            if let Some(oldest) = self.retired.first() {
                oldest.wait_frames();
            }
        }
        let (done, kept): (Vec<Chain>, Vec<Chain>) = std::mem::take(&mut self.retired)
            .into_iter()
            .partition(|c| self.presents.done(c.last_present()) && c.frames_ended());
        self.retired = kept;
        if !done.is_empty() {
            log::trace!(
                target: TARGET,
                "{} retired swapchain(s) destroyed, {} kept: presents complete up to {} of {}",
                done.len(),
                self.retired.len(),
                self.presents.complete,
                self.presents.made
            );
        }
        for chain in done {
            self.destroy(chain);
        }
    }

    /// Waits for rt's presenting queue, the one queue rt submits all its work on, to idle (rt's
    /// own work on it included, the module doc), after which every present made is taken as
    /// complete; `why` is logged. The wait holds the queue's lock only to submit its fence ([`Self::drain`]);
    /// where that cannot be, it waits with `vkQueueWaitIdle` inside the lock.
    fn wait_idle(&mut self, why: &str) {
        log::debug!(target: TARGET, "waiting for the presenting queue to idle: {why}");
        if !self.drain() {
            let commands = &self.vk;
            // SAFETY: the wait submits nothing, on rt's presenting queue inside its lock.
            let wait = |queue: vk::Queue| unsafe { commands.queue_wait_idle(queue) };
            let idle = self.device.rt().with_present_queue(wait);
            if let Err(e) = idle {
                self.note("vkQueueWaitIdle", e);
                log::warn!(target: TARGET, kind:? = e; "vkQueueWaitIdle: {e}");
            }
        }
        self.presents.idle();
        // Every enqueued present's fence has signalled.
        self.poll_fences();
    }

    /// Submits no batch with [`Self::drained`], made at the first, on rt's presenting queue inside
    /// its lock, then waits for the fence with the lock let go of: it signals once all work
    /// submitted to the queue before it has completed (the module doc, "Without present fences").
    /// False, with nothing waited for, where the fence cannot be made or the submission is
    /// refused; true once the wait ended. A wait or a reset the device answers with an error
    /// (its loss) leaves the fence behind, and the next wait makes another.
    fn drain(&mut self) -> bool {
        let fence = match self.drained {
            Some(fence) => fence,
            // SAFETY: a valid create info, on rt's live device.
            None => match unsafe { self.vk.create_fence(&vk::FenceCreateInfo::default(), None) } {
                Ok(fence) => *self.drained.insert(fence),
                Err(e) => {
                    self.note("vkCreateFence", e);
                    return false;
                }
            },
        };
        let commands = &self.vk;
        // SAFETY: a submission of no batch, its fence the swapchain's own, unsignalled with
        // nothing pending on it, on rt's presenting queue inside its lock.
        let submit = |queue: vk::Queue| unsafe { commands.queue_submit(queue, &[], fence) };
        if let Err(e) = self.device.rt().with_present_queue(submit) {
            self.note("vkQueueSubmit", e);
            log::warn!(
                target: TARGET, kind:? = e;
                "vkQueueSubmit of a fence for the presenting queue's idle: {e}; waiting for the \
                 queue to idle in its lock"
            );
            return false;
        }
        let long = long_waits::begin();
        // SAFETY: the fence is live, pending on the submission above.
        let waited = unsafe { self.vk.wait_for_fences(&[fence], true, u64::MAX) };
        long.end("window-idle");
        // SAFETY: the fence has signalled.
        let reset = || unsafe { self.vk.reset_fences(&[fence]) };
        let ended = match waited {
            Ok(()) => reset().map_err(|e| ("vkResetFences", e)),
            Err(e) => Err(("vkWaitForFences", e)),
        };
        if let Err((call, e)) = ended {
            self.note(call, e);
            log::warn!(target: TARGET, kind:? = e; "{call} for the presenting queue's idle: {e}");
            self.drained = None;
        }
        true
    }

    /// Takes as complete the presents whose fences have signalled, the oldest first, as far as
    /// the first that has not ([`Presents::signalled`]); each such fence is reset and free again.
    fn poll_fences(&mut self) {
        let Some(fences) = self.fences.as_mut() else {
            return;
        };
        while let Some(&(number, fence)) = fences.pending.front() {
            // SAFETY: the fence is live.
            match unsafe { self.vk.get_fence_status(fence) } {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) => {
                    answer_seen(&self.device, "vkGetFenceStatus", e);
                    log::warn!(target: TARGET, kind:? = e; "vkGetFenceStatus: {e}");
                    break;
                }
            }
            fences.pending.pop_front();
            // SAFETY: the fence has signalled, and nothing waits on it.
            match unsafe { self.vk.reset_fences(&[fence]) } {
                Ok(()) => fences.free.push(fence),
                // SAFETY: as above.
                Err(_) => unsafe { self.vk.destroy_fence(fence, None) },
            }
            self.presents.signalled(number);
        }
    }

    /// Waits up to [`END_WAIT_NS`] for the fences of the presents up to number `last`, then
    /// takes those that signalled as complete ([`RtSwapchain::poll_fences`]): whether present
    /// `last`, and so every one before it, is known complete then. False where the device has no
    /// present fences and it is not known.
    #[must_use]
    fn wait_fences(&mut self, last: u64) -> bool {
        let Some(fences) = &self.fences else {
            return self.presents.done(last);
        };
        let waited: Vec<vk::Fence> = (fences.pending.iter())
            .filter(|&&(number, _)| number <= last)
            .map(|&(_, fence)| fence)
            .collect();
        if !waited.is_empty() {
            // SAFETY: the fences are live, each chained into a present that was enqueued.
            let answer = unsafe { self.vk.wait_for_fences(&waited, true, END_WAIT_NS) };
            if let Err(e) = answer {
                self.note("vkWaitForFences", e);
            }
        }
        self.poll_fences();
        self.presents.done(last)
    }

    /// Waits for an image still pending on the fence, up to [`END_WAIT_NS`], so the fence is
    /// unsignalled with nothing pending on it; where the wait runs out, it is left behind and
    /// another made. The image's index where its fence signalled: it was taken. With rt's device
    /// known lost, it waits for nothing and makes nothing, and the fence goes with the swapchain
    /// (the module doc, "A lost device").
    fn settle_fence(&mut self) -> Option<u32> {
        let index = self.pending.take()?;
        if self.device_lost() {
            return None;
        }
        // SAFETY: the fence is live.
        let waited = unsafe { self.vk.wait_for_fences(&[self.fence], true, END_WAIT_NS) };
        if let Err(e) = waited {
            self.note("vkWaitForFences", e);
        }
        // SAFETY: the fence has signalled, or is left behind unused.
        let settled = waited.is_ok() && unsafe { self.vk.reset_fences(&[self.fence]) }.is_ok();
        if !settled {
            // SAFETY: a valid create info, on rt's live device.
            if let Ok(fence) =
                unsafe { self.vk.create_fence(&vk::FenceCreateInfo::default(), None) }
            {
                self.fence = fence;
            }
        }
        waited.is_ok().then_some(index)
    }

    /// Destroys `chain`: its textures first, then its semaphores and the swapchain.
    fn destroy(&self, chain: Chain) {
        let _wsi = WSI.lock();
        let Chain { raw, images, .. } = chain;
        let semaphores: Vec<vk::Semaphore> = images.iter().map(|i| i.ready).collect();
        drop(images);
        // SAFETY: every frame of the swapchain has completed ([`Chain::frames_ended`]), every image
        // taken has its move home run ([`RtSwapchain::retire`]), and its last present is complete,
        // its semaphore's wait included ([`RtSwapchain::collect`]), or the device is lost, where nothing runs; and its
        // textures are gone: nothing uses its semaphores or images any more.
        unsafe {
            for semaphore in semaphores {
                self.vk.destroy_semaphore(semaphore, None);
            }
            self.swapchain_api.destroy_swapchain(raw, None);
        }
    }

    /// A swapchain for a window of `size` pixels, passing `old` as its `oldSwapchain`, its images
    /// rt's drawable textures (the module doc). A refusal for a lost surface marks it lost.
    fn make(&mut self, size: (u64, u64), old: vk::SwapchainKHR) -> Result<Chain, Unmade> {
        let _wsi = WSI.lock();
        // SAFETY: the surface and physical device are live, of one instance.
        let caps = unsafe {
            self.surface_api
                .get_physical_device_surface_capabilities(self.physical, self.surface)
        }
        .map_err(|e| {
            Unmade::Unasked(self.refused_by("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", e))
        })?;
        let extent = extent_for(size, &caps);
        self.pixels = extent.is_some();
        let extent = extent.ok_or_else(|| {
            Unmade::Unasked(Refused(
                "the window's surface has no pixels for now".to_owned(),
            ))
        })?;
        let count = images_for(&caps, shows_newest(self.mode), cfg!(windows));
        let usage = image_usage(&caps);
        let alpha = if (caps.supported_composite_alpha).contains(vk::CompositeAlphaFlagsKHR::OPAQUE)
        {
            vk::CompositeAlphaFlagsKHR::OPAQUE
        } else {
            vk::CompositeAlphaFlagsKHR::INHERIT
        };
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(count)
            .image_format(self.format)
            .image_color_space(COLOR_SPACE)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(alpha)
            .present_mode(self.mode)
            .clipped(true)
            .old_swapchain(old);
        let began = window_times::on().then(trace::now);
        // SAFETY: a valid create info over the live surface; `old` is this swapchain's last.
        let made = unsafe { self.swapchain_api.create_swapchain(&info, None) };
        if let Some(began) = began {
            window_times::created(trace::now().saturating_sub(began));
        }
        let raw = made.map_err(|e| Unmade::Asked(self.refused_by("vkCreateSwapchainKHR", e)))?;
        let images = self
            .wrap(raw, &info)
            .inspect_err(|_| {
                // SAFETY: nothing was presented from the new swapchain.
                unsafe { self.swapchain_api.destroy_swapchain(raw, None) };
            })
            .map_err(Unmade::Asked)?;
        let told = (count, images.len());
        if self.told != Some(told) {
            self.told = Some(told);
            let mode = present_mode_name(self.mode);
            log::info!(
                target: TARGET,
                "a window's swapchain presents with {mode}, {} images ({count} asked for)",
                images.len()
            );
        }
        self.turn.begin(self.presents.made);
        Ok(Chain {
            raw,
            size,
            extent: (u64::from(extent.width), u64::from(extent.height)),
            images,
        })
    }

    /// `what`'s refusal with `result`, which marks the surface lost where it says so, and reports
    /// rt's device lost where it says that ([`answer_seen`]; the module doc, "A lost device").
    fn refused_by(&mut self, what: &'static str, result: vk::Result) -> Refused {
        self.lost |= result == vk::Result::ERROR_SURFACE_LOST_KHR;
        self.note(what, result);
        refused(what, result)
    }

    /// `swapchain`'s images, made with `info`, each wrapped as rt's drawable texture with a
    /// semaphore of its own; rt's refusal of a texture is counted.
    fn wrap(
        &self,
        swapchain: vk::SwapchainKHR,
        info: &vk::SwapchainCreateInfoKHR<'_>,
    ) -> Result<Vec<Image>, Refused> {
        // SAFETY: `swapchain` is live.
        let raw_images =
            unsafe { self.swapchain_api.get_swapchain_images(swapchain) }.map_err(|e| {
                self.note("vkGetSwapchainImagesKHR", e);
                refused("vkGetSwapchainImagesKHR", e)
            })?;
        let extent = info.image_extent;
        let descriptor =
            texture::drawable_descriptor(info.image_format, extent.width, extent.height);
        let reached = texture::reaches(descriptor.usage, descriptor.pixel_format);
        let mut images: Vec<Image> = Vec::with_capacity(raw_images.len());
        let undo = |images: Vec<Image>, e: Refused| {
            let semaphores: Vec<vk::Semaphore> = images.iter().map(|i| i.ready).collect();
            drop(images);
            for semaphore in semaphores {
                // SAFETY: no frame used the semaphore.
                unsafe { self.vk.destroy_semaphore(semaphore, None) };
            }
            e
        };
        for raw in raw_images {
            // A colour target, it takes an index as any texture shaders reach (`texture::reaches`).
            let Some((index, own)) = self.device.index_for(NEXT_DRAWABLE, reached, 0) else {
                return Err(undo(
                    images,
                    Refused("no texture index for a drawable".into()),
                ));
            };
            // SAFETY: the image is one `vkGetSwapchainImagesKHR` gives of `swapchain`, made on
            // rt's device with `info`, exclusive to rt's one queue family; no other drawable
            // texture is over it, and it is not taken. The swapchain is destroyed only once every
            // command buffer that used the texture has completed, and the move home of its last
            // `drawable_acquired` has run, and its texture is gone ([`RtSwapchain::retire`],
            // [`RtSwapchain::destroy`]).
            let made =
                unsafe { (self.device.rt()).new_drawable_texture(&descriptor, index, raw, info) };
            let texture = match made {
                Ok(made) => texture::drawable(&self.device, made, own),
                Err(e) => {
                    if let Some(own) = own {
                        self.device.indices().give_back(own);
                    }
                    rt_refused(NEXT_DRAWABLE, &e);
                    let why = Refused(format!("new_drawable_texture: {}", classed(&e)));
                    return Err(undo(images, why));
                }
            };
            // SAFETY: a valid create info, on rt's live device.
            let ready = match unsafe {
                self.vk
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            } {
                Ok(ready) => ready,
                Err(e) => {
                    self.note("vkCreateSemaphore", e);
                    return Err(undo(images, refused("vkCreateSemaphore", e)));
                }
            };
            images.push(Image {
                texture,
                ready,
                last: None,
                presented: 0,
                acquired: false,
            });
        }
        Ok(images)
    }
}

/// Where the swapchain's Vulkan call `call` on `device`, rt's, answered `result`: the one place a
/// call of the window's sees rt's device lost. `VK_ERROR_DEVICE_LOST` is reported to rt as the
/// device's loss, of `call` and `result` with no fault report (rt's `Device::report_loss`): rt
/// ends the device's work as at a loss it meets itself, every command buffer the loss reaches
/// failing with the device lost, and names the call as its cause where it is the device's first
/// loss. The device is lost from then on (`RtDevice::is_lost`), so the swapchain makes no Vulkan
/// call on it but its end's destroys, and the window's sink makes no swapchain (the module doc, "A
/// lost device").
fn answer_seen(device: &RtDevice, call: &'static str, result: vk::Result) {
    if result == vk::Result::ERROR_DEVICE_LOST {
        if !device.is_lost() {
            log::info!(target: TARGET, "{call} answered VK_ERROR_DEVICE_LOST: rt's device is lost");
        }
        device.rt().report_loss(rt::DeviceLoss {
            call,
            result,
            fault: None,
        });
    }
}

impl Drop for RtSwapchain {
    /// The swapchain's end, on the render thread: its frames complete and its taken images'
    /// moves home run, and where a present is not known complete, the swapchain waits for its
    /// presents' fences, or for the presenting queue to idle (the module doc); then every
    /// swapchain's images' textures, its semaphores and the swapchain go, then the fences and the
    /// surface. With rt's device known lost, it waits for none of it, and its only Vulkan calls
    /// are the destroys (the module doc, "A lost device").
    fn drop(&mut self) {
        let last = self.retire();
        self.retired.extend(last);
        // An image pending with no swapchain left: its fence is settled before it goes.
        let _ = self.settle_fence();
        self.end_retired("the window's end");
        let _wsi = WSI.lock();
        // SAFETY: every present is complete, or the device is lost, where nothing runs: nothing
        // waits on a fence any more, nor uses the surface.
        unsafe {
            for fence in self.fences.iter().flat_map(Fences::all) {
                self.vk.destroy_fence(fence, None);
            }
            self.vk.destroy_fence(self.fence, None);
            if let Some(fence) = self.drained {
                self.vk.destroy_fence(fence, None);
            }
            self.surface_api.destroy_surface(self.surface, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::host::HostPtr;
    use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use crate::core::platform::device::GpuDevice as _;
    use crate::core::platform::resource::Buffer as _;
    use crate::core::platform::types::CommandBufferStatus;
    use crate::rt_platform::RtPlatform;
    use crate::rt_platform::unbuilt::RtRefusal;
    use crate::swapchain::FIFO_LATEST_READY;

    /// Every refusal of rt's counted so far, by kind.
    fn refusals() -> Vec<u64> {
        (RtRefusal::ALL.iter())
            .map(|k| crate::answer::counted(k.code()))
            .collect()
    }

    /// The next image of `swapchain` for a window of `size` pixels, taken again while the
    /// compositor has none to give.
    fn take(swapchain: &mut RtSwapchain, size: (u64, u64)) -> Frame {
        for _ in 0..100 {
            match swapchain.acquire(size) {
                Acquired::Image(frame) => return frame,
                Acquired::Retry => {}
                ended => panic!("no image of {size:?}: {ended:?}"),
            }
        }
        panic!("no image of {size:?} in 100 takes");
    }

    /// A headless surface (`VK_EXT_headless_surface`) on `device`'s instance, where the loader
    /// offers one and the device's driver presents to it; `None`, with a line `skipped: ` and
    /// why, where not, after which the test returns.
    fn headless_surface(device: &RtDevice) -> Option<vk::SurfaceKHR> {
        let headless = ash::ext::headless_surface::NAME;
        if !(device.instance().extensions().iter()).any(|e| e.as_c_str() == headless) {
            eprintln!(
                "skipped: the loader offers no VK_EXT_headless_surface: no window swapchain tested"
            );
            return None;
        }
        let (entry, instance) = device.instance().raw();
        let surfaces = khr::surface::Instance::new(entry, instance);
        let made = ash::ext::headless_surface::Instance::new(entry, instance);
        let info = vk::HeadlessSurfaceCreateInfoEXT::default();
        // SAFETY: a valid create info, on rt's live instance, which enabled the extension.
        let surface = unsafe { made.create_headless_surface(&info, None) }.expect("a surface");
        let raw = device.rt().raw();
        let (physical, family) = (raw.physical_device, raw.queue_family_index);
        // SAFETY: the surface and the physical device are live, of one instance.
        let presents =
            unsafe { surfaces.get_physical_device_surface_support(physical, family, surface) };
        if presents != Ok(true) {
            eprintln!(
                "skipped: the device presents to no headless surface ({presents:?}): none tested"
            );
            // SAFETY: the surface is this test's, and nothing was made of it.
            unsafe { surfaces.destroy_surface(surface, None) };
            return None;
        }
        Some(surface)
    }

    /// A window's swapchain on rt's device over a headless surface (`VK_EXT_headless_surface`,
    /// where the device's driver presents to one): each frame takes an image, clears its
    /// drawable and copies it out in a command buffer that presents it, and the copy holds the
    /// clear; the swapchain is made again at a new size; an image taken for a frame that encodes
    /// nothing is the next draw's, and the swapchain ends with it taken, its move home settled.
    /// rt refuses nothing on the way. The present mode is logged once, at the first make: the
    /// remake at the new size makes as many images. The call of each present is marked while it
    /// runs, for the line of one the window system holds ([`present_call`]).
    #[test]
    fn a_window_presents_rt_drawables_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let Some(surface) = headless_surface(&device) else {
            return;
        };
        let before = refusals();
        let logs = crate::core::testkit::logs::capture();
        // SAFETY: the surface is live, of the device's instance, and the swapchain's alone.
        let made = unsafe { RtSwapchain::new(&device, surface) };
        let mut swapchain = made.expect("a swapchain over the headless surface");
        let queue = device.new_command_queue().expect("a command queue");
        let sizes = [(64, 48), (64, 48), (64, 48), (80, 40), (80, 40)];
        for (n, (width, height)) in sizes.into_iter().enumerate() {
            let size = (u64::from(width), u64::from(height));
            let frame = take(&mut swapchain, size);
            assert_eq!(swapchain.extent(), Some(size), "frame {n}");
            let texture = swapchain.texture(frame).expect("the frame's drawable");
            let length = size.0 * size.1 * 4;
            let buffer = device.new_buffer_of_length(length, 0);
            let buffer = buffer.expect("a Shared buffer");
            let made = queue.command_buffer();
            let made = made.expect("a command buffer");
            let mut pass = rt::RenderPassDescriptor::default();
            let attachment = &mut pass.color_attachments[0];
            attachment.texture = Some(texture.rt().clone());
            attachment.load_action = rt::LoadAction::Clear;
            attachment.clear_color = rt::ClearColor {
                red: 1.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let clear = made.rt().render_command_encoder(&pass);
            clear.expect("a clear of the drawable").end_encoding();
            let mut blit = made.rt().blit_command_encoder().expect("a blit encoder");
            let layout = rt::BufferLayout {
                offset: 0,
                bytes_per_row: size.0 * 4,
                bytes_per_image: length,
            };
            let from = rt::TexturePlace::default();
            let copied = blit.copy_from_texture_to_buffer(
                texture.rt(),
                from,
                [width, height, 1],
                buffer.rt(),
                layout,
            );
            copied.expect("a copy out of the drawable");
            blit.end_encoding();
            assert!(swapchain.encode_ready(frame, &made), "frame {n}");
            assert_eq!(made.commit(), Ok(()));
            assert_eq!(present_call::made_and_returned(), n > 0, "frame {n}");
            assert_eq!(swapchain.present(frame, &made), Present::Taken, "frame {n}");
            assert!(present_call::made_and_returned(), "frame {n}");
            made.wait_until_completed();
            assert_eq!(made.status(), CommandBufferStatus::COMPLETED, "frame {n}");
            let at: HostPtr = buffer.contents();
            let length = usize::try_from(length).expect("a small frame");
            // SAFETY: a live Shared buffer's contents, `length` bytes long.
            let bytes = unsafe { std::slice::from_raw_parts(at.as_ptr::<u8>(), length) };
            // `BGRA8Unorm`: opaque red.
            assert!(bytes.chunks(4).all(|p| p == [0, 0, 255, 255]), "frame {n}");
        }
        // A frame that took an image and encoded nothing: the next draw takes it again.
        let kept = take(&mut swapchain, (80, 40));
        assert_eq!(take(&mut swapchain, (80, 40)), kept);
        let told: Vec<String> = (logs.take().into_iter())
            .filter(|(_, target, line)| target == TARGET && line.contains("presents with"))
            .map(|(_, _, line)| line)
            .collect();
        let images = (swapchain.chain.as_ref()).map_or(0, |c| c.images.len());
        let mode = present_mode_name(swapchain.mode);
        let start = format!("a window's swapchain presents with {mode}, {images} images (");
        assert!(
            told.len() == 1 && told[0].starts_with(&start) && told[0].ends_with(" asked for)"),
            "{told:?}"
        );
        drop(swapchain);
        assert_eq!(refusals(), before);
    }

    /// rt takes a swapchain's image of each format the display draws into as a drawable, those of
    /// 10 bits a channel among them, which an X11 window's of a screen of 30 bits has: the
    /// descriptor [`texture::drawable_descriptor`] makes names the pixel format rt holds in that
    /// format, or rt refuses it. The images are the test's own, made as a swapchain's would be, so
    /// that every device tests each format, whatever its surfaces offer; nothing draws into them.
    #[test]
    fn rt_takes_a_drawable_of_each_format_a_window_has_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let raw = device.rt().raw();
        let extent = vk::Extent2D {
            width: 64,
            height: 48,
        };
        let usage = crate::swapchain::USAGE;
        for format in crate::swapchain::FORMATS {
            let image = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(extent.into())
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(usage);
            // SAFETY: a valid create info, on rt's live device.
            let image = unsafe { raw.device.create_image(&image, None) }.expect("an image");
            // SAFETY: the image is live.
            let needs = unsafe { raw.device.get_image_memory_requirements(image) };
            let memory = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(needs.memory_type_bits.trailing_zeros());
            // SAFETY: a valid allocation of a type the image takes, and the image is not bound.
            let memory = unsafe {
                let memory = raw.device.allocate_memory(&memory, None).expect("memory");
                (raw.device.bind_image_memory(image, memory, 0)).expect("the image bound");
                memory
            };
            let info = vk::SwapchainCreateInfoKHR::default()
                .image_format(format)
                .image_color_space(COLOR_SPACE)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(usage);
            let descriptor = texture::drawable_descriptor(format, extent.width, extent.height);
            let reached = texture::reaches(descriptor.usage, descriptor.pixel_format);
            let index = device.index_for(NEXT_DRAWABLE, reached, 0);
            let (index, own) = index.expect("an index for the drawable");
            // SAFETY: the image is the device's, of `info`'s format, size and usage, in the
            // undefined layout, with no other texture over it, and no command uses it.
            let made =
                unsafe { (device.rt()).new_drawable_texture(&descriptor, index, image, &info) };
            let refused = made.map(drop).err();
            if let Some(own) = own {
                device.indices().give_back(own);
            }
            // SAFETY: nothing used the image, and its texture is gone.
            unsafe {
                raw.device.destroy_image(image, None);
                raw.device.free_memory(memory, None);
            }
            let format = format.as_raw();
            assert!(refused.is_none(), "VkFormat {format}: {refused:?}");
        }
    }

    /// A traced frame of a window's swapchain over a headless surface, on the GPU the test holds:
    /// each take of its image writes `winacquire`, the wait for the image's fence `winfence`, and
    /// its present `winpresent`, all on the thread that draws, on the trace's clock (`cbdone`'s):
    /// each time a value holds is at or after the one before it, and none is after its line's own
    /// time; the last take answered an image, its fence signalled, and the present succeeded.
    #[test]
    fn a_traced_window_frame_writes_its_takes_and_present_on_vulkan() {
        // nextest runs each test in a process of its own, whose trace file is this one
        let path = std::env::temp_dir().join(format!("rvg-rt-window-{}.txt", std::process::id()));
        assert!(trace::to_file(&path));
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let Some(surface) = headless_surface(&device) else {
            std::fs::remove_file(&path).unwrap();
            return;
        };
        // SAFETY: the surface is live, of the device's instance, and the swapchain's alone.
        let made = unsafe { RtSwapchain::new(&device, surface) };
        let mut swapchain = made.expect("a swapchain over the headless surface");
        let queue = device.new_command_queue().expect("a command queue");
        let frame = take(&mut swapchain, (64, 48));
        let texture = swapchain.texture(frame).expect("the frame's drawable");
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let mut pass = rt::RenderPassDescriptor::default();
        let attachment = &mut pass.color_attachments[0];
        attachment.texture = Some(texture.rt().clone());
        attachment.load_action = rt::LoadAction::Clear;
        let clear = made.rt().render_command_encoder(&pass);
        clear.expect("a clear of the drawable").end_encoding();
        assert!(swapchain.encode_ready(frame, &made));
        assert_eq!(made.commit(), Ok(()));
        assert_eq!(swapchain.present(frame, &made), Present::Taken);
        made.wait_until_completed();
        drop(swapchain);
        trace::flush_before_death();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        // Each line of `kind`: its thread, then its time and its values.
        let lines = |kind: &str| -> Vec<(String, Vec<u64>)> {
            (text.lines())
                .map(|l| l.split(' ').collect::<Vec<_>>())
                .filter(|f| f.get(2) == Some(&kind))
                .map(|f| {
                    let at = f[0].parse::<u64>().unwrap();
                    let values = f[3..].iter().map(|v| v.parse::<u64>().unwrap());
                    (f[1].to_owned(), std::iter::once(at).chain(values).collect())
                })
                .collect()
        };
        let (takes, fences, presents) =
            (lines("winacquire"), lines("winfence"), lines("winpresent"));
        assert!(
            !takes.is_empty() && !fences.is_empty() && presents.len() == 1,
            "{text}"
        );
        let thread = &presents[0].0;
        for (th, f) in takes.iter().chain(&fences).chain(&presents) {
            assert_eq!(th, thread, "{text}");
            // The values are times but the last, which is the call's answer.
            let (&answer, times) = f[1..].split_last().unwrap();
            assert!(times[0] > 0 && answer <= 1, "{text}");
            assert!(times.windows(2).all(|w| w[0] <= w[1]), "{text}");
            assert!(times.last() <= Some(&f[0]), "{text}");
        }
        let answered =
            |lines: &[(String, Vec<u64>)]| lines.last().and_then(|(_, f)| f.last().copied());
        assert_eq!(answered(&takes), Some(1), "{text}");
        assert_eq!(answered(&fences), Some(1), "{text}");
        assert_eq!(answered(&presents), Some(1), "{text}");
    }

    /// A frame of a window's swapchain over a headless surface, on the GPU the test holds, with
    /// the window's times counted (`super::window_times`): its takes' `vkAcquireNextImageKHR`
    /// calls, one at least, its one `vkQueuePresentKHR` call and its wait for the presenting
    /// queue's lock, its swapchain's one `vkCreateSwapchainKHR` call, and, through a completed
    /// handler as the window's draw adds one, its command buffer's GPU time; each call took some
    /// time, and none longer than the period's in all.
    #[test]
    fn a_counted_window_frame_times_its_calls_and_gpu_time_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let Some(surface) = headless_surface(&device) else {
            return;
        };
        // SAFETY: the surface is live, of the device's instance, and the swapchain's alone.
        let made = unsafe { RtSwapchain::new(&device, surface) };
        let mut swapchain = made.expect("a swapchain over the headless surface");
        let queue = device.new_command_queue().expect("a command queue");
        window_times::count();
        let _ = window_times::take();
        let frame = take(&mut swapchain, (64, 48));
        let texture = swapchain.texture(frame).expect("the frame's drawable");
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let mut pass = rt::RenderPassDescriptor::default();
        let attachment = &mut pass.color_attachments[0];
        attachment.texture = Some(texture.rt().clone());
        attachment.load_action = rt::LoadAction::Clear;
        let clear = made.rt().render_command_encoder(&pass);
        clear.expect("a clear of the drawable").end_encoding();
        assert!(swapchain.encode_ready(frame, &made));
        let (ran, done) = std::sync::mpsc::channel();
        let handler = Box::new(move |info: crate::core::platform::command::CompletedInfo| {
            window_times::frame_ran(info.gpu_times_ns);
            let _ = ran.send(());
        });
        made.add_completed_handler(handler);
        assert_eq!(made.commit(), Ok(()));
        assert_eq!(swapchain.present(frame, &made), Present::Taken);
        made.wait_until_completed();
        let waited = done.recv_timeout(std::time::Duration::from_secs(10));
        waited.expect("the frame's completed handler ran");
        drop(swapchain);
        let counted = window_times::take();
        let (acquires, presents) = (counted.acquires, counted.presents);
        let (waits, frames) = (counted.present_lock_waits, counted.frames_on_gpu);
        let creates = counted.creates;
        assert!(acquires.count >= 1, "{counted:?}");
        assert_eq!(
            (presents.count, waits.count, frames.count, creates.count),
            (1, 1, 1, 1),
            "{counted:?}"
        );
        for spans in [acquires, presents, frames, creates] {
            assert!(spans.total > std::time::Duration::ZERO, "{counted:?}");
        }
        for spans in [acquires, presents, waits, frames, creates] {
            assert!(spans.longest <= spans.total, "{counted:?}");
        }
    }

    /// A window's swapchain over a headless surface, on the GPU the test holds, waiting for the
    /// presenting queue to idle (as at a window's end, or past [`RETIRED`] retired swapchains,
    /// without present fences) while rt's work runs there, holds the queue's lock only to enqueue
    /// its wait, not for the work's drain: another thread's call inside the lock (rt's own
    /// submissions, on every device, the presenting queue being the one queue rt submits on) goes
    /// on meanwhile. The work: fills of a Private buffer, passed to rt's `vkQueueSubmit2` before
    /// the wait begins, so the wait lasts at least their run. rt can schedule a command buffer
    /// that presents nothing before that call, which it counts (`Metrics::submissions`) inside the
    /// queue's lock: past the scheduling, the test waits for the count, 10 s at most. A wait under
    /// 40 ms, too short to tell a lock held for the drain from one let go of, fails the test.
    #[test]
    #[allow(clippy::disallowed_methods)] // a measurement, and real-time waits for the GPU's work
    fn a_wait_for_the_presenting_queue_to_idle_holds_its_lock_for_no_drain_on_vulkan() {
        const PRIVATE: u64 = 2 << 4;
        const FILL: u64 = 64 << 20;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let Some(surface) = headless_surface(&device) else {
            return;
        };
        // SAFETY: the surface is live, of the device's instance, and the swapchain's alone.
        let made = unsafe { RtSwapchain::new(&device, surface) };
        let mut swapchain = made.expect("a swapchain over the headless surface");
        let queue = device.new_command_queue().expect("a command queue");
        let buffer = device.new_buffer_of_length(FILL, PRIVATE);
        let buffer = buffer.expect("a Private buffer");
        // `count` fills of the buffer in a command buffer, committed.
        let fills = |count: u64| {
            let work = queue.command_buffer();
            let work = work.expect("a command buffer");
            let mut blit = work.rt().blit_command_encoder().expect("a blit encoder");
            for n in 0..count {
                let value = u8::try_from(n % 251).unwrap();
                blit.fill_buffer(buffer.rt(), 0..FILL, value)
                    .expect("a fill");
            }
            blit.end_encoding();
            assert_eq!(work.commit(), Ok(()));
            work
        };
        // Work for about 200 ms on the GPU at hand, sized from the time 16 fills ran there first:
        // the test's own wait for them also counts what a busy host adds.
        let timed = fills(16);
        timed.wait_until_completed();
        let (start, end) = (timed.rt().gpu_start_time(), timed.rt().gpu_end_time());
        let sixteen = end.saturating_sub(start).max(1);
        let count = (16 * 200_000_000 / sixteen).clamp(64, 16384);
        let submissions = || device.rt().counters().metrics().submissions;
        let before = submissions();
        let work = fills(count);
        work.rt().wait_until_scheduled().expect("scheduled");
        // Scheduled, the fills may still wait for rt's `vkQueueSubmit2`; once rt has counted it,
        // inside the queue's lock, the wait's fence goes behind them.
        let t0 = std::time::Instant::now();
        while submissions() == before {
            let waited = t0.elapsed();
            assert!(
                waited < std::time::Duration::from_secs(10),
                "rt passed no submission to vkQueueSubmit2 in {waited:?}"
            );
            std::thread::yield_now();
        }
        let (idle, held) = std::thread::scope(|scope| {
            let (started, start) = std::sync::mpsc::channel::<()>();
            let rt = device.rt();
            // Another thread's call inside the presenting queue's lock, 10 ms into the wait.
            let probe = scope.spawn(move || {
                start.recv().expect("the wait started");
                std::thread::sleep(std::time::Duration::from_millis(10));
                let t0 = std::time::Instant::now();
                rt.with_present_queue(|_| ());
                t0.elapsed()
            });
            let t0 = std::time::Instant::now();
            started.send(()).expect("the probe waits");
            swapchain.wait_idle("the test's wait");
            let idle = t0.elapsed();
            (idle, probe.join().expect("the probe ended"))
        });
        drop(swapchain);
        work.wait_until_completed();
        assert_eq!(work.status(), CommandBufferStatus::COMPLETED);
        assert!(
            idle >= std::time::Duration::from_millis(40),
            "the presenting queue idled in {idle:?} behind {count} fills submitted before the \
             wait: too short a wait to show where the lock was held"
        );
        assert!(
            held < idle / 4,
            "the lock was held {held:?} into a wait for the queue to idle of {idle:?}"
        );
    }

    /// A clear of `frame`'s drawable on `queue`, `swapchain`'s present of it encoded and the
    /// command buffer committed and waited for: the command buffer.
    fn clear_and_commit(
        device: &RtObj<RtDevice>,
        swapchain: &RtSwapchain,
        frame: Frame,
    ) -> RtObj<RtCommandBuffer> {
        let queue = device.new_command_queue().expect("a command queue");
        let texture = swapchain.texture(frame).expect("the frame's drawable");
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let mut pass = rt::RenderPassDescriptor::default();
        pass.color_attachments[0].texture = Some(texture.rt().clone());
        pass.color_attachments[0].load_action = rt::LoadAction::Clear;
        let clear = made.rt().render_command_encoder(&pass);
        clear.expect("a clear of the drawable").end_encoding();
        assert!(swapchain.encode_ready(frame, &made));
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        made
    }

    /// Once rt's device is lost, by `lose`, which answers the loss it made, a window's swapchain
    /// over a headless surface on the GPU the test holds makes no Vulkan call on it but its end's
    /// destroys (the module doc, "A lost device"): rt names that loss; a frame committed before it
    /// presents nothing; every draw, at its size or another, answers [`Acquired::Lost`] with no
    /// take, present or create counted and the swapchain made at the first draw kept, retiring
    /// none; a command buffer committed after it fails with the device lost, not in flight; and
    /// the swapchain's end commits no clear for the image taken and not presented, and waits on
    /// nothing. rt refuses nothing on the way, and the loss is logged.
    fn lost_swapchain(lose: impl FnOnce(&RtDevice, &mut RtSwapchain) -> rt::DeviceLoss) {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let Some(surface) = headless_surface(&device) else {
            return;
        };
        let before = refusals();
        let logs = crate::core::testkit::logs::capture();
        // SAFETY: the surface is live, of the device's instance, and the swapchain's alone.
        let made = unsafe { RtSwapchain::new(&device, surface) };
        let mut swapchain = made.expect("a swapchain over the headless surface");
        let size = (64, 48);
        let frame = take(&mut swapchain, size);
        let shown = clear_and_commit(&device, &swapchain, frame);
        assert_eq!(
            swapchain.present(frame, &shown),
            Present::Taken,
            "the frame before the loss"
        );
        let kept = take(&mut swapchain, size);
        let unshown = clear_and_commit(&device, &swapchain, kept);
        let raw = (swapchain.chain.as_ref()).map(|c| c.raw);
        assert!(!device.is_lost());
        let loss = lose(&device, &mut swapchain);
        assert!(device.is_lost(), "the device is lost");
        assert_eq!(device.rt().loss(), Some(loss), "rt's loss");
        window_times::count();
        let _ = window_times::take();
        assert_eq!(
            swapchain.present(kept, &unshown),
            Present::Nothing,
            "nothing is presented"
        );
        for size in [size, (80, 40), size] {
            assert!(
                matches!(swapchain.acquire(size), Acquired::Lost),
                "{size:?}"
            );
        }
        assert_eq!(
            swapchain.chain.as_ref().map(|c| c.raw),
            raw,
            "none made again"
        );
        assert_eq!(swapchain.extent(), Some(size));
        assert!(swapchain.retired.is_empty());
        let counted = window_times::take();
        assert_eq!(
            (
                counted.acquires.count,
                counted.presents.count,
                counted.creates.count
            ),
            (0, 0, 0),
            "{counted:?}"
        );
        // rt ends the device's work.
        let queue = device.new_command_queue().expect("a command queue");
        let late = queue.command_buffer();
        let late = late.expect("a command buffer");
        assert_eq!(late.commit(), Ok(()));
        late.wait_until_completed();
        assert_eq!(
            late.rt().error(),
            Some(rt::CommandBufferError::DeviceLost { in_flight: false }),
            "a commit after the loss"
        );
        // The end's retire: the image taken and not presented gets no clear, and no queue is made
        // for one.
        let chain = swapchain.retire();
        assert!(chain.is_some() && swapchain.settling.is_none());
        swapchain.retired.extend(chain);
        drop(swapchain);
        let lost: Vec<String> = (logs.take().into_iter())
            .filter(|(_, target, line)| target == TARGET && line.contains("rt's device is lost"))
            .map(|(_, _, line)| line)
            .collect();
        assert!(!lost.is_empty(), "the loss is logged");
        assert_eq!(refusals(), before);
    }

    /// rt's platform, its device on the GPU the test holds and a swapchain on it over a headless
    /// surface; `None` where [`headless_surface`] is.
    fn over_headless() -> Option<(RtPlatform, RtObj<RtDevice>, RtSwapchain)> {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let surface = headless_surface(&device)?;
        // SAFETY: the surface is live, of the device's instance, and the swapchain's alone.
        let made = unsafe { RtSwapchain::new(&device, surface) };
        let made = made.expect("a swapchain over the headless surface");
        Some((platform, device, made))
    }

    /// An image of `swapchain`'s as a take leaves it that the compositor still holds: its fence
    /// not signalled, no `drawable_acquired` made. The image is there, taken with a fence of the
    /// test's own, and the swapchain's fence signals at [`signal`] or never.
    fn awaited(swapchain: &mut RtSwapchain, size: (u64, u64)) -> Early {
        if swapchain.chain.is_none() {
            swapchain.remake(size).expect("a swapchain");
        }
        let raw = swapchain.chain.as_ref().expect("made above").raw;
        let vk = swapchain.vk.clone();
        // SAFETY: a fence of the test's, waited for before its destroy, on the live swapchain.
        let index = unsafe {
            let there = vk.create_fence(&vk::FenceCreateInfo::default(), None);
            let there = there.expect("a fence");
            let api = &swapchain.swapchain_api;
            let taken = api.acquire_next_image(raw, END_WAIT_NS, vk::Semaphore::null(), there);
            let (index, _) = taken.expect("an image");
            assert_eq!(vk.wait_for_fences(&[there], true, END_WAIT_NS), Ok(()));
            vk.destroy_fence(there, None);
            index
        };
        swapchain.pending = Some(index);
        Early::at(index)
    }

    /// The fence of `swapchain`'s image signals, as the compositor would signal it.
    fn signal(swapchain: &RtSwapchain) {
        let (vk, fence) = (&swapchain.vk, swapchain.fence);
        // SAFETY: no batch, and the fence unsignalled with nothing pending on it.
        let submit = |queue: vk::Queue| unsafe { vk.queue_submit(queue, &[], fence) };
        let submitted = swapchain.device.rt().with_present_queue(submit);
        assert_eq!(submitted, Ok(()));
        // SAFETY: the submission above signals it.
        let signalled = unsafe { vk.wait_for_fences(&[fence], true, END_WAIT_NS) };
        assert_eq!(signalled, Ok(()));
    }

    /// A clear of `early`'s image, recorded and not committed.
    fn cleared(
        device: &RtObj<RtDevice>,
        swapchain: &RtSwapchain,
        early: &Early,
    ) -> RtObj<RtCommandBuffer> {
        let texture = (swapchain.early_texture(early)).expect("the frame's drawable");
        let queue = device.new_command_queue().expect("a command queue");
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let mut pass = rt::RenderPassDescriptor::default();
        let attachment = &mut pass.color_attachments[0];
        attachment.texture = Some(texture.rt().clone());
        attachment.load_action = rt::LoadAction::Clear;
        let clear = made.rt().render_command_encoder(&pass);
        clear.expect("recorded before the wait").end_encoding();
        made
    }

    /// A frame recorded into an image the compositor still holds is presented once its fence has
    /// signalled. One dropped before that leaves the image to the next draw, which waits for the
    /// fence before it records. An image left pending at the swapchain's end is settled there
    #[test]
    fn a_frame_encoded_before_its_image_is_there_is_presented_on_vulkan() {
        let before = refusals();
        let Some((_platform, device, mut swapchain)) = over_headless() else {
            return;
        };
        let size = (64, 48);
        let present = |swapchain: &mut RtSwapchain, early, made: &RtObj<RtCommandBuffer>| {
            let frame = match swapchain.wait_ready(early) {
                Acquired::Image(frame) => frame,
                other => panic!("no frame: {other:?}"),
            };
            assert_eq!(swapchain.pending, None);
            assert_eq!(swapchain.held, Some(frame.index()));
            assert!(swapchain.encode_ready(frame, made));
            assert_eq!(made.commit(), Ok(()));
            assert_eq!(swapchain.present(frame, made), Present::Taken);
            made.wait_until_completed();
        };
        let early = awaited(&mut swapchain, size);
        let made = cleared(&device, &swapchain, &early);
        signal(&swapchain);
        present(&mut swapchain, early, &made);

        let dropped = awaited(&mut swapchain, size);
        drop(cleared(&device, &swapchain, &dropped));
        assert!(matches!(swapchain.wait_ready(dropped), Acquired::Retry));
        let index = swapchain.pending.expect("the image is kept");
        assert!(matches!(swapchain.acquire_deferred(size), Acquired::Retry));
        signal(&swapchain);
        let Acquired::Image(early) = swapchain.acquire_deferred(size) else {
            panic!("the image left pending");
        };
        assert_eq!((early.index(), swapchain.held), (index, Some(index)));
        let made = cleared(&device, &swapchain, &early);
        present(&mut swapchain, early, &made);

        let last = (0..100).find_map(|_| match swapchain.acquire_deferred(size) {
            Acquired::Image(early) => Some(early),
            _ => None,
        });
        assert_eq!(swapchain.pending, last.map(|early| early.index()));
        assert!(swapchain.pending.is_some(), "a take leaves its wait");
        drop(swapchain);
        assert_eq!(refusals(), before);
    }

    /// An encode beside the wait for an image is asked for only while the compositor holds the
    /// image, and only of a window the window system held for less time than the encode takes, in
    /// its last present and its takes since
    #[test]
    fn a_window_is_behind_only_where_the_window_system_did_not_hold_it_on_vulkan() {
        let Some((_platform, device, mut swapchain)) = over_headless() else {
            return;
        };
        let size = (64, 48);
        let early = awaited(&mut swapchain, size);
        swapchain.blocked = 1_000;
        assert!(swapchain.behind(&early, 1_001));
        assert!(!swapchain.behind(&early, 1_000), "held for as long");
        assert!(!swapchain.behind(&early, 0), "no encode timed yet");
        signal(&swapchain);
        assert!(!swapchain.behind(&early, u64::MAX), "the image is there");
        let frame = match swapchain.wait_ready(early) {
            Acquired::Image(frame) => frame,
            other => panic!("no frame: {other:?}"),
        };
        assert!(!swapchain.behind(&Early::at(frame.index()), u64::MAX));

        // A present counts its own call alone, and each take after it adds its wait.
        swapchain.blocked = u64::MAX;
        let made = clear_and_commit(&device, &swapchain, frame);
        assert_eq!(swapchain.present(frame, &made), Present::Taken);
        let present = swapchain.blocked;
        assert!(present < END_WAIT_NS, "{present}");
        let _ = take(&mut swapchain, size);
        assert!(swapchain.blocked > present);
    }

    /// A swapchain that presents with FIFO on a device that waits for a present to show numbers its
    /// presents and has each draw wait for its turn, a remake's first draw for no present of the
    /// swapchain before; one that presents with MAILBOX does neither, nor does one on macOS, where
    /// the test has it wait all the same
    #[test]
    fn a_fifo_window_waits_for_its_last_frame_to_show_on_vulkan() {
        let before = refusals();
        let Some((_platform, device, mut swapchain)) = over_headless() else {
            return;
        };
        let fifo = swapchain.mode == vk::PresentModeKHR::FIFO;
        assert_eq!(
            swapchain.present_wait.is_some(),
            fifo && device.has_present_wait() && crate::os::SHORT_WAITS
        );
        if !device.has_present_wait() {
            eprintln!("skipped: the device waits for no present to show");
            return;
        }
        swapchain.mode = vk::PresentModeKHR::FIFO;
        let raw = device.rt().raw();
        swapchain.present_wait = Some(khr::present_wait::Device::new(raw.instance, raw.device));
        swapchain.set_refresh(8_333_333);
        for n in 0..6 {
            let size = [(64, 48), (80, 40)][n / 3];
            let frame = take(&mut swapchain, size);
            let made = clear_and_commit(&device, &swapchain, frame);
            assert_eq!(swapchain.present(frame, &made), Present::Taken, "frame {n}");
        }
        let (Some(api), Some(chain)) = (&swapchain.present_wait, &swapchain.chain) else {
            panic!("made above");
        };
        // SAFETY: the swapchain is live, and this thread's.
        let last = unsafe { api.wait_for_present(chain.raw, 6, END_WAIT_NS) };
        assert_eq!(last, Ok(()), "the last present carried its number");
        assert!(swapchain.wait_turn());
        assert_eq!(swapchain.presents.made, 6);
        assert!(swapchain.turn.shown() >= 5, "{:?}", swapchain.turn);
        drop(swapchain);
        assert_eq!(refusals(), before);
    }

    /// A window of a new size takes its next image while a frame of the old size still runs: the
    /// old swapchain is kept until that frame has completed, its presents complete before it
    #[test]
    fn a_resize_waits_for_no_frame_of_the_old_size_on_vulkan() {
        if !crate::os::SHORT_WAITS {
            eprintln!("skipped: a window of a new size waits for its old frames on this OS");
            return;
        }
        let before = refusals();
        let Some((_platform, device, mut swapchain)) = over_headless() else {
            return;
        };
        let frame = take(&mut swapchain, (64, 48));
        let made = clear_and_commit(&device, &swapchain, frame);
        assert_eq!(swapchain.present(frame, &made), Present::Taken);
        // The image's last frame, as one that runs until the event is signalled.
        let event = device.rt().new_event().expect("an event");
        let queue = device.rt().new_command_queue(1).expect("a command queue");
        let running = queue.command_buffer().expect("a command buffer");
        (running.encode_wait_for_event(&event, 1)).expect("a wait for the event");
        running.commit().expect("committed");
        let image = swapchain.image_mut(frame.index()).expect("the image taken");
        image.last = Some(running.clone());
        // Signalled in the end whatever the swapchain waits for, so that a wait fails the test.
        let (end, ended) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let _ = ended.recv_timeout(std::time::Duration::from_secs(5));
                event.restore_signaled_value(1);
            });

            let frame = take(&mut swapchain, (80, 40));
            assert_ne!(running.status(), rt::CommandBufferStatus::Completed);
            let made = clear_and_commit(&device, &swapchain, frame);
            assert_eq!(swapchain.present(frame, &made), Present::Taken);
            if !swapchain.wait_fences(1) {
                swapchain.wait_idle("the test's");
            }
            swapchain.collect();
            assert!(swapchain.presents.done(1));
            assert_eq!(swapchain.retired.len(), 1, "its frame runs");
            end.send(()).expect("the thread waits");
        });
        assert!(running.wait_until_completed().is_ok());
        swapchain.collect();
        assert!(swapchain.retired.is_empty());
        drop(swapchain);
        assert_eq!(refusals(), before);
    }

    /// What stands for a display's window in a test that resizes it, and its surface: on Windows a
    /// window that is never shown, whose surface has its size.
    #[cfg(windows)]
    struct Stage(crate::os::HiddenWindow);

    #[cfg(windows)]
    impl Stage {
        fn new(device: &RtDevice, size: (i32, i32)) -> Option<(Stage, vk::SurfaceKHR)> {
            let window = crate::os::HiddenWindow::new(size);
            let (entry, instance) = device.instance().raw();
            let made = khr::win32_surface::Instance::new(entry, instance);
            // SAFETY: a live window, on rt's live instance, which enabled the extension.
            let surface = unsafe { made.create_win32_surface(&window.surface_info(), None) };
            let surface = surface.expect("a surface over the hidden window");
            let surfaces = khr::surface::Instance::new(entry, instance);
            let raw = device.rt().raw();
            let (physical, family) = (raw.physical_device, raw.queue_family_index);
            // SAFETY: the surface and the physical device are live, of one instance.
            let presents =
                unsafe { surfaces.get_physical_device_surface_support(physical, family, surface) };
            assert_eq!(presents, Ok(true));
            Some((Stage(window), surface))
        }

        fn fit(&self, size: (i32, i32)) {
            self.0.fit(size);
        }
    }

    /// What stands for a display's window in a test that resizes it, and its surface: a headless
    /// surface, which takes any size; `None` where [`headless_surface`] is.
    #[cfg(not(windows))]
    struct Stage;

    #[cfg(not(windows))]
    impl Stage {
        fn new(device: &RtDevice, _size: (i32, i32)) -> Option<(Stage, vk::SurfaceKHR)> {
            headless_surface(device).map(|surface| (Stage, surface))
        }

        fn fit(&self, _size: (i32, i32)) {}
    }

    /// A window resized at each frame, while the frame before it still renders on the GPU: the new
    /// size's image is there before that frame has ended, at each of the first [`RETIRED`] resizes
    /// of a swapchain, which wait for no old frame, and every frame holds its clear once it has.
    /// Each frame clears its drawable behind fills of a buffer, and is presented before they end.
    /// No event can hold such a frame back until the host has made its resize: a present waits for
    /// its frame to be scheduled, which one behind an unsignalled event is not. So the fills are
    /// about 50 ms at first, and where a frame had ended before its resize had an image, as on a
    /// loaded host, the test starts again with a new swapchain and twice the fills. A resize that
    /// waits for the frame before it is late at every length.
    ///
    /// A driver that renders on the CPU (lavapipe) ends the frame inside `vkQueuePresentKHR`
    /// (Mesa's `wsi_common_queue_present` waits for it where the device is a software one), so no
    /// presented frame runs at a resize there. The work in front of the resize is then a command
    /// buffer of the same fills, passed to `vkQueueSubmit2` once the frame was presented: a resize
    /// that waits for the queue is late behind it.
    ///
    /// The resizes past [`RETIRED`], each of which may wait for the oldest frame, or for the queue
    /// to idle, are made and their frames looked at, and not counted. On macOS a new size waits for
    /// the old frames. On Windows a driver may wait for them itself (`crate::swapchain`'s module
    /// doc, "Size"), so there the test asks for every frame, no refusal and a live device, and only
    /// says how often the image was there.
    #[test]
    #[allow(clippy::disallowed_methods)] // a measurement of the GPU's work
    fn a_resize_takes_its_next_image_while_the_old_frame_renders_on_vulkan() {
        const PRIVATE: u64 = 2 << 4;
        const FILL: u64 = 64 << 20;
        const FRAMES: usize = 12;
        /// How often the fills double: to about 1.6 s of them, below any driver's timeout.
        const DOUBLINGS: u32 = 5;
        if !crate::os::SHORT_WAITS {
            eprintln!("skipped: a window of a new size waits for its old frames on this OS");
            return;
        }
        let before = refusals();
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let filled = device.new_buffer_of_length(FILL, PRIVATE);
        let filled = filled.expect("a Private buffer");
        let fills = |to: &RtObj<RtCommandBuffer>, count: u64| {
            let mut blit = to.rt().blit_command_encoder().expect("a blit encoder");
            for n in 0..count {
                let value = u8::try_from(n % 251).unwrap();
                (blit.fill_buffer(filled.rt(), 0..FILL, value)).expect("a fill");
            }
            blit.end_encoding();
        };
        let t0 = std::time::Instant::now();
        let timed = queue.command_buffer().expect("a command buffer");
        fills(&timed, 16);
        assert_eq!(timed.commit(), Ok(()));
        timed.wait_until_completed();
        let per_fill = t0.elapsed().as_secs_f64() / 16.0;
        let first = (0.05 / per_fill.max(1e-6)).clamp(2.0, 4096.0) as u64;
        // rt counts a submission as it passes it to `vkQueueSubmit2`, which can be after the
        // command buffer is scheduled.
        let submissions = || device.rt().counters().metrics().submissions;
        let on_the_cpu = {
            let raw = device.rt().raw();
            // SAFETY: the instance listed the physical device and is alive.
            let properties =
                unsafe { (raw.instance).get_physical_device_properties(raw.physical_device) };
            properties.device_type == vk::PhysicalDeviceType::CPU
        };

        let sizes = [(64, 48), (80, 40)];
        let mut behind = 0;
        for doubled in 0..=DOUBLINGS {
            let Some((stage, surface)) = Stage::new(&device, sizes[0]) else {
                return;
            };
            // SAFETY: the surface is live, of the device's instance, and the swapchain's alone.
            let made = unsafe { RtSwapchain::new(&device, surface) };
            let mut swapchain = made.expect("a swapchain over the surface");
            let mut frames: Vec<(RtObj<RtCommandBuffer>, _, u64)> = Vec::new();
            // What runs in front of the next resize: the last frame, or the work behind it.
            let mut running: Option<RtObj<RtCommandBuffer>> = None;
            behind = 0;
            for n in 0..FRAMES {
                let (width, height) = sizes[n % 2];
                stage.fit((width, height));
                let (width, height) = (width.unsigned_abs(), height.unsigned_abs());
                let size = (u64::from(width), u64::from(height));
                let frame = take(&mut swapchain, size);
                let runs = (running.as_ref())
                    .is_some_and(|work| work.status() != CommandBufferStatus::COMPLETED);
                assert_eq!(swapchain.extent(), Some(size), "frame {n}");
                behind += usize::from(runs && n <= RETIRED);
                let texture = swapchain.texture(frame).expect("the frame's drawable");
                let length = size.0 * size.1 * 4;
                let read = device.new_buffer_of_length(length, 0);
                let read = read.expect("a Shared buffer");
                let made = queue.command_buffer().expect("a command buffer");
                let count = if n < RETIRED { first << doubled } else { first };
                fills(&made, if on_the_cpu { 1 } else { count });
                let mut pass = rt::RenderPassDescriptor::default();
                let attachment = &mut pass.color_attachments[0];
                attachment.texture = Some(texture.rt().clone());
                attachment.load_action = rt::LoadAction::Clear;
                attachment.clear_color = rt::ClearColor {
                    red: 1.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 1.0,
                };
                let clear = made.rt().render_command_encoder(&pass);
                clear.expect("a clear of the drawable").end_encoding();
                let mut blit = made.rt().blit_command_encoder().expect("a blit encoder");
                let copied = blit.copy_from_texture_to_buffer(
                    texture.rt(),
                    rt::TexturePlace::default(),
                    [width, height, 1],
                    read.rt(),
                    rt::BufferLayout {
                        offset: 0,
                        bytes_per_row: size.0 * 4,
                        bytes_per_image: length,
                    },
                );
                copied.expect("a copy out of the drawable");
                blit.end_encoding();
                assert!(swapchain.encode_ready(frame, &made), "frame {n}");
                assert_eq!(made.commit(), Ok(()));
                assert_eq!(swapchain.present(frame, &made), Present::Taken, "frame {n}");
                running = Some(if on_the_cpu {
                    let work = queue.command_buffer().expect("a command buffer");
                    fills(&work, count);
                    let before = submissions();
                    assert_eq!(work.commit(), Ok(()));
                    let t0 = std::time::Instant::now();
                    while submissions() == before {
                        assert!(t0.elapsed().as_secs() < 30, "frame {n}: never submitted");
                        std::thread::yield_now();
                    }
                    work
                } else {
                    made.clone_ref()
                });
                frames.push((made, read, length));
                if !cfg!(windows) && n <= RETIRED && behind < n {
                    break;
                }
            }
            if let Some(work) = running {
                work.wait_until_completed();
            }
            for (n, (made, read, length)) in frames.iter().enumerate() {
                made.wait_until_completed();
                assert_eq!(made.status(), CommandBufferStatus::COMPLETED, "frame {n}");
                let at: HostPtr = read.contents();
                let length = usize::try_from(*length).expect("a small frame");
                // SAFETY: a live Shared buffer's contents, `length` bytes long.
                let bytes = unsafe { std::slice::from_raw_parts(at.as_ptr::<u8>(), length) };
                // `BGRA8Unorm`: opaque red.
                assert!(bytes.chunks(4).all(|p| p == [0, 0, 255, 255]), "frame {n}");
            }
            let images = swapchain.chain.as_ref().map(|c| c.images.len());
            let fifo = swapchain.mode == vk::PresentModeKHR::FIFO;
            println!(
                "resized with the frame before running: {behind} of the first {RETIRED} times, {} \
                 fills a frame, {} frames, FIFO {fifo}, {images:?} images, present fences {}, a \
                 present wait {}",
                first << doubled,
                frames.len(),
                swapchain.has_present_fences(),
                device.has_present_wait()
            );
            drop(swapchain);
            if cfg!(windows) || behind == RETIRED {
                break;
            }
        }
        assert!(
            cfg!(windows) || behind == RETIRED,
            "{behind} of the first {RETIRED} times"
        );
        assert!(!device.is_lost());
        assert_eq!(refusals(), before);
    }

    /// An image whose fence does not signal in time is a retry and stays taken: each draw waits for
    /// its fence again, the first after it signals presents it, a draw at another size makes the
    /// swapchain again with the fence settled, and so does the swapchain's end
    #[test]
    fn an_image_the_compositor_still_holds_is_kept_for_the_next_draw_on_vulkan() {
        let before = refusals();
        let Some((_platform, device, mut swapchain)) = over_headless() else {
            return;
        };
        let size = (64, 48);
        let index = awaited(&mut swapchain, size).index();
        for _ in 0..2 {
            assert!(matches!(swapchain.acquire(size), Acquired::Retry));
            assert_eq!((swapchain.pending, swapchain.held), (Some(index), None));
        }
        signal(&swapchain);
        let Acquired::Image(frame) = swapchain.acquire(size) else {
            panic!("the image kept");
        };
        assert_eq!((frame.index(), swapchain.pending), (index, None));
        let made = clear_and_commit(&device, &swapchain, frame);
        assert_eq!(swapchain.present(frame, &made), Present::Taken);

        let _ = awaited(&mut swapchain, size);
        signal(&swapchain);
        let fence = swapchain.fence;
        let frame = take(&mut swapchain, (80, 40));
        assert_eq!((swapchain.fence, swapchain.pending), (fence, None));
        let made = clear_and_commit(&device, &swapchain, frame);
        assert_eq!(swapchain.present(frame, &made), Present::Taken);

        let _ = awaited(&mut swapchain, (80, 40));
        signal(&swapchain);
        drop(swapchain);
        assert_eq!(refusals(), before);
    }

    /// A draw's wait for its image in steps goes on while the compositor holds the image, for
    /// [`WAIT_NS`] in all and no longer with the wait after it, and is over once its fence has
    /// signalled. Where there is no wait it is over at once
    #[test]
    fn a_wait_in_steps_ends_as_the_image_is_there_on_vulkan() {
        let Some((_platform, device, mut swapchain)) = over_headless() else {
            return;
        };
        let size = (64, 48);
        let early = awaited(&mut swapchain, size);
        let index = early.index();
        assert!(!swapchain.there_soon(&early), "held");
        signal(&swapchain);
        assert!(swapchain.there_soon(&early));
        let Acquired::Image(frame) = swapchain.wait_ready(early) else {
            panic!("the image waited for");
        };
        assert!(swapchain.waiting.is_none());
        assert!(
            swapchain.there_soon(&Early::at(index)),
            "nothing to wait for"
        );
        let made = clear_and_commit(&device, &swapchain, frame);
        assert_eq!(swapchain.present(frame, &made), Present::Taken);

        let early = awaited(&mut swapchain, size);
        let mut steps = 1;
        while !swapchain.there_soon(&early) {
            steps += 1;
        }
        assert!((2..=WAIT_NS / TAKE_NS + 1).contains(&steps), "{steps}");
        let left = swapchain.waiting.as_ref().map(Waiting::left);
        assert!(left.is_some_and(|left| left <= TAKE_NS), "{left:?}");
        assert!(matches!(swapchain.wait_ready(early), Acquired::Retry));
        assert!(swapchain.waiting.is_none(), "the next draw waits anew");
        signal(&swapchain);
    }

    /// A swapchain whose surface a call of its answered lost, a present's included, makes no other
    /// over it: its draws end, for a new surface, though the driver would still make one.
    #[test]
    fn a_lost_surface_s_swapchain_ends_its_draws_on_vulkan() {
        let Some((_platform, _device, mut swapchain)) = over_headless() else {
            return;
        };
        let _ = take(&mut swapchain, (64, 48));
        let _ = swapchain.refused_by("vkQueuePresentKHR", vk::Result::ERROR_SURFACE_LOST_KHR);
        let after = swapchain.acquire_deferred((64, 48));
        assert!(matches!(after, Acquired::Failed), "{after:?}");
    }

    /// A Vulkan call of a window's swapchain that answers `VK_ERROR_DEVICE_LOST` (here its
    /// create's refusal, as on Intel's Windows driver after rt's device was lost) is rt's device's
    /// loss, reported to rt (`Device::report_loss`), which names that call and result; the
    /// swapchain makes no Vulkan call on the device from then on but its end's destroys
    /// ([`lost_swapchain`]).
    #[test]
    fn a_lost_device_s_swapchain_makes_no_vulkan_call_but_its_end_s_destroys_on_vulkan() {
        lost_swapchain(|_, swapchain| {
            let _ = swapchain.refused_by("vkCreateSwapchainKHR", vk::Result::ERROR_DEVICE_LOST);
            rt::DeviceLoss {
                call: "vkCreateSwapchainKHR",
                result: vk::Result::ERROR_DEVICE_LOST,
                fault: None,
            }
        });
    }

    /// A loss of rt's own, as at a submission of rt's that meets it (here reported as rt's
    /// `vkQueueSubmit2`), stops a window's swapchain from rt's `Device::loss` alone, before any
    /// command buffer has failed with the device lost: it makes no Vulkan call on the device from
    /// then on but its end's destroys ([`lost_swapchain`]).
    #[test]
    fn a_swapchain_makes_no_vulkan_call_from_rt_s_own_loss_on_vulkan() {
        lost_swapchain(|device, _| {
            let loss = rt::DeviceLoss {
                call: "vkQueueSubmit2",
                result: vk::Result::ERROR_DEVICE_LOST,
                fault: None,
            };
            device.rt().report_loss(loss.clone());
            loss
        });
    }

    /// The surfaces the fake driver of [`refusing_driver`] made, and those it destroyed.
    static FAKE_SURFACES: [std::sync::atomic::AtomicU32; 2] =
        [const { std::sync::atomic::AtomicU32::new(0) }; 2];

    /// The fake driver's Wayland surface, which its queue family 0 does not present to.
    const FAKE_WAYLAND: u64 = 0x5701;

    /// The fake driver's Xlib surface, which its queue family 0 presents to.
    const FAKE_XLIB: u64 = 0x5801;

    /// Its Xlib surface of [`DEEP_WINDOW`], which that family presents to as well.
    const FAKE_DEEP: u64 = 0x5802;

    /// The X window of a screen of 30 bits, whose surface offers `A2R10G10B10_UNORM_PACK32` alone.
    const DEEP_WINDOW: std::ffi::c_ulong = 0x40_0030;

    /// A driver answering as the user's report's did (an RTX 4060 Laptop GPU beside the Intel GPU
    /// KWin composites on, NVIDIA 620.73.04): yes to Vulkan's per-platform questions, of Wayland
    /// and of Xlib, which name no window; no for a Wayland window's surface and yes for an X11
    /// window's (`vkGetPhysicalDeviceSurfaceSupportKHR`, as vulkaninfo's per-surface lists showed),
    /// each surface offering `B8G8R8A8_UNORM` in `SRGB_NONLINEAR`, but [`DEEP_WINDOW`]'s, which
    /// offers what Mesa's of a screen of 30 bits does, and MAILBOX, where the other offers
    /// FIFO_LATEST_READY. Its `vkGetInstanceProcAddr`, answering those commands and no others; it counts the surfaces made and destroyed ([`FAKE_SURFACES`]).
    unsafe extern "system" fn refusing_driver(
        _instance: vk::Instance,
        name: *const std::ffi::c_char,
    ) -> vk::PFN_vkVoidFunction {
        use std::ffi::{c_ulong, c_void};
        use std::sync::atomic::Ordering;

        use ash::vk::Handle as _;
        unsafe extern "system" fn per_platform_wayland(
            _: vk::PhysicalDevice,
            _: u32,
            _: *mut c_void,
        ) -> vk::Bool32 {
            vk::TRUE
        }
        unsafe extern "system" fn per_platform_xlib(
            _: vk::PhysicalDevice,
            _: u32,
            _: *mut c_void,
            _: c_ulong,
        ) -> vk::Bool32 {
            vk::TRUE
        }
        /// A surface made: `made` written to `surface`.
        unsafe fn create(made: u64, surface: *mut vk::SurfaceKHR) -> vk::Result {
            FAKE_SURFACES[0].fetch_add(1, Ordering::Relaxed);
            // SAFETY: the command's out pointer.
            unsafe { surface.write(vk::SurfaceKHR::from_raw(made)) };
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn create_wayland(
            _: vk::Instance,
            _: *const vk::WaylandSurfaceCreateInfoKHR<'_>,
            _: *const vk::AllocationCallbacks<'_>,
            surface: *mut vk::SurfaceKHR,
        ) -> vk::Result {
            // SAFETY: the command's out pointer.
            unsafe { create(FAKE_WAYLAND, surface) }
        }
        unsafe extern "system" fn create_xlib(
            _: vk::Instance,
            info: *const vk::XlibSurfaceCreateInfoKHR<'_>,
            _: *const vk::AllocationCallbacks<'_>,
            surface: *mut vk::SurfaceKHR,
        ) -> vk::Result {
            // SAFETY: the command's create info.
            let deep = unsafe { (*info).window } == DEEP_WINDOW;
            // SAFETY: the command's out pointer.
            unsafe { create(if deep { FAKE_DEEP } else { FAKE_XLIB }, surface) }
        }
        unsafe extern "system" fn support(
            _: vk::PhysicalDevice,
            _: u32,
            surface: vk::SurfaceKHR,
            supported: *mut vk::Bool32,
        ) -> vk::Result {
            // SAFETY: the command's out pointer.
            unsafe { supported.write(vk::Bool32::from(surface.as_raw() != FAKE_WAYLAND)) };
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn formats(
            _: vk::PhysicalDevice,
            surface: vk::SurfaceKHR,
            count: *mut u32,
            formats: *mut vk::SurfaceFormatKHR,
        ) -> vk::Result {
            let format = vk::SurfaceFormatKHR {
                format: match surface.as_raw() {
                    FAKE_DEEP => vk::Format::A2R10G10B10_UNORM_PACK32,
                    _ => vk::Format::B8G8R8A8_UNORM,
                },
                color_space: COLOR_SPACE,
            };
            // SAFETY: the command's out pointers, `formats` of `*count` entries where given.
            unsafe {
                if !formats.is_null() && *count >= 1 {
                    formats.write(format);
                }
                count.write(1);
            }
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn present_modes(
            _: vk::PhysicalDevice,
            surface: vk::SurfaceKHR,
            count: *mut u32,
            modes: *mut vk::PresentModeKHR,
        ) -> vk::Result {
            let newest = match surface.as_raw() {
                FAKE_DEEP => vk::PresentModeKHR::MAILBOX,
                _ => FIFO_LATEST_READY,
            };
            // SAFETY: the command's out pointers, `modes` of `*count` entries where given.
            unsafe {
                if !modes.is_null() && *count >= 2 {
                    modes.write(vk::PresentModeKHR::FIFO);
                    modes.add(1).write(newest);
                }
                count.write(2);
            }
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn destroy(
            _: vk::Instance,
            _: vk::SurfaceKHR,
            _: *const vk::AllocationCallbacks<'_>,
        ) {
            FAKE_SURFACES[1].fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: the command's name, a C string.
        let name = unsafe { std::ffi::CStr::from_ptr(name) };
        let found: *const () = match name.to_bytes() {
            b"vkGetPhysicalDeviceWaylandPresentationSupportKHR" => per_platform_wayland as _,
            b"vkGetPhysicalDeviceXlibPresentationSupportKHR" => per_platform_xlib as _,
            b"vkCreateWaylandSurfaceKHR" => create_wayland as _,
            b"vkCreateXlibSurfaceKHR" => create_xlib as _,
            b"vkGetPhysicalDeviceSurfaceSupportKHR" => support as _,
            b"vkGetPhysicalDeviceSurfaceFormatsKHR" => formats as _,
            b"vkGetPhysicalDeviceSurfacePresentModesKHR" => present_modes as _,
            b"vkDestroySurfaceKHR" => destroy as _,
            _ => return None,
        };
        // SAFETY: a function of the named command's type, which its caller calls as that type.
        Some(unsafe { std::mem::transmute::<*const (), unsafe extern "system" fn()>(found) })
    }

    /// A device whose queue family a window's surface refuses, while Vulkan's per-platform
    /// question of its window system, which names no window, answers yes: a user's report, a
    /// laptop's NVIDIA GPU under KWin, whose window opened through Wayland on that yes and stayed
    /// empty, its swapchain refused ([`refusing_driver`]). Asked of a window before any display's
    /// window opens, it presents to no Wayland window, saying why as the swapchain does, and to
    /// X11 windows, so the windows open through X11, those of a screen of 30 bits too, whose
    /// surface offers 10 bits a channel alone; each surface the question made is destroyed, the
    /// refused one too. The answer says whether the window is presented to with the newest frame:
    /// not by FIFO alone, nor by FIFO_LATEST_READY on a device without its feature. Fake commands:
    /// no GPU
    #[test]
    fn a_device_whose_queue_family_a_wayland_surface_refuses_presents_to_x11_windows_alone() {
        use ash::vk::Handle as _;
        let commands = ash::StaticFn {
            get_instance_proc_addr: refusing_driver,
        };
        // SAFETY: the fake driver's commands, which live for the process.
        let entry = unsafe { ash::Entry::from_static_fn(commands.clone()) };
        // SAFETY: as above.
        let instance = unsafe { ash::Instance::load(&commands, vk::Instance::from_raw(0x1)) };
        let physical = vk::PhysicalDevice::from_raw(0x2);
        let (display, window) = (std::ptr::NonNull::dangling().as_ptr(), 0x40_0001);
        let wayland = WindowSystem::Wayland {
            display,
            surface: std::ptr::NonNull::dangling().as_ptr(),
        };
        let x11 = WindowSystem::Xlib { display, window };
        let asked_of = |latest_ready, system| {
            // SAFETY: the fake driver's instance and physical device; it reads none of the
            // windows' pointers.
            unsafe { presents_to_window(&entry, &instance, physical, 0, latest_ready, system) }
        };
        let asked = |system| asked_of(false, system);
        let newest = |newest| Ok(PresentsTo { newest });
        assert_eq!(
            asked(wayland),
            Err(Refused(
                "queue family 0 does not present to the window's surface".to_owned()
            ))
        );
        assert_eq!(asked(x11), newest(false));
        assert_eq!(asked_of(true, x11), newest(true));
        let window = DEEP_WINDOW;
        assert_eq!(asked(WindowSystem::Xlib { display, window }), newest(true));
        let counted = FAKE_SURFACES
            .each_ref()
            .map(|n| n.load(std::sync::atomic::Ordering::Relaxed));
        assert_eq!(counted, [4, 4], "surfaces made, destroyed");
    }

    /// A swapchain that presents with FIFO_LATEST_READY, where the device and the surface have it:
    /// whatever the surface offers beside it, its frames are taken with no refusal, on the images
    /// the mode asks for, and no draw waits for its turn
    #[test]
    fn a_window_presents_with_fifo_latest_ready_on_vulkan() {
        let before = refusals();
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let Some((_stage, surface)) = Stage::new(&device, (128, 96)) else {
            return;
        };
        let (entry, instance) = device.instance().raw();
        let api = khr::surface::Instance::new(entry, instance);
        let physical = device.rt().raw().physical_device;
        // SAFETY: the physical device and the surface are live, of one instance.
        let offered = unsafe { api.get_physical_device_surface_present_modes(physical, surface) };
        let offered = offered.expect("the surface's modes");
        // SAFETY: the surface is live, and the swapchain's from here on.
        let mut swapchain = unsafe { RtSwapchain::new(&device, surface) }.expect("a swapchain");
        let picked = present_mode(&offered, device.has_fifo_latest_ready());
        assert_eq!(swapchain.mode.as_raw(), picked.as_raw());
        if !device.has_fifo_latest_ready() || !offered.contains(&FIFO_LATEST_READY) {
            eprintln!("skipped: the device or the surface has no FIFO_LATEST_READY");
            return;
        }
        (swapchain.mode, swapchain.present_wait) = (FIFO_LATEST_READY, None);
        for n in 0..8 {
            let frame = take(&mut swapchain, (128, 96));
            let made = clear_and_commit(&device, &swapchain, frame);
            assert_eq!(swapchain.present(frame, &made), Present::Taken, "frame {n}");
        }
        let images = (swapchain.chain.as_ref()).map_or(0, |c| c.images.len());
        assert!(images >= 3, "{images} images");
        drop(swapchain);
        assert!(!device.is_lost());
        assert_eq!(refusals(), before);
    }
}
