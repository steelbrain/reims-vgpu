//! A display window's swapchain on the rt platform's device ([`RtSwapchain`]): what reims-vgpu's
//! window sink on the rt platform presents through. It follows rt's presenting contract (rt's
//! guide, "Presenting"): the swapchain, the surface, the acquires, the presents and their pacing
//! are ours, and rt renders into the swapchain's images, each a drawable texture of rt's
//! (`Device::new_drawable_texture`) on the process's one device. Nothing is exported, imported or
//! copied.
//!
//! **What it shares with the Vulkan platform's swapchain** (`crate::swapchain`, whose module doc
//! has the reasons and the measurements): the surface's checks (`B8G8R8A8_UNORM` in
//! `SRGB_NONLINEAR`), the present mode (MAILBOX where offered, else FIFO) and the images asked
//! for, their usage ([`image_usage`]), the size ([`extent_for`]), the take of an image in calls of
//! 1 ms for up to 33 ms ([`take_image`]), the remake that hands the old
//! swapchain over as `oldSwapchain` ([`remake`]), the retired swapchains destroyed once their
//! presents are known complete, from present fences or Vulkan's rules ([`Presents`], [`Fences`]),
//! and the one lock every call into the window system runs under ([`WSI`]), which the two
//! platforms' windows share.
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
//! **Each frame, in rt's order.** Two binary semaphores (acquire and ready) are popped from the
//! swapchain's pools (or created, retrying on out-of-memory errors) before `vkAcquireNextImageKHR`
//! takes the next image with the acquire semaphore and no CPU fence; then
//! [`RtSwapchain::encode_acquire`] records `acquire_drawable` on the frame's command buffer,
//! queueing the GPU wait on the acquire semaphore and moving the image to its home layout before
//! the display's encoders draw into the image's texture; [`RtSwapchain::encode_ready`] records
//! `present_drawable` with the frame's ready binary semaphore before the commit; then the commit,
//! `wait_until_scheduled`, and, where the command buffer did not end without running,
//! `vkQueuePresentKHR` on rt's presenting queue (`Device::with_present_queue`), waiting on that
//! ready semaphore ([`RtSwapchain::present`]). Completed in-flight command buffers recycle their
//! acquire semaphore and the image's prior ready semaphore back to the pools and advance
//! [`Presents`] ([`RtSwapchain::drain_retired`]). A command buffer that ends in error or is
//! abandoned before completing signals nothing to present: nothing is presented, the swapchain is
//! marked stale to be made again, and its semaphores are classified as `Dirty::Unsettled` (if
//! the acquire binary wait was never submitted, recycling the unused ready semaphore at once) or
//! `Dirty::Consumed` (if the binary wait was already submitted, so cleanup never double-waits it).
//! An image taken for a frame that then encodes nothing stays held with its acquire and ready
//! semaphores for the next draw.
//!
//! **The presenting queue** is the one queue rt submits all its work on, on every device, under
//! the lock every submission of rt's takes: a present holds rt's submissions while it runs, and
//! they run after it. A present takes [`WSI`] before it. No present goes on any other queue, and
//! the library takes no queue of rt's device: a present on a second queue of the family rt
//! submits on lost the device on GTX 10-series cards (docs/lessons.md). The test
//! `presents_stay_on_rt_s_one_queue` (the crate's `tests/one_queue.rs`) fails at a call of either
//! anywhere but this module's present and the VA-API arm's own device.
//!
//! **Its calls are timed** for the host's summary, where it counts them
//! ([`super::window_times`]): each `vkAcquireNextImageKHR` call and each `vkQueuePresentKHR` call,
//! each present's wait before its call for rt's lock of the presenting queue, and each
//! `vkCreateSwapchainKHR` call.
//!
//! **Destroying a swapchain** (rt's guide, "Destroying a swapchain"). Every in-flight command
//! buffer that drew into or presented one of its images has completed, waited for and drained as
//! it retires, and so has each of its presents (above). An image still held (taken and not
//! committed or presented since) returns its unused ready semaphore to the pool and is settled by
//! committing a minimal `acquire_drawable` command buffer on an rt command queue of the
//! swapchain's own, whose work rt submits on its one queue as it does all its work, and waiting
//! for it to consume the acquire semaphore and move the image home
//! ([`RtSwapchain::settle_acquired`]); if that fails or the device is lost, the acquire semaphore
//! joins `dirty` (`Dirty::Unsettled` or `Dirty::Consumed`). Any `Dirty::Unsettled` semaphores are
//! then consumed by a standalone `vkQueueSubmit2` wait and all `Dirty::{Unsettled, Consumed}`
//! semaphores are destroyed only after `vkDeviceWaitIdle` establishes completion
//! ([`RtSwapchain::clean_dirty`]). Then retired swapchains' images' textures go, then their
//! last-present ready semaphores and the swapchain itself, and at `Drop` the pooled semaphores
//! go too. The settling command buffer is on the device's list of command buffers in flight from
//! before its commit until the wait returns, so a loss's lines name it with the swapchain image
//! (`super::fault`'s docs, "The command buffers in flight"), outside the commit order the
//! platform's own indices go back by.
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
//! remake, and no settling command buffer or dirty-semaphore cleanup at a retire. Every draw answers [`Acquired::Lost`] at once, and a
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
use crate::core::platform::Handle as _;
use crate::core::platform::os::Clock as _;
use crate::core::sync::MutexGuard;
use crate::core::trace;
use crate::swapchain::{
    Acquired, COLOR_SPACE, END_WAIT_NS, FIFO_IMAGES, FORMAT, Fences, Frame, MAILBOX_IMAGES,
    Presents, RETIRED, Refused, Remaking, Unmade, WSI, WindowSystem, extent_for, image_usage,
    present_mode, refused, remake, take_image,
};

use super::RtObj;
use super::command::RtCommandBuffer;
use super::device::RtDevice;
use super::fault::{CommittedBy, Flight};
use super::texture::{self, RtTexture};
use super::unbuilt::{class, classed, rt_refused};
use super::window_times;

/// The log target.
const TARGET: &str = "reims_vgpu_vulkan::rt_swapchain";

/// The call rt's refusals of a drawable's texture and of its acquire are counted under.
const NEXT_DRAWABLE: &str = "nextDrawable";

/// The call rt's refusals of a present are counted under.
const PRESENT_DRAWABLE: &str = "presentDrawable:";

/// A swapchain's settling acquire at its retire of an image taken and not presented
/// ([`RtSwapchain::settle_acquired`]), as the device's list of command buffers in flight holds it
/// (`super::fault`'s docs, "The command buffers in flight"): a command buffer of the host's own,
/// committed now, outside the commit order, carrying `acquire_drawable` with no render encoder.
fn retire_acquire() -> Flight {
    Flight {
        cb: None,
        part: None,
        by: CommittedBy::SwapchainRetire,
        committed: super::fault::wall_now(),
        encoders: Vec::new(),
    }
}

/// Whether queue family `family` of `physical` presents to `surface` as a swapchain over it asks
/// ([`RtSwapchain::new`], and [`RtSwapchain::presents_to`] before any window opens): the surface
/// supports presenting from the family (`vkGetPhysicalDeviceSurfaceSupportKHR`), and offers
/// `B8G8R8A8_UNORM` in `SRGB_NONLINEAR`; why not where it does not.
///
/// # Safety
///
/// `surface` and `physical` are live, of the instance `api` is of.
unsafe fn presents(
    api: &khr::surface::Instance,
    physical: vk::PhysicalDevice,
    family: u32,
    surface: vk::SurfaceKHR,
) -> Result<(), Refused> {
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
    if !formats
        .iter()
        .any(|f| f.format == FORMAT && f.color_space == COLOR_SPACE)
    {
        return Err(Refused(
            "the window's surface offers no B8G8R8A8_UNORM in SRGB_NONLINEAR".to_owned(),
        ));
    }
    Ok(())
}

/// [`RtSwapchain::presents_to`]'s question, on the instance whose commands `entry` and `instance`
/// load: a surface of `system`'s window (`vkCreateWaylandSurfaceKHR` or `vkCreateXlibSurfaceKHR`),
/// [`presents`] of it for queue family `family` of `physical`, and the surface destroyed, whatever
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
    system: WindowSystem,
) -> Result<(), Refused> {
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
    let answer = unsafe { presents(&api, physical, family, surface) };
    // SAFETY: the surface is this call's, and nothing was made of it.
    unsafe { api.destroy_surface(surface, None) };
    answer
}

/// One image of the swapchain.
struct Image {
    /// rt's drawable texture over it.
    texture: RtObj<RtTexture>,
    /// Ready semaphore and present sequence of its last `vkQueuePresentKHR`, if any.
    last_present: Option<(vk::Semaphore, u64)>,
}

type InFlight = (
    rt::CommandBuffer,
    Option<vk::Semaphore>,
    Option<(vk::Semaphore, u64)>,
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dirty {
    Unsettled,
    Consumed,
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
    /// The number of its last present, 0 where none was made.
    fn last_present(&self) -> u64 {
        self.images
            .iter()
            .fold(0, |m, i| m.max(i.last_present.map_or(0, |p| p.1)))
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
    /// The present mode.
    mode: vk::PresentModeKHR,
    /// Pooled acquire semaphores reused after their consuming command buffer completes.
    acquire_pool: Vec<vk::Semaphore>,
    /// Pooled ready semaphores reused after the next draw on the same image completes.
    ready_pool: Vec<vk::Semaphore>,
    /// Submitted display command buffers whose acquire and prior ready semaphores await retirement.
    in_flight: Vec<InFlight>,
    /// Semaphores left unsettled or already consumed by failed or abandoned frames, destroyed after
    /// `vkDeviceWaitIdle`.
    dirty: Vec<(vk::Semaphore, Dirty)>,
    /// Whether a standalone cleanup `vkQueueSubmit2` has not yet been covered by `vkDeviceWaitIdle`.
    unidled_standalone_submit: bool,
    /// The swapchain, once made.
    chain: Option<Chain>,
    /// Swapchains retired, kept until nothing uses them.
    retired: Vec<Chain>,
    /// The presents made, and the newest known complete.
    presents: Presents,
    /// The presents' fences, where the device has present fences.
    fences: Option<Fences>,
    /// The swapchain is out of date, or suboptimal: the next draw makes it again.
    stale: bool,
    /// An image taken and not yet committed/presented, kept for the next draw or settled on retire.
    held: Option<(u32, vk::Semaphore, vk::Semaphore)>,
    /// The surface is lost: no swapchain will be made of it.
    lost: bool,
    /// The last making of the swapchain was refused, which was logged: the next refusal is not.
    refusing: bool,
    /// The image counts the last line of its present mode gave: the images asked for and those
    /// made ([`RtSwapchain::make`]).
    told: Option<(u32, usize)>,
    /// The rt command queue a retire commits its settling acquires on
    /// ([`RtSwapchain::settle_acquired`]), made at the first, whose work rt submits on its one
    /// queue as it does all its work.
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
        !self.swapchain.device_lost() && !self.swapchain.retired.is_empty()
    }

    fn end_retired(&mut self) {
        if self.swapchain.device_lost() {
            return;
        }
        self.swapchain
            .end_retired("a swapchain made with none to hand over");
    }

    fn make(&mut self, old: Option<&Chain>) -> Result<Chain, Unmade> {
        if old.is_none() && !self.swapchain.retired.is_empty() {
            return Err(Unmade::Unasked(Refused(
                "retired swapchains await dirty acquire cleanup".to_owned(),
            )));
        }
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
    /// present to the surface, or it offers no `B8G8R8A8_UNORM` in `SRGB_NONLINEAR`.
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
        unsafe { presents(&surface_api, physical, family, surface) }.map_err(destroy)?;
        // SAFETY: as above.
        let modes =
            unsafe { surface_api.get_physical_device_surface_present_modes(physical, surface) }
                .map_err(|e| destroy(refused("vkGetPhysicalDeviceSurfacePresentModesKHR", e)))?;
        let mode = present_mode(&modes);
        drop(wsi);
        let fences = device.has_present_fences().then(Fences::default);
        Ok(RtSwapchain {
            device: device.clone_ref(),
            vk,
            physical,
            surface_api,
            swapchain_api,
            surface,
            mode,
            acquire_pool: Vec::new(),
            ready_pool: Vec::new(),
            in_flight: Vec::new(),
            dirty: Vec::new(),
            unidled_standalone_submit: false,
            chain: None,
            retired: Vec::new(),
            presents: Presents::default(),
            fences,
            stale: false,
            held: None,
            lost: false,
            refusing: false,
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
    /// opens: a surface of the window made on rt's instance, asked what a swapchain over a
    /// window's surface asks ([`presents`]), and destroyed, whatever the answer; why not where it
    /// does not. Vulkan's per-platform question (`vkGetPhysicalDeviceWaylandPresentationSupportKHR`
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
    ) -> Result<(), Refused> {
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
                system,
            )
        }
    }

    /// Whether the swapchain presents with MAILBOX (else FIFO).
    pub fn is_mailbox(&self) -> bool {
        self.mode == vk::PresentModeKHR::MAILBOX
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

    /// The next image to draw a frame of `size` pixels into: the one kept from the last draw,
    /// else the next the compositor gives, waited for up to [`crate::swapchain::WAIT_NS`]
    /// ([`take_image`]) and held with its acquire and ready binary semaphores, else a retry (the
    /// module doc). Makes the swapchain first where there is none, where it is stale, or where
    /// its size is another. [`Acquired::Lost`], with no call made, once rt's device is known lost
    /// (the module doc, "A lost device").
    pub fn acquire(&mut self, size: (u64, u64)) -> Acquired {
        if self.device_lost() {
            return self.lost_device();
        }
        if size.0 == 0 || size.1 == 0 {
            return Acquired::Retry;
        }
        self.drain_retired();
        if self.device_lost() {
            return self.lost_device();
        }
        let current = self.chain.as_ref().map(|c| c.size);
        if self.stale || current != Some(size) {
            match self.remake(size) {
                Ok(()) => {
                    self.refusing = false;
                    if self.device_lost() {
                        return self.lost_device();
                    }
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
                    return Acquired::Retry;
                }
            }
        }
        if let Some((index, _, _)) = self.held {
            return Acquired::Image(Frame::at(index));
        }
        let Some(chain_raw) = self.chain.as_ref().map(|c| c.raw) else {
            return Acquired::Failed;
        };
        let vk = &self.vk;
        // SAFETY: a valid create info, on rt's live device.
        let mk = || unsafe { vk.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) };
        let pair = Self::take_sem_pair(&mut self.acquire_pool, &mut self.ready_pool, mk);
        let (acquire_sem, ready_sem) = match pair {
            Ok(pair) => pair,
            Err(e) => {
                self.note("vkCreateSemaphore", e);
                if self.device_lost() {
                    return self.lost_device();
                }
                log::warn!(target: TARGET, kind:? = e; "vkCreateSemaphore: {e}");
                return Self::sem_create_error(e);
            }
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
                // SAFETY: the swapchain and semaphore are live, and `acquire_sem` is unsignalled
                // with nothing pending on it: a take that answers no image leaves it so.
                let taken = unsafe {
                    self.swapchain_api.acquire_next_image(
                        chain_raw,
                        timeout,
                        acquire_sem,
                        vk::Fence::null(),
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
        if taken.is_err() {
            self.acquire_pool.push(acquire_sem);
            self.ready_pool.push(ready_sem);
        }
        match taken {
            Ok((index, suboptimal)) => {
                self.stale |= suboptimal;
                if self.image(index).is_none() {
                    self.ready_pool.push(ready_sem);
                    self.dirty.push((acquire_sem, Dirty::Unsettled));
                    self.stale = true;
                    return Acquired::Failed;
                }
                self.held = Some((index, acquire_sem, ready_sem));
                Acquired::Image(Frame::at(index))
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
                    "vkAcquireNextImageKHR: {e}: the window stops presenting"
                );
                Acquired::Failed
            }
        }
    }

    /// Whether rt's device is lost (the module doc, "A lost device"): the swapchain makes no
    /// Vulkan call on it from then on but its end's destroys.
    fn device_lost(&self) -> bool {
        self.device.is_lost()
    }

    /// The answer of a draw once rt's device is known lost: [`Acquired::Lost`], logged.
    fn lost_device(&self) -> Acquired {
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

    /// Obtains both semaphores before acquire, returning `a` on failure so no signal is orphaned.
    fn take_sem_pair<E>(
        ap: &mut Vec<vk::Semaphore>,
        rp: &mut Vec<vk::Semaphore>,
        mut mk: impl FnMut() -> Result<vk::Semaphore, E>,
    ) -> Result<(vk::Semaphore, vk::Semaphore), E> {
        let a = ap.pop().map_or_else(&mut mk, Ok)?;
        Ok((a, rp.pop().map_or_else(mk, Ok).inspect_err(|_| ap.push(a))?))
    }

    /// Maps a non-loss `vkCreateSemaphore` failure: transient OOM retries on the next draw so the
    /// presenter is not dropped; other errors end presentation.
    fn sem_create_error(result: vk::Result) -> Acquired {
        match result {
            vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
                Acquired::Retry
            }
            _ => Acquired::Failed,
        }
    }

    /// Recycles semaphores and advances `presents` for completed in-flight CBs.
    fn drain_retired(&mut self) {
        let (ap, rp) = (&mut self.acquire_pool, &mut self.ready_pool);
        let (ds, pr) = (&mut self.dirty, &mut self.presents);
        self.in_flight
            .retain(|&(ref cb, acq, prev)| match cb.status() {
                rt::CommandBufferStatus::Completed => {
                    ap.extend(acq);
                    if let Some((old_ready, seq)) = prev {
                        rp.push(old_ready);
                        pr.taken_again(seq);
                    }
                    false
                }
                rt::CommandBufferStatus::Error => {
                    ds.extend(acq.map(|s| (s, Self::dirty_state(cb, s))));
                    ds.extend(prev.map(|(s, _)| (s, Dirty::Consumed)));
                    false
                }
                _ => true,
            });
        self.collect();
    }

    /// The texture over `frame`'s image, which the display's draw draws into. A recorded stream
    /// makes it before its first use, as the Vulkan platform's swapchain's
    /// (`crate::recorder::adopt_rt_texture`).
    pub fn texture(&self, frame: Frame) -> Option<&RtObj<RtTexture>> {
        let texture = self.image(frame.index()).map(|i| &i.texture);
        if let Some(t) = texture {
            crate::recorder::adopt_rt_texture(t);
        }
        texture
    }

    fn held_texture(&self, frame: Frame) -> Option<(&rt::Texture, vk::Semaphore, vk::Semaphore)> {
        let (_, acq, ready) = self.held.filter(|&(i, _, _)| i == frame.index())?;
        Some((self.image(frame.index())?.texture.rt(), acq, ready))
    }

    /// Records the GPU acquire wait and home layout transition for `frame`.
    pub fn encode_acquire(&self, frame: Frame, cb: &RtCommandBuffer) -> bool {
        self.held_texture(frame).is_some_and(|(tex, acq, _)| {
            // SAFETY: `acq` was signalled by `vkAcquireNextImageKHR` for `frame`, lives until the
            // GPU wait completes (via `drain_retired` after `Completed`, or `clean_dirty` after
            // `vkDeviceWaitIdle`), and is never reused while its acquire signal remains unsettled.
            let r = unsafe { cb.rt().acquire_drawable(tex, acq) };
            r.map_err(|e| rt_refused(NEXT_DRAWABLE, &e)).is_ok()
        })
    }

    /// Encodes `frame`'s present on `command_buffer` with its held ready semaphore, before commit:
    /// false where rt refuses it, counted.
    pub fn encode_ready(&self, frame: Frame, command_buffer: &RtCommandBuffer) -> bool {
        self.held_texture(frame).is_some_and(|(tex, _, ready)| {
            // SAFETY: `ready` is unsignalled with any prior present's wait complete (either newly
            // created, or recycled through `drain_retired` or `settle_acquired` after the next
            // acquisition of its image completed).
            let r = unsafe { command_buffer.rt().present_drawable(tex, ready) };
            r.map_err(|e| rt_refused(PRESENT_DRAWABLE, &e)).is_ok()
        })
    }

    /// Presents `frame`, whose command buffer `command_buffer` was committed with its
    /// [`RtSwapchain::encode_acquire`] and [`RtSwapchain::encode_ready`]: once rt has scheduled
    /// it, on rt's presenting queue, with a
    /// fence of its own where the device has present fences. A swapchain the compositor reports
    /// out of date or suboptimal, or whose frame ended without running, is made again at the next
    /// draw. Waits for the scheduling alone. False where nothing was presented: the commit was
    /// refused (counted, `RtCommandBuffer`'s commit), and the image is kept for the next draw, the
    /// frame ended without running, or rt's device is lost, as it is before any frame ends with
    /// rt's error naming a lost device (the module doc, "A lost device").
    pub fn present(&mut self, frame: Frame, command_buffer: &RtCommandBuffer) -> bool {
        let raw = command_buffer.rt().clone();
        if matches!(
            raw.status(),
            rt::CommandBufferStatus::NotEnqueued | rt::CommandBufferStatus::Enqueued
        ) {
            // Not committed: its present goes with it, and the image stays taken for the next
            // draw (rt's guide, "Presenting").
            return false;
        }
        let index = frame.index();
        let Some(chain_raw) = self.chain.as_ref().map(|c| c.raw) else {
            return false;
        };
        let Some((_, acq, new_ready)) = self.held.take_if(|(i, _, _)| *i == index) else {
            return false;
        };
        let scheduling = trace::on().then(trace::now);
        let began = long_waits::begin();
        let scheduled = raw.wait_until_scheduled();
        began.end("window-scheduled");
        if scheduled.is_err() || raw.status() == rt::CommandBufferStatus::Error {
            let st = scheduled
                .as_ref()
                .map_or(Dirty::Consumed, |()| Self::dirty_state(&raw, acq));
            self.in_flight
                .push((raw, scheduled.is_err().then_some(acq), None));
            self.dirty.extend(scheduled.is_ok().then_some((acq, st)));
            match st {
                Dirty::Unsettled => self.ready_pool.push(new_ready),
                Dirty::Consumed => self.dirty.push((new_ready, st)),
            }
            if self.device.is_lost() {
                // rt's loss, set before the frame ended with it: nothing is presented or made
                // again (the module doc, "A lost device").
                return false;
            }
            let kind = match &scheduled {
                Ok(()) => "a status of Error".to_owned(),
                Err(e) => class(e),
            };
            log::warn!(
                target: TARGET, kind:% = kind;
                "a window frame ended without running ({scheduled:?}): the swapchain is made again"
            );
            self.stale = true;
            return false;
        }
        if self.device.is_lost() {
            // Lost since the take: nothing is presented (the module doc, "A lost device").
            // `new_ready` may already have been signalled by `present_drawable` without a
            // matching `vkQueuePresentKHR` wait, so never return it to `ready_pool`.
            if raw.status() == rt::CommandBufferStatus::Completed {
                self.acquire_pool.push(acq);
                self.dirty.push((new_ready, Dirty::Consumed));
            } else {
                self.dirty
                    .extend([(acq, Dirty::Consumed), (new_ready, Dirty::Consumed)]);
                self.in_flight.push((raw, None, None));
            }
            return false;
        }
        let waits = [new_ready];
        let chains = [chain_raw];
        let indices = [index];
        let fence = self.fences.as_mut().and_then(|f| f.take(&self.vk));
        let fences = [fence.unwrap_or_default()];
        let mut fenced = vk::SwapchainPresentFenceInfoEXT::default().fences(&fences);
        let mut info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&chains)
            .image_indices(&indices);
        if fence.is_some() {
            info = info.push_next(&mut fenced);
        }
        let api = &self.swapchain_api;
        let counted = window_times::on();
        let timed = scheduling.is_some() || counted;
        let mut called = 0;
        let mut call_returned = 0;
        let present = |queue: vk::Queue| {
            if timed {
                called = trace::now();
            }
            // SAFETY: the present is the only call on rt's presenting queue, inside its lock; the
            // image was taken from this swapchain and its semaphore's signal is submitted, as its
            // command buffer is scheduled. A fence is chained only where the device enabled
            // `swapchainMaintenance1`, and is unsignalled with nothing pending on it.
            let presented = unsafe { api.queue_present(queue, &info) };
            if counted {
                call_returned = trace::now();
            }
            presented
        };
        let asked = scheduling.map(|_| trace::now());
        let began = long_waits::begin();
        let wsi = WSI.lock();
        let locking = counted.then(trace::now);
        let presented = self.device.rt().with_present_queue(present);
        let returned = scheduling.map(|_| trace::now());
        drop(wsi);
        began.end("window-present");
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
        // Numbered whatever the compositor answers: a present it rejects still waits on its
        // semaphore.
        let seq = self.presents.make();
        let prev = self
            .image_mut(index)
            .and_then(|i| i.last_present.replace((new_ready, seq)));
        self.in_flight.push((raw, Some(acq), prev));
        if let (Some(fences), Some(fence)) = (self.fences.as_mut(), fence) {
            fences.presented(seq, fence, presented);
        }
        match presented {
            Ok(suboptimal) => self.stale |= suboptimal,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.stale = true,
            Err(e) => {
                self.note("vkQueuePresentKHR", e);
                log::warn!(target: TARGET, kind:? = e; "vkQueuePresentKHR: {e}");
                self.stale = true;
            }
        }
        true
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

    /// Destroys every retired swapchain once its presents are known complete, waiting for their
    /// fences, or where they do not tell it, for the presenting queue to idle (the module doc);
    /// `why` is logged where it waits for the queue. With rt's device known lost, it waits for
    /// nothing (the module doc, "A lost device").
    fn end_retired(&mut self, why: &str) {
        let newest = self.retired.iter().map(Chain::last_present).max();
        if let Some(newest) = newest
            && !self.device_lost()
            && !self.wait_fences(newest)
            && !self.device_lost()
        {
            self.wait_idle(why);
        }
        if !self.device_lost() {
            self.clean_dirty();
            if !self.dirty.is_empty() || !self.in_flight.is_empty() {
                // Keep retired swapchains alive until dirty acquires settle or the device is lost.
                return;
            }
        }
        for chain in std::mem::take(&mut self.retired) {
            self.destroy(chain);
        }
    }

    /// Waits for in-flight command buffers, drains completed work, settles any held image acquire
    /// ([`RtSwapchain::settle_acquired`]) and any `Dirty::{Unsettled, Consumed}` semaphores
    /// ([`RtSwapchain::clean_dirty`]), and takes the current swapchain out; its images' textures
    /// and last-present semaphores stay until [`RtSwapchain::destroy`].
    fn retire(&mut self) -> Option<Chain> {
        self.in_flight
            .iter()
            .for_each(|(cb, _, _)| _ = cb.wait_until_completed());
        self.drain_retired();
        let mut chain = self.chain.take();
        if let Some(chain) = &mut chain {
            self.settle_acquired(chain);
        }
        self.clean_dirty();
        chain
    }

    /// Settles a held image of `chain` (taken by `vkAcquireNextImageKHR` and not committed or
    /// presented since): returns its unused ready semaphore to the pool, then commits a minimal
    /// `acquire_drawable` command buffer on the swapchain's own rt command queue and waits for it
    /// so the acquire semaphore is consumed and the image moves home (the module doc, "Destroying
    /// a swapchain"). On refusal, error, or a lost device, no further submission is made and the
    /// acquire semaphore is queued in `dirty` (`Dirty::Unsettled` or `Dirty::Consumed`) for
    /// [`RtSwapchain::clean_dirty`] or `Drop`.
    fn settle_acquired(&mut self, chain: &mut Chain) {
        let Some((index, acq, ready)) = self.held.take() else {
            return;
        };
        self.ready_pool.push(ready);
        let idx = usize::try_from(index).ok().filter(|_| !self.device_lost());
        let Some(image) = idx.and_then(|i| chain.images.get_mut(i)) else {
            self.dirty.push((acq, Dirty::Unsettled));
            return;
        };
        match self.settle_acquire(&image.texture, acq) {
            Ok(true) => {
                self.acquire_pool.push(acq);
                if let Some((old_ready, prev_seq)) = image.last_present.take() {
                    self.ready_pool.push(old_ready);
                    self.presents.taken_again(prev_seq);
                }
            }
            Ok(false) => {}
            Err(e) => {
                self.dirty.push((acq, Dirty::Unsettled));
                log::warn!(
                    target: TARGET, kind:% = class(&e);
                    "rt refused the settling acquire of a window image taken and not presented \
                     ({e}), which consumes its acquire semaphore and moves it home before its \
                     swapchain goes"
                );
            }
        }
    }

    /// Commits a minimal `acquire_drawable` command buffer for `texture` and `acq` on the
    /// swapchain's own rt command queue and waits for completion, consuming the acquire semaphore
    /// and moving the image home without encoding a render pass. Listed among the device's command
    /// buffers in flight from before its commit until the wait returns (`super::fault`'s docs,
    /// "The command buffers in flight"; [`retire_acquire`]).
    fn settle_acquire(
        &mut self,
        texture: &RtObj<RtTexture>,
        acq: vk::Semaphore,
    ) -> Result<bool, rt::Error> {
        let queue = match &self.settling {
            Some(queue) => queue.clone(),
            None => {
                let queue = self.device.rt().new_command_queue(1)?;
                self.settling = Some(queue.clone());
                queue
            }
        };
        let command_buffer = queue.command_buffer()?;
        // SAFETY: `acq` is signalled by `vkAcquireNextImageKHR` for `texture` and lives until complete.
        unsafe { command_buffer.acquire_drawable(texture.rt(), acq) }?;
        let _listed = self.device.loss().listing(retire_acquire());
        command_buffer.commit()?;
        if command_buffer.wait_until_completed().is_err() {
            self.in_flight.push((command_buffer, Some(acq), None));
            return Ok(false);
        }
        crate::pacing::gpu_ran(
            command_buffer.gpu_start_time(),
            command_buffer.gpu_end_time(),
        );
        let ok = command_buffer.status() == rt::CommandBufferStatus::Completed;
        if !ok {
            self.dirty
                .push((acq, Self::dirty_state(&command_buffer, acq)));
        }
        Ok(ok)
    }

    fn dirty_state(cb: &rt::CommandBuffer, wait: vk::Semaphore) -> Dirty {
        if cb.binary_wait_submitted(wait) {
            Dirty::Consumed
        } else {
            Dirty::Unsettled
        }
    }

    fn clean_dirty(&mut self) {
        if self.device_lost() || !self.in_flight.is_empty() || self.dirty.is_empty() {
            return;
        }
        let (vk, rt) = (&self.vk, self.device.rt());
        // SAFETY: `w` holds unconsumed acquires under rt's queue lock; destroy runs after idle.
        let sub = |w: &[vk::SemaphoreSubmitInfo<'_>]| {
            let info = [vk::SubmitInfo2::default().wait_semaphore_infos(w)];
            rt.with_present_queue(|q| unsafe { vk.queue_submit2(q, &info, vk::Fence::null()) })
        };
        let idle = || rt.with_present_queue(|_| unsafe { vk.device_wait_idle() });
        let del = |s| unsafe { vk.destroy_semaphore(s, None) };
        let errs = Self::settle_dirty_with(
            &mut self.dirty,
            &mut self.unidled_standalone_submit,
            sub,
            idle,
            del,
        );
        for (call, e) in errs.into_iter().flatten() {
            self.note(call, e);
            log::warn!(target: TARGET, kind:? = e; "{call}: {e}");
        }
    }

    fn settle_dirty_with(
        dirty: &mut Vec<(vk::Semaphore, Dirty)>,
        unidled_standalone_submit: &mut bool,
        mut submit: impl FnMut(&[vk::SemaphoreSubmitInfo<'_>]) -> Result<(), vk::Result>,
        mut idle: impl FnMut() -> Result<(), vk::Result>,
        mut destroy: impl FnMut(vk::Semaphore),
    ) -> [Option<(&'static str, vk::Result)>; 2] {
        let mut errs = [None; 2];
        let st = vk::PipelineStageFlags2::ALL_COMMANDS;
        let base = vk::SemaphoreSubmitInfo::default().stage_mask(st);
        let waits: Vec<_> = dirty
            .iter()
            .filter(|&&(_, d)| d == Dirty::Unsettled)
            .map(|&(s, _)| base.semaphore(s))
            .collect();
        if !waits.is_empty() {
            match submit(&waits) {
                Ok(()) => {}
                Err(vk::Result::ERROR_DEVICE_LOST) => {
                    // Vulkan treats DEVICE_LOST on submit like success for resource usage,
                    // not completion: fall through to vkDeviceWaitIdle before destroying.
                    errs[0] = Some(("vkQueueSubmit2", vk::Result::ERROR_DEVICE_LOST));
                }
                Err(e) => return [Some(("vkQueueSubmit2", e)), None],
            }
            dirty.iter_mut().for_each(|d| d.1 = Dirty::Consumed);
            *unidled_standalone_submit = true;
        }
        if !dirty.is_empty() {
            match idle() {
                Ok(()) => {
                    dirty.drain(..).for_each(|(s, _)| destroy(s));
                    *unidled_standalone_submit = false;
                }
                Err(vk::Result::ERROR_DEVICE_LOST) => {
                    // On a lost device, vkDeviceWaitIdle returning DEVICE_LOST proves
                    // previously submitted work has completed.
                    dirty.drain(..).for_each(|(s, _)| destroy(s));
                    *unidled_standalone_submit = false;
                    if errs[0].is_none() {
                        errs[1] = Some(("vkDeviceWaitIdle", vk::Result::ERROR_DEVICE_LOST));
                    }
                }
                Err(e) => {
                    errs[1] = Some(("vkDeviceWaitIdle", e));
                }
            }
        }
        errs
    }

    fn drain_drop_dirty(
        dirty: &mut Vec<(vk::Semaphore, Dirty)>,
        device_lost: bool,
        in_flight_empty: bool,
        unidled_standalone_submit: bool,
        mut destroy: impl FnMut(vk::Semaphore),
    ) {
        if device_lost && in_flight_empty && !unidled_standalone_submit {
            dirty.drain(..).for_each(|(s, _)| destroy(s));
        }
    }

    /// Destroys the retired swapchains whose last present is known complete; past [`RETIRED`]
    /// kept, waits first for the oldest one's presents' fences, or where they do not tell it, for
    /// the presenting queue to idle (the module doc). With rt's device known lost, it does
    /// nothing: the end destroys them (the module doc, "A lost device").
    fn collect(&mut self) {
        if self.device_lost() {
            return;
        }
        self.clean_dirty();
        if self.device_lost() || !self.dirty.is_empty() {
            return;
        }
        self.poll_fences();
        if self.device_lost() {
            return;
        }
        if self.retired.len() > RETIRED {
            let oldest = self.retired.first().map_or(0, Chain::last_present);
            if !self.wait_fences(oldest) && !self.device_lost() {
                self.wait_idle("more retired swapchains than are kept");
            }
        }
        if self.device_lost() {
            return;
        }
        let (done, kept): (Vec<Chain>, Vec<Chain>) = std::mem::take(&mut self.retired)
            .into_iter()
            .partition(|c| self.presents.done(c.last_present()));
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
            if self.device_lost() {
                return;
            }
            let commands = &self.vk;
            // SAFETY: the wait submits nothing, on rt's presenting queue inside its lock.
            let wait = |queue: vk::Queue| unsafe { commands.queue_wait_idle(queue) };
            let idle = self.device.rt().with_present_queue(wait);
            if let Err(e) = idle {
                self.note("vkQueueWaitIdle", e);
                log::warn!(target: TARGET, kind:? = e; "vkQueueWaitIdle: {e}");
            }
        }
        if self.device_lost() {
            return;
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
                Err(e) => {
                    answer_seen(&self.device, "vkResetFences", e);
                    unsafe { self.vk.destroy_fence(fence, None) };
                    if self.device.is_lost() {
                        break;
                    }
                }
            }
            self.presents.signalled(number);
        }
    }

    /// Waits up to [`END_WAIT_NS`] for the fences of the presents up to number `last`, then
    /// takes those that signalled as complete ([`RtSwapchain::poll_fences`]): whether present
    /// `last`, and so every one before it, is known complete then. False where the device has no
    /// present fences and it is not known.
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
        if self.device_lost() {
            return false;
        }
        self.poll_fences();
        self.presents.done(last)
    }

    /// Destroys `chain`: its textures first, then its last-present ready semaphores and the
    /// swapchain.
    fn destroy(&self, chain: Chain) {
        let _wsi = WSI.lock();
        let Chain { raw, images, .. } = chain;
        let semaphores: Vec<_> = images
            .iter()
            .filter_map(|i| Some(i.last_present?.0))
            .collect();
        drop(images);
        // SAFETY: every frame of the swapchain has completed and every image taken has its move
        // home run ([`RtSwapchain::retire`]), its last present is complete, its semaphore's wait
        // included ([`RtSwapchain::collect`]), or the device is lost, where nothing runs; and its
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
        if self.device_lost() {
            return Err(Unmade::Unasked(Refused("rt's device is lost".to_owned())));
        }
        let _wsi = WSI.lock();
        // SAFETY: the surface and physical device are live, of one instance.
        let caps = unsafe {
            self.surface_api
                .get_physical_device_surface_capabilities(self.physical, self.surface)
        }
        .map_err(|e| {
            Unmade::Unasked(self.refused_by("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", e))
        })?;
        let extent = extent_for(size, &caps).ok_or_else(|| {
            Unmade::Unasked(Refused(
                "the window's surface has no pixels for now".to_owned(),
            ))
        })?;
        let wanted = if self.is_mailbox() {
            MAILBOX_IMAGES
        } else {
            FIFO_IMAGES
        };
        let mut count = caps.min_image_count.saturating_add(1).max(wanted);
        if caps.max_image_count != 0 {
            count = count.min(caps.max_image_count);
        }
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
            .image_format(FORMAT)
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
            // One of the two modes `present_mode` picks, by name: ash builds its enums without `Debug`.
            let mode = if self.is_mailbox() { "MAILBOX" } else { "FIFO" };
            log::info!(
                target: TARGET,
                "a window's swapchain presents with {mode}, {} images ({count} asked for)",
                images.len()
            );
        }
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

    /// `swapchain`'s images, made with `info`, each wrapped as rt's drawable texture; rt's refusal
    /// of a texture is counted.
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
        let descriptor = texture::drawable_descriptor(extent.width, extent.height);
        let reached = texture::reaches(descriptor.usage, descriptor.pixel_format);
        let mut images: Vec<Image> = Vec::with_capacity(raw_images.len());
        for raw in raw_images {
            // A colour target, it takes an index as any texture shaders reach (`texture::reaches`).
            let Some((index, own)) = self.device.index_for(NEXT_DRAWABLE, reached, 0) else {
                return Err(Refused("no texture index for a drawable".into()));
            };
            // SAFETY: the image is one `vkGetSwapchainImagesKHR` gives of `swapchain`, made on
            // rt's device with `info`, exclusive to rt's one queue family; no other drawable
            // texture is over it, and it is not taken. The swapchain is destroyed only once every
            // command buffer that used the texture has completed, and the move home of its last
            // `acquire_drawable` has run, and its texture is gone ([`RtSwapchain::retire`],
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
                    return Err(Refused(format!("new_drawable_texture: {}", classed(&e))));
                }
            };
            images.push(Image {
                texture,
                last_present: None,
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
    /// The swapchain's end, on the render thread: in-flight frames complete, any held acquire and
    /// `Dirty::{Unsettled, Consumed}` semaphores are settled, and where a present is not known
    /// complete, the swapchain waits for its presents' fences or for the presenting queue to idle
    /// (the module doc); then every swapchain's images' textures, last-present ready semaphores,
    /// and swapchain go, then pooled semaphores (plus remaining dirty semaphores when safe on a
    /// lost device), fences, and the surface. With rt's device known lost, it waits for none of
    /// it, and its only Vulkan calls are the destroys (the module doc, "A lost device").
    fn drop(&mut self) {
        let last = self.retire();
        self.retired.extend(last);
        self.end_retired("the window's end");
        let _wsi = WSI.lock();
        // SAFETY: presents/CBs completed and dirty semaphores settled (or device lost with no
        // un-idled standalone submit); nothing uses pools/fences/surface.
        unsafe {
            for sem in self.acquire_pool.drain(..).chain(self.ready_pool.drain(..)) {
                self.vk.destroy_semaphore(sem, None);
            }
            let lost = self.device_lost();
            let in_flight_empty = self.in_flight.is_empty();
            let unidled = self.unidled_standalone_submit;
            let vk = &self.vk;
            Self::drain_drop_dirty(&mut self.dirty, lost, in_flight_empty, unidled, |sem| {
                vk.destroy_semaphore(sem, None);
            });
            if lost || self.retired.is_empty() {
                for fence in self.fences.iter().flat_map(Fences::all) {
                    self.vk.destroy_fence(fence, None);
                }
            }
            if let Some(fence) = self.drained {
                self.vk.destroy_fence(fence, None);
            }
            // Vulkan requires all swapchains over a surface to be destroyed before the surface.
            if self.retired.is_empty() {
                self.surface_api.destroy_surface(self.surface, None);
            }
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
    use crate::core::raise::OnFault;
    use crate::rt_platform::RtPlatform;
    use crate::rt_platform::unbuilt::RtRefusal;

    /// Every refusal of rt's counted so far, by kind.
    fn refusals() -> Vec<u64> {
        let counts = crate::answer::degradation_counts();
        let counted = |code: &str| {
            (counts.iter())
                .find(|(c, _)| c == code)
                .map_or(0, |(_, n)| *n)
        };
        RtRefusal::ALL.iter().map(|k| counted(k.code())).collect()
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
    /// remake at the new size makes as many images.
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
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let sizes = [(64, 48), (64, 48), (64, 48), (80, 40), (80, 40)];
        for (n, (width, height)) in sizes.into_iter().enumerate() {
            let size = (u64::from(width), u64::from(height));
            let frame = take(&mut swapchain, size);
            assert_eq!(swapchain.extent(), Some(size), "frame {n}");
            let texture = swapchain.texture(frame).expect("the frame's drawable");
            let length = size.0 * size.1 * 4;
            let buffer = device.new_buffer_of_length(on, length, 0);
            let buffer = buffer.expect("never a raise").expect("a Shared buffer");
            let made = queue.command_buffer(on).expect("never a raise");
            let made = made.expect("a command buffer");
            assert!(swapchain.encode_acquire(frame, &made), "frame {n}");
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
            assert_eq!(made.commit(on), Ok(()));
            assert!(swapchain.present(frame, &made), "frame {n}");
            assert_eq!(made.wait_until_completed(on), Ok(()));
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
        let mode = if swapchain.is_mailbox() {
            "MAILBOX"
        } else {
            "FIFO"
        };
        let start = format!("a window's swapchain presents with {mode}, {images} images (");
        assert!(
            told.len() == 1 && told[0].starts_with(&start) && told[0].ends_with(" asked for)"),
            "{told:?}"
        );
        drop(swapchain);
        assert_eq!(refusals(), before);
    }

    /// A traced frame of a window's swapchain over a headless surface, on the GPU the test holds:
    /// each take of its image writes `winacquire` (with no `winfence`, since acquire signals a
    /// binary semaphore rather than a CPU fence), and its present writes `winpresent`, all on the
    /// thread that draws, on the trace's clock (`cbdone`'s): each time a value holds is at or
    /// after the one before it, and none is after its line's own time; the last take answered an
    /// image and the present succeeded.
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
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let frame = take(&mut swapchain, (64, 48));
        let texture = swapchain.texture(frame).expect("the frame's drawable");
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        assert!(swapchain.encode_acquire(frame, &made));
        let mut pass = rt::RenderPassDescriptor::default();
        let attachment = &mut pass.color_attachments[0];
        attachment.texture = Some(texture.rt().clone());
        attachment.load_action = rt::LoadAction::Clear;
        let clear = made.rt().render_command_encoder(&pass);
        clear.expect("a clear of the drawable").end_encoding();
        assert!(swapchain.encode_ready(frame, &made));
        assert_eq!(made.commit(on), Ok(()));
        assert!(swapchain.present(frame, &made));
        assert_eq!(made.wait_until_completed(on), Ok(()));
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
            !takes.is_empty() && fences.is_empty() && presents.len() == 1,
            "{text}"
        );
        let thread = &presents[0].0;
        for (th, f) in takes.iter().chain(&presents) {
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
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        window_times::count();
        let _ = window_times::take();
        let frame = take(&mut swapchain, (64, 48));
        let texture = swapchain.texture(frame).expect("the frame's drawable");
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        assert!(swapchain.encode_acquire(frame, &made));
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
        assert_eq!(made.add_completed_handler(on, handler), Ok(()));
        assert_eq!(made.commit(on), Ok(()));
        assert!(swapchain.present(frame, &made));
        assert_eq!(made.wait_until_completed(on), Ok(()));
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
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let buffer = device.new_buffer_of_length(on, FILL, PRIVATE);
        let buffer = buffer.expect("never a raise").expect("a Private buffer");
        // `count` fills of the buffer in a command buffer, committed.
        let fills = |count: u64| {
            let work = queue.command_buffer(on).expect("never a raise");
            let work = work.expect("a command buffer");
            let mut blit = work.rt().blit_command_encoder().expect("a blit encoder");
            for n in 0..count {
                let value = u8::try_from(n % 251).unwrap();
                blit.fill_buffer(buffer.rt(), 0..FILL, value)
                    .expect("a fill");
            }
            blit.end_encoding();
            assert_eq!(work.commit(on), Ok(()));
            work
        };
        // Work for about 200 ms on the GPU at hand, sized from 16 fills timed first.
        let t0 = std::time::Instant::now();
        let timed = fills(16);
        assert_eq!(timed.wait_until_completed(on), Ok(()));
        let per_fill = t0.elapsed().as_secs_f64() / 16.0;
        let count = (0.2 / per_fill.max(1e-6)).clamp(64.0, 16384.0) as u64;
        let submissions = || device.rt().counters().metrics().submissions;
        let before = submissions();
        let work = fills(count);
        assert_eq!(work.wait_until_scheduled(), Ok(()));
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
        assert_eq!(work.wait_until_completed(on), Ok(()));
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
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let texture = swapchain.texture(frame).expect("the frame's drawable");
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        assert!(swapchain.encode_acquire(frame, &made));
        let mut pass = rt::RenderPassDescriptor::default();
        pass.color_attachments[0].texture = Some(texture.rt().clone());
        pass.color_attachments[0].load_action = rt::LoadAction::Clear;
        let clear = made.rt().render_command_encoder(&pass);
        clear.expect("a clear of the drawable").end_encoding();
        assert!(swapchain.encode_ready(frame, &made));
        assert_eq!(made.commit(on), Ok(()));
        assert_eq!(made.wait_until_completed(on), Ok(()));
        made
    }

    #[test]
    fn async_swapchain_pools_semaphores_handles_held_and_cleans_dirty_acquires_on_vulkan() {
        let (plat, before, on, size) = (RtPlatform::new(), refusals(), OnFault::Return, (64, 48));
        let device = plat.system_default_device().expect("rt device");
        let Some(surface) = headless_surface(&device) else {
            return;
        };
        let mut sc = unsafe { RtSwapchain::new(&device, surface) }.expect("swapchain");
        let queue = device.new_command_queue().expect("queue");
        let new_cb = || queue.command_buffer(on).unwrap().unwrap();
        take(&mut sc, size);
        let n = sc.chain.as_ref().map_or(0, |c| c.images.len()) * 2 + 2;
        for i in 0..n {
            let (f, cb) = (take(&mut sc, size), new_cb());
            assert!(sc.encode_acquire(f, &cb) && sc.encode_ready(f, &cb) && cb.commit(on).is_ok());
            assert!(sc.present(f, &cb) && (i + 1 < n || cb.wait_until_completed(on).is_ok()));
        }
        sc.drain_retired();
        let (a, r) = (sc.acquire_pool.len(), sc.ready_pool.len());
        let (held, h) = (take(&mut sc, size), sc.held.expect("held"));
        assert!(sc.presents.complete > 0 && sc.acquire_pool.len() + 1 == a);
        assert!(sc.ready_pool.len() + 1 == r && take(&mut sc, size) == held && sc.held == Some(h));
        sc.stale = true;
        let remade = take(&mut sc, size);
        assert!(sc.dirty.is_empty() && sc.encode_acquire(remade, &new_cb()));
        // Pre-acquire blocked abandonment: acquire never submitted -> Dirty::Unsettled, rdy recycled.
        let gate = device.rt().new_shared_event().unwrap();
        let abandon_pre = |sc: &mut RtSwapchain, f, q: &RtObj<super::super::RtQueue>| {
            let (_, acq, rdy) = sc.held.expect("held");
            let cb = q.command_buffer(on).unwrap().unwrap();
            cb.rt().encode_wait_for_event(gate.as_event(), 1).unwrap();
            assert!(sc.encode_acquire(f, &cb) && sc.encode_ready(f, &cb) && cb.commit(on).is_ok());
            q.rt().abandon();
            assert!(!sc.present(f, &cb) && sc.held.is_none() && sc.stale);
            assert_eq!(cb.rt().error(), Some(rt::CommandBufferError::NotRun));
            assert!(!cb.rt().binary_wait_submitted(acq));
            assert_eq!(sc.dirty, [(acq, Dirty::Unsettled)]);
            rdy
        };
        let rdy_s = abandon_pre(&mut sc, remade, &queue);
        assert_eq!(sc.ready_pool.last(), Some(&rdy_s));
        let r = take(&mut sc, (80, 40));
        assert!(sc.dirty.is_empty() && sc.present(r, &clear_and_commit(&device, &sc, r)));
        let (last, q2) = (take(&mut sc, (80, 40)), device.new_command_queue().unwrap());
        abandon_pre(&mut sc, last, &q2);
        drop(sc);
        assert_eq!(refusals(), before);
    }

    #[test]
    fn async_swapchain_partial_segment_abandonment_does_not_double_wait() {
        let (plat, before, on) = (RtPlatform::new(), refusals(), OnFault::Return);
        let device = plat.system_default_device().expect("rt device");
        let Some(surface) = headless_surface(&device) else {
            return;
        };
        let mut sc = unsafe { RtSwapchain::new(&device, surface) }.expect("swapchain");
        let rt = device.rt();
        let gate = rt.new_shared_event().unwrap();
        let sig = rt.new_shared_event().unwrap();
        let wait_s = std::time::Duration::from_secs(5);
        // Acquire in segment 0 and confirm it submitted and ran via `sig`, then block segment 1
        // on `gate` and abandon (`NotRun`): `acq` is already consumed so cleanup must not double-wait.
        let run_partial = |sc: &mut RtSwapchain, size, step| {
            let (f, q) = (take(sc, size), device.new_command_queue().unwrap());
            let (_, acq, rdy) = sc.held.expect("held");
            let cb = q.command_buffer(on).unwrap().unwrap();
            assert!(sc.encode_acquire(f, &cb));
            cb.rt().encode_signal_event(sig.as_event(), step).unwrap();
            cb.rt().encode_wait_for_event(gate.as_event(), 1).unwrap();
            assert!(sc.encode_ready(f, &cb) && cb.commit(on).is_ok());
            assert!(sig.wait_until_signaled_value(step, wait_s).unwrap());
            q.rt().abandon();
            assert!(!sc.present(f, &cb) && sc.held.is_none() && sc.stale);
            assert_eq!(cb.rt().error(), Some(rt::CommandBufferError::NotRun));
            assert!(cb.rt().binary_wait_submitted(acq));
            assert_eq!(sc.dirty, [(acq, Dirty::Consumed), (rdy, Dirty::Consumed)]);
        };
        run_partial(&mut sc, (64, 48), 1);
        let next = take(&mut sc, (80, 40));
        assert!(sc.dirty.is_empty() && sc.present(next, &clear_and_commit(&device, &sc, next)));
        run_partial(&mut sc, (80, 40), 2);
        drop(sc);
        assert_eq!(refusals(), before);
    }

    #[test]
    fn sem_pair_and_dirty_settlement_check_errors() {
        use Dirty::{Consumed, Unsettled};
        use ash::vk::Handle as _;
        let (s1, s2) = (vk::Semaphore::from_raw(1), vk::Semaphore::from_raw(2));
        let oom = vk::Result::ERROR_OUT_OF_HOST_MEMORY;
        let dev_oom = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        let lost = vk::Result::ERROR_DEVICE_LOST;
        let (mut ap, mut rp, mut mk) = (vec![], vec![], [Ok(s1), Err(oom)].into_iter());
        assert!(RtSwapchain::take_sem_pair(&mut ap, &mut rp, || mk.next().unwrap()) == Err(oom));
        assert!(ap == [s1] && rp.is_empty());
        assert!(RtSwapchain::take_sem_pair(&mut ap, &mut rp, || Err(dev_oom)) == Err(dev_oom));
        assert!(ap == [s1] && rp.is_empty());
        assert!(matches!(
            RtSwapchain::sem_create_error(oom),
            Acquired::Retry
        ));
        assert!(matches!(
            RtSwapchain::sem_create_error(dev_oom),
            Acquired::Retry
        ));
        assert!(matches!(
            RtSwapchain::sem_create_error(vk::Result::ERROR_UNKNOWN),
            Acquired::Failed
        ));

        let ok = |w: &[vk::SemaphoreSubmitInfo<'_>]| w.len() == 1 && w[0].semaphore == s1;
        let go = |d: &mut _, unidled: &mut bool, g: &mut Vec<_>, sr: Option<_>, ir: Option<_>| {
            let mut idle_calls = 0usize;
            let sub = |w: &[vk::SemaphoreSubmitInfo<'_>]| sr.filter(|_| ok(w)).unwrap();
            let idle = || {
                idle_calls += 1;
                ir.unwrap()
            };
            let errs = RtSwapchain::settle_dirty_with(d, unidled, sub, idle, |s| g.push(s));
            assert_eq!(idle_calls, usize::from(ir.is_some()));
            errs
        };

        // Submit OOM leaves unsettled state intact and skips vkDeviceWaitIdle.
        let (mut d, mut unidled, mut g) = (vec![(s1, Unsettled), (s2, Consumed)], false, vec![]);
        assert_eq!(
            go(&mut d, &mut unidled, &mut g, Some(Err(oom)), None),
            [Some(("vkQueueSubmit2", oom)), None]
        );
        assert!(d == [(s1, Unsettled), (s2, Consumed)] && !unidled && g.is_empty());

        // Submit succeeds, idle OOM: marks un-idled standalone submit; Drop must not destroy.
        assert_eq!(
            go(&mut d, &mut unidled, &mut g, Some(Ok(())), Some(Err(oom))),
            [None, Some(("vkDeviceWaitIdle", oom))]
        );
        assert!(d == [(s1, Consumed), (s2, Consumed)] && unidled && g.is_empty());
        RtSwapchain::drain_drop_dirty(&mut d, true, true, unidled, |s| g.push(s));
        assert!(d == [(s1, Consumed), (s2, Consumed)] && g.is_empty());
        // Subsequent idle success drains and clears un-idled flag without re-submitting.
        assert_eq!(
            go(&mut d, &mut unidled, &mut g, None, Some(Ok(()))),
            [None, None]
        );
        assert!(d.is_empty() && !unidled && g == [s1, s2]);

        // Submit succeeds, idle returns DEVICE_LOST: completion is established, semaphores destroyed.
        let (mut d, mut unidled, mut g) = (vec![(s1, Unsettled), (s2, Consumed)], false, vec![]);
        assert_eq!(
            go(&mut d, &mut unidled, &mut g, Some(Ok(())), Some(Err(lost))),
            [None, Some(("vkDeviceWaitIdle", lost))]
        );
        assert!(d.is_empty() && !unidled && g == [s1, s2]);

        // Submit returns DEVICE_LOST: must still call vkDeviceWaitIdle; DEVICE_LOST or Ok(())
        // from vkDeviceWaitIdle proves completion so dirty semaphores are destroyed.
        for idle_res in [Err(lost), Ok(())] {
            let (mut d, mut unidled, mut g) =
                (vec![(s1, Unsettled), (s2, Consumed)], false, vec![]);
            assert_eq!(
                go(
                    &mut d,
                    &mut unidled,
                    &mut g,
                    Some(Err(lost)),
                    Some(idle_res)
                ),
                [Some(("vkQueueSubmit2", lost)), None]
            );
            assert!(d.is_empty() && !unidled && g == [s1, s2]);
        }

        // Submit returns DEVICE_LOST, idle returns OOM: idle coverage is NOT established, so
        // dirty semaphores stay un-destroyed both here and on Drop under device_lost.
        let (mut d, mut unidled, mut g) = (vec![(s1, Unsettled), (s2, Consumed)], false, vec![]);
        assert_eq!(
            go(
                &mut d,
                &mut unidled,
                &mut g,
                Some(Err(lost)),
                Some(Err(oom))
            ),
            [
                Some(("vkQueueSubmit2", lost)),
                Some(("vkDeviceWaitIdle", oom))
            ]
        );
        assert!(d == [(s1, Consumed), (s2, Consumed)] && unidled && g.is_empty());
        RtSwapchain::drain_drop_dirty(&mut d, true, true, unidled, |s| g.push(s));
        assert!(d == [(s1, Consumed), (s2, Consumed)] && g.is_empty());

        // Drop destroys dirty semaphores under device_lost only when in_flight is empty and no
        // un-idled standalone submit is outstanding.
        let (mut d, mut g) = (vec![(s1, Unsettled), (s2, Consumed)], vec![]);
        RtSwapchain::drain_drop_dirty(&mut d, false, true, false, |s| g.push(s));
        RtSwapchain::drain_drop_dirty(&mut d, true, false, false, |s| g.push(s));
        assert!(d == [(s1, Unsettled), (s2, Consumed)] && g.is_empty());
        RtSwapchain::drain_drop_dirty(&mut d, true, true, false, |s| g.push(s));
        assert!(d.is_empty() && g == [s1, s2]);
    }

    /// Once rt's device is lost, by `lose`, which answers the loss it made, a window's swapchain
    /// over a headless surface on the GPU the test holds makes no Vulkan call on it but its end's
    /// destroys (the module doc, "A lost device"): rt names that loss; a frame committed before it
    /// presents nothing; every draw, at its size or another, answers [`Acquired::Lost`] with no
    /// take, present or create counted and the swapchain made at the first draw kept, retiring
    /// none; a command buffer committed after it fails with the device lost, not in flight; and
    /// the swapchain's end commits no settling acquire for the image taken and not presented, and
    /// waits on nothing. rt refuses nothing on the way, and the loss is logged.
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
        assert!(
            swapchain.present(frame, &shown),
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
        assert!(!swapchain.present(kept, &unshown), "nothing is presented");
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
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let late = queue.command_buffer(on).expect("never a raise");
        let late = late.expect("a command buffer");
        assert_eq!(late.commit(on), Ok(()));
        assert_eq!(late.wait_until_completed(on), Ok(()));
        assert_eq!(
            late.rt().error(),
            Some(rt::CommandBufferError::DeviceLost { in_flight: false }),
            "a commit after the loss"
        );
        // The end's retire: the image taken and not presented gets no settling acquire, and no
        // queue is made for one.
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

    /// A driver answering as the user's report's did (an RTX 4060 Laptop GPU beside the Intel GPU
    /// KWin composites on, NVIDIA 620.73.04): yes to Vulkan's per-platform questions, of Wayland
    /// and of Xlib, which name no window; no for a Wayland window's surface and yes for an X11
    /// window's (`vkGetPhysicalDeviceSurfaceSupportKHR`, as vulkaninfo's per-surface lists showed),
    /// each surface offering `B8G8R8A8_UNORM` in `SRGB_NONLINEAR`. Its `vkGetInstanceProcAddr`,
    /// answering those commands and no others; it counts the surfaces made and destroyed
    /// ([`FAKE_SURFACES`]).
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
            _: *const vk::XlibSurfaceCreateInfoKHR<'_>,
            _: *const vk::AllocationCallbacks<'_>,
            surface: *mut vk::SurfaceKHR,
        ) -> vk::Result {
            // SAFETY: the command's out pointer.
            unsafe { create(FAKE_XLIB, surface) }
        }
        unsafe extern "system" fn support(
            _: vk::PhysicalDevice,
            _: u32,
            surface: vk::SurfaceKHR,
            supported: *mut vk::Bool32,
        ) -> vk::Result {
            // SAFETY: the command's out pointer.
            unsafe { supported.write(vk::Bool32::from(surface.as_raw() == FAKE_XLIB)) };
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn formats(
            _: vk::PhysicalDevice,
            _: vk::SurfaceKHR,
            count: *mut u32,
            formats: *mut vk::SurfaceFormatKHR,
        ) -> vk::Result {
            let format = vk::SurfaceFormatKHR {
                format: FORMAT,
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
    /// X11 windows, so the windows open through X11; each surface the question made is destroyed,
    /// the refused one too. Fake commands: no GPU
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
        let asked = |system| {
            // SAFETY: the fake driver's instance and physical device; it reads none of the
            // windows' pointers.
            unsafe { presents_to_window(&entry, &instance, physical, 0, system) }
        };
        assert_eq!(
            asked(wayland),
            Err(Refused(
                "queue family 0 does not present to the window's surface".to_owned()
            ))
        );
        assert_eq!(asked(x11), Ok(()));
        let counted = FAKE_SURFACES
            .each_ref()
            .map(|n| n.load(std::sync::atomic::Ordering::Relaxed));
        assert_eq!(counted, [2, 2], "surfaces made, destroyed");
    }
}
