//! The library's platform over metal2vulkan-runtime: [`RtPlatform`], core's [`Platform`] over rt's
//! public API, and reims-vgpu's `DefaultPlatform`.
//!
//! **Built piece by piece**, in the order a guest's boot reaches the pieces: the device and its
//! answers, queues, buffers, textures, libraries and pipelines, command buffers and encoders,
//! events, then the display. Built: the device ([`device`]) with its answers ([`answers`] and
//! [`mod@format`]), its command queues ([`queue`]), events, fences and shared events ([`event`]),
//! the reservation of resource indices, buffers and the textures over them ([`buffer`]), with the
//! copies of host pages rt imports no other way ([`copied`]), on Unix the buffers whose memory
//! another API imports (`export`), heaps but sparse ones ([`heap`]),
//! textures made of a descriptor, with their views ([`texture`]), the platform's own take of the
//! tiled textures rt's tiled form makes no levels of, which take a buffer's bytes at their first
//! use ([`tiled`]),
//! command buffers ([`command`]) with their blit, compute and render encoders ([`blit`],
//! [`compute`], [`mod@render`]), render pass descriptors ([`descriptor`]), sampler and
//! depth-stencil states ([`state`]), libraries and their functions ([`library`]), argument
//! encoders' layouts ([`argument`]), compute pipeline states ([`pipeline`]) with their function
//! handles and visible function tables ([`function_table`]), render pipeline states
//! ([`render_pipeline`]), and the swapchain a display's window presents through
//! ([`swapchain`]), its images rt's drawables. Until a piece
//! is built, every call that reaches it is refused ([`unbuilt`]). The call answers as Metal's call answers where it
//! fails: a nil object, an `NSError`, zeros. The refusal is counted under the piece's code,
//! `rt-unbuilt-<piece>`, in the process's degradation counts, and the first of each kind writes a
//! line on stderr. Never a death or a panic.
//!
//! **rt's precision notes** of what it makes, where an object's answers can differ from Metal's
//! on the device, are read at each make and counted under rt's code of each note,
//! `metal2vulkan-degrade-<note>`, the first of each code writing a line on stderr
//! ([`precision`]). None is read at a draw or a dispatch.
//!
//! **An object of a kind no call makes yet is [`Unmade`]**: a type with no values, so its methods
//! are never reached. The piece that makes the kind gives it a type of its own.
//!
//! **What it takes from beside rt** is the platform's and not the runtime's: the OS's VM, clocks
//! and threads ([`crate::os`]), the logger, the degradation counts ([`crate::answer`]), and the
//! trace's clock ([`crate::core::trace`]). It has no device tables, device checks, vendor, device
//! or driver ID branches, or queue-sharing policies: rt has none.
//!
//! rt's floor refuses MoltenVK (it lacks `nullDescriptor`): on a Mac the platform runs over Mesa's
//! KosmicKrisp (`os/macos/rt_driver.rs`).

mod again;
pub(crate) mod answers;
pub(crate) mod argument;
pub mod blit;
pub mod buffer;
pub mod command;
pub(crate) mod compute;
pub(crate) mod copied;
#[cfg(windows)]
pub(crate) mod d3d11_surface;
pub(crate) mod descriptor;
pub mod device;
pub mod diag;
#[cfg(windows)]
pub mod direct_window;
pub(crate) mod event;
pub(crate) mod export;
pub mod fault;
pub(crate) mod format;
pub(crate) mod function_table;
pub(crate) mod gauge_log;
mod guess;
pub(crate) mod handler_times;
pub(crate) mod heap;
mod heaps;
mod holders;
pub(crate) mod icb;
mod known_range;
pub(crate) mod library;
#[cfg(any(test, feature = "testkit"))]
mod live_at_exit;
#[cfg(target_os = "linux")]
mod merge;
pub mod overlap;
mod owed_merges;
pub(crate) mod pipeline;
pub(crate) mod precision;
pub mod program;
pub(crate) mod queue;
pub mod raw_compute;
pub(crate) mod render;
pub(crate) mod render_pipeline;
#[cfg(any(windows, test))]
pub mod screen_rate;
pub mod stage;
pub(crate) mod state;
pub mod summary;
pub(crate) mod surface;
pub mod swapchain;
pub mod texture;
pub mod tiled;
pub mod trip;
pub mod unbuilt;
pub(crate) mod unmade;
pub mod variant_waits;
pub mod window_frames;
pub mod window_times;

use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use metal2vulkan_runtime as rt;

use crate::core::num::ToU64 as _;
use crate::core::platform::os::Threads;
use crate::core::platform::os::clock::Clock as _;
use crate::core::platform::os::vm::HostVm;
use crate::core::platform::types::MtlSize;
use crate::core::platform::values::{RateMapDesc, TextureDesc};
use crate::core::platform::{Handle, ObjId, Platform};
use crate::core::sync::Mutex;
use crate::os::{OsClock, OsThreads, OsVm};
use crate::recorder::recorded;

pub use blit::RtBlitEncoder;
pub use buffer::{
    BlockHolds, IMPORTS_SCATTERED, KnownBlocks, RestoreFence, RtBuffer, holds_at_its_pitch,
    import_known, import_known_runs, pages_memory_kind,
};
#[cfg(target_os = "linux")]
pub use buffer::{import_host_block, takes_pointer};
pub use command::RtCommandBuffer;
pub use compute::RtComputeEncoder;
pub use descriptor::{RateMapFields, RecordedPassDescriptor, TextureFields};
pub use device::RtDevice;
#[cfg(target_os = "linux")]
pub use export::imported_back;
pub use function_table::{RtFunctionHandle, RtFunctionTable};
pub use heap::RtHeap;
pub use icb::{RtIcb, RtIndirectComputeCommand, RtIndirectRenderCommand};
pub use library::{RtFunction, RtLibrary};
pub use pipeline::RtComputePipeline;
pub use queue::RtQueue;
pub use render::RtRenderEncoder;
pub use render_pipeline::RtRenderPipeline;
pub use rt::Block as RtBlock;
pub use state::RtSampler;
pub use texture::RtTexture;
pub use unbuilt::Unbuilt;
pub use unmade::{Unmade, kinds};

use unbuilt::{RtRefusal, count_refusal, refuse};

/// A reference to an object the rt platform made itself: `clone_ref` takes another, and the last
/// one's drop frees the object. Its identity is its allocation's address.
pub struct RtObj<T: Send + Sync + 'static>(
    ManuallyDrop<Arc<T>>,
    #[cfg_attr(
        debug_assertions,
        expect(dead_code, reason = "held for its drop alone")
    )]
    holders::Holder,
);

impl<T: Send + Sync + 'static> RtObj<T> {
    /// A new object holding `value`, with its one reference.
    pub fn new(value: T) -> RtObj<T> {
        RtObj(
            ManuallyDrop::new(Arc::new(value)),
            holders::Holder::default(),
        )
    }

    /// A reference that does not hold the object.
    pub fn downgrade(&self) -> Weak<T> {
        Arc::downgrade(&self.0)
    }
}

impl<T: Send + Sync + 'static> Drop for RtObj<T> {
    /// The release. While the process records its calls ([`crate::recorder`]), the last
    /// reference's is the object's `release` record, written before the object goes.
    fn drop(&mut self) {
        if crate::recorder::on() {
            // SAFETY: the reference is taken once, here, and never touched after.
            let arc = unsafe { ManuallyDrop::take(&mut self.0) };
            let ptr = Arc::as_ptr(&arc).addr().to_u64();
            if let Some(inner) = Arc::into_inner(arc) {
                crate::recorder::released(ptr);
                drop(inner);
            }
            return;
        }
        // SAFETY: the reference is released once, here, and never touched after.
        unsafe { ManuallyDrop::drop(&mut self.0) }
    }
}

impl<T: Send + Sync + 'static> std::ops::Deref for RtObj<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Send + Sync + 'static> std::fmt::Debug for RtObj<T> {
    /// Its pointer and its type; while formatted for the recorder's stream, its stream id
    /// ([`crate::recorder::fmt_obj`]).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let type_name = std::any::type_name::<T>();
        if crate::recorder::on() && crate::recorder::is_formatting() {
            return crate::recorder::fmt_obj(self.id().0, type_name, f);
        }
        write!(f, "<{:#x} {type_name}>", self.id().0)
    }
}

impl<T: Send + Sync + 'static> Handle for RtObj<T> {
    #[cfg_attr(debug_assertions, track_caller)]
    fn clone_ref(&self) -> Self {
        let holder = holders::Holder::of(&self.0);
        RtObj(ManuallyDrop::new(Arc::clone(&self.0)), holder)
    }
    fn id(&self) -> ObjId {
        ObjId(Arc::as_ptr(&self.0).addr().to_u64())
    }
}

/// `MTLSharedEventListener`: the graphics lane's, which a shared event's notifications run on.
/// rt runs them on its completion thread ([`event`]), so it names no thread of its own.
pub struct Listener;

/// The log target of the platform's lines.
const TARGET: &str = "reims_vgpu_vulkan::rt_platform";

/// How long the let-go of the process's device ([`RtPlatform::let_go_of_device`]) waits for its
/// handles beside a step given up (`exit_gate::Waiver`): that step's thread may hold some for good,
/// and the rest go well within this. Ours.
const BESIDE_GIVEN_UP: Duration = Duration::from_millis(500);

/// How often the let-go of the process's device looks at the handles held of it
/// ([`RtPlatform::let_go_of_device`]).
pub const POLL: Duration = Duration::from_millis(1);

/// The process's platform over metal2vulkan-runtime (the module's docs): the OS's VM, clocks and
/// threads, the process's one rt device once asked for, and rt's objects as its pieces are built.
///
/// **Its device goes before the exit.** The release of the last graphics device lets go of the
/// device ([`RtPlatform::let_go_of_device`]), which rt then tears down, as metal2vulkan-runtime's
/// contract asks of a process that exits: it drops the device's last handle first, and a process
/// that cannot quiesces and ends with `_exit` (its docs, "Quiesce and exit"; on NVIDIA's driver
/// an exit with a device live that ran work can end in `SIGSEGV` inside the driver's exit
/// handler). The quiesce ahead of the exit ([`Platform::quiesce`]) answers false while a device
/// lives, so that the host ends with `_exit`.
pub struct RtPlatform {
    vm: OsVm,
    clock: OsClock,
    threads: OsThreads,
    /// The device, made at the first ask ([`device::open`]), or the kind of rt's refusal to make
    /// it, which every ask answers; empty until the first ask, and again once the device was let
    /// go of ([`RtPlatform::let_go_of_device`]), for the next ask to make a new one.
    device: Mutex<Option<Result<RtObj<RtDevice>, RtRefusal>>>,
    /// The most bytes of the host's memory the next device made may hold for the guest at once,
    /// which rt refuses an allocation past ([`RtPlatform::set_host_memory_limit`]); `None`, no
    /// limit, until a graphics device states one.
    host_memory_limit: Mutex<Option<u64>>,
    /// The devices a let-go took and did not see torn down within its bound
    /// ([`RtPlatform::let_go_of_device`]), for the exit's quiesce, which answers false while one
    /// lives.
    unended: Mutex<Vec<Unended>>,
    /// The let-gos in progress that took the device ([`LettingGo`]): it is in neither
    /// `device` nor `unended` until each returns, and lives meanwhile, for the exit's quiesce on
    /// another thread, which answers false.
    letting_go: AtomicUsize,
}

/// One of [`RtPlatform::letting_go`], from the let-go's take of the device to its return.
struct LettingGo<'a>(&'a AtomicUsize);

impl<'a> LettingGo<'a> {
    fn new(count: &'a AtomicUsize) -> LettingGo<'a> {
        count.fetch_add(1, Ordering::SeqCst);
        LettingGo(count)
    }
}

impl Drop for LettingGo<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A device a let-go took and did not see torn down within its bound
/// ([`RtPlatform::let_go_of_device`]).
struct Unended {
    /// The device, where rt's quiesce of it answered false: kept to the exit, since its drop
    /// would wait with no deadline for the threads and the GPU work the quiesce did not see end.
    device: Option<RtObj<RtDevice>>,
    /// The let-go's handle of the instance it was made on, where the let-go's wait for its
    /// teardown ran out: kept to the exit, since rt's docs (Teardown) have the consumer wait for
    /// the teardown before it drops its instance.
    instance: Option<rt::Instance>,
}

impl Unended {
    /// Whether the device is torn down: its handles all dropped and rt's teardown of it ended,
    /// its thread joined (rt's `Instance::wait_until_devices_torn_down`, which this asks with no
    /// wait).
    fn ended(&self) -> bool {
        self.device.is_none()
            && (self.instance.as_ref())
                .is_some_and(|instance| instance.wait_until_devices_torn_down(Duration::ZERO))
    }
}

impl Default for RtPlatform {
    fn default() -> RtPlatform {
        RtPlatform::new()
    }
}

/// The bound of the let-go of a platform's drop: the release's (reims-vgpu's `LET_GO_BOUND`), and in
/// test builds a longer one, past which the test fails ([`live_at_exit`]).
#[cfg(not(any(test, feature = "testkit")))]
const DROP_LET_GO: Duration = Duration::from_secs(5);
#[cfg(any(test, feature = "testkit"))]
const DROP_LET_GO: Duration = live_at_exit::BOUND;

/// A platform that drops lets go of its device first ([`RtPlatform::let_go_of_device`]), so that
/// rt's teardown of it has ended when the drop returns. metal2vulkan-runtime's docs (Teardown):
/// "Every gauge reads zero only once the `VkDevice` is destroyed, so a consumer whose last handle
/// dropped in a handler waits for that before it drops its instance or exits." Where the
/// device's last handle goes in a shared event's notification or a command buffer's handler, on
/// rt's thread, rt tears the device down on its reaper once that returns, and a process ending
/// meanwhile races the teardown. The let-go holds the platform's handle until rt's threads ended
/// and drops it on the dropping thread, then waits, bounded, for the teardown, and drops its
/// handle of the instance last. The process's platform lives to the exit, so this serves the
/// platforms tests make. A let-go past its bound is logged with what was left (handles beyond
/// the platform's, rt's threads or GPU work, or a teardown not ended), and the devices and
/// instances kept to the exit are left undropped, since their drops would wait with no deadline
/// or come ahead of the teardown. In a test build it ends the process as a failed test
/// ([`live_at_exit`]).
impl Drop for RtPlatform {
    fn drop(&mut self) {
        self.let_go_at_the_drop(DROP_LET_GO);
        std::mem::forget(std::mem::take(&mut *self.unended.lock()));
    }
}

impl std::fmt::Debug for RtPlatform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RtPlatform").finish_non_exhaustive()
    }
}

impl RtPlatform {
    /// The process's platform. Make one per process (D17). It installs what the OS's services need
    /// first ([`crate::os::install_process_services`]), and the trace's clock: the Vulkan
    /// platform's ([`crate::gpu::timing::trace_clock`]), which the tools that read a trace place
    /// its events by, so a run with the trace's file (`REIMS_VGPU_TRACE`) writes its events on rt
    /// too. Without the file the clock writes nothing ([`crate::core::trace`]).
    pub fn new() -> RtPlatform {
        crate::os::install_process_services();
        crate::recorder::start_from_env();
        crate::core::trace::set_clock(crate::gpu::timing::trace_clock);
        RtPlatform {
            vm: OsVm::new(),
            clock: OsClock::new(),
            threads: OsThreads::new(),
            device: Mutex::new(None),
            host_memory_limit: Mutex::new(None),
            unended: Mutex::new(Vec::new()),
            letting_go: AtomicUsize::new(0),
        }
    }

    /// The let-go of the platform's drop, within `bound`.
    fn let_go_at_the_drop(&self, bound: Duration) {
        if let Err(held) = self.let_go_of_device(bound) {
            let left = format!(
                "the platform's drop left its device: after {bound:?}, {held} still held it"
            );
            #[cfg(any(test, feature = "testkit"))]
            live_at_exit::fail(&left);
            #[cfg(not(any(test, feature = "testkit")))]
            log::warn!(target: TARGET, "{left}");
        }
    }

    /// The most bytes of the host's memory each device the platform makes from now on may hold
    /// at once for the guest, `bytes` (`None`: no limit): the pool's Shared allocations and, where
    /// the GPU shares the host's memory, its Private memory and textures, else the Private memory
    /// that spilled out of the GPU's Private memory type, which rt counts (`Gauges::host_bytes`)
    /// and refuses an allocation past, before it calls the driver (rt's
    /// `DeviceOptions::host_memory_limit`, `Limit::HostMemory`). A GPU that shares the host's
    /// memory may be held to less (`device::open`). A graphics device states the
    /// guest's RAM before it asks for its device (reims-vgpu's `ApiPlatform::limit_host_memory`),
    /// and the device is made at the first ask ([`Self::system_default_device`]). Where a device
    /// is made already, it keeps the limit it was made with, and a line at debug says so: the
    /// limit given here is the next device's, after a let-go ([`Self::let_go_of_device`]). The
    /// stage helper's device holds no memory of the guest's and takes none (`device::open`).
    pub fn set_host_memory_limit(&self, bytes: Option<u64>) {
        *self.host_memory_limit.lock() = bytes;
        if matches!(*self.device.lock(), Some(Ok(_))) {
            log::debug!(
                target: TARGET,
                "the host-memory limit {bytes:?} is the next device's: the process's device is \
                 made already, with the limit it was made with"
            );
        }
    }

    /// `MTLCreateSystemDefaultDevice()`: the process's one device ([`device`]'s docs), made at the
    /// first ask; `None` where rt refuses to make it, counted at each ask under the kind of its
    /// refusal, and logged at the first.
    pub fn system_default_device(&self) -> Option<RtObj<RtDevice>> {
        self.device_at("MTLCreateSystemDefaultDevice")
    }

    /// The device, made at the first ask after the platform's start or a let-go, from `sel`
    /// (the type's docs).
    fn device_at(&self, sel: &'static str) -> Option<RtObj<RtDevice>> {
        let mut made_now = false;
        let mut slot = self.device.lock();
        let device = slot.get_or_insert_with(|| {
            made_now = true;
            let limit = *self.host_memory_limit.lock();
            device::open(self.vm.page_size(), limit).map_err(|unopened| unopened.refuse(sel))
        });
        match device {
            Ok(device) => Some(device.clone_ref()),
            Err(kind) => {
                if !made_now {
                    count_refusal(*kind);
                }
                None
            }
        }
    }

    /// Lets go of the process's device: what the release of the last graphics device does
    /// (reims-vgpu's `ApiPlatform::let_go_of_devices`), so that no device of rt's is live as the
    /// process exits (the type's docs). In order, each wait ending by `bound`:
    /// - it waits for every handle beyond the platform's own to go (an object, a command buffer
    ///   still running, a thread that holds one, the pool's source of blocks), looking every
    ///   [`POLL`], for [`BESIDE_GIVEN_UP`] at most where a thread stands in a driver's call that
    ///   was given up. Where one outlives the wait, nothing goes, and `Err` says how many still held
    ///   it, with where each was taken in a build that counts them ([`holders`]);
    /// - it gives the device's gauges to the counts line's highest (`device::note_gauges`), as
    ///   they are with every handle but the platform's gone: rt's teardown sets them to zero, and
    ///   the counts line of an exit after a let-go is written after the teardown;
    /// - rt's `Device::quiesce`, so that the drop's wait for rt's threads and GPU work, which
    ///   has no deadline, finds them ended. Where it answers false, the device is kept to the
    ///   exit, and `Err` says so, with rt's gauges of it;
    /// - the drop of the platform's handle, on this thread, which tears the device down where it
    ///   was rt's last; then the wait for the teardown, rt's own
    ///   (`Instance::wait_until_devices_torn_down` of the instance the device was made on): its
    ///   `VkDevice` destroyed, every object of it freed and the thread that tore it down joined,
    ///   where a handle of rt's that this platform does not count (an rt object's, a thread's)
    ///   was the last; then the drop of the let-go's handle of that instance, which rt's docs
    ///   (Teardown) put after that wait. Where the teardown outlives the wait, `Err` gives rt's
    ///   gauges of the device, and the instance's handle is kept to the exit.
    ///
    /// A device taken and not torn down makes the exit's quiesce answer false while it lives,
    /// and one on another thread while this one is still at it.
    /// The next ask makes a new device, whose IDs start from new pools. `Ok`, with nothing let
    /// go of, where no device was made, where rt refused to make it (every ask still answers
    /// the refusal), and once the process's exit began (the exit gate closed): a thread the drop
    /// would join may be parked for good then.
    pub fn let_go_of_device(&self, bound: Duration) -> Result<(), String> {
        if crate::exit_gate::closed() {
            return Ok(());
        }
        let began = self.clock.now_mono();
        let until = began.saturating_add(bound);
        // Counted under the slot's lock, and to the return, once the device is torn down or among
        // the unended: the exit's quiesce finds the device in one of the three.
        let (device, _letting_go) = loop {
            let mut slot = self.device.lock();
            let beyond = match slot.as_ref() {
                Some(Ok(device)) => Arc::strong_count(&device.0).saturating_sub(1),
                Some(Err(_)) | None => return Ok(()),
            };
            if beyond == 0
                && let Some(Ok(device)) = slot.take()
            {
                break (device, LettingGo::new(&self.letting_go));
            }
            let now = self.clock.now_mono();
            let stands = crate::exit_gate::steps_given_up() > 0
                && now >= began.saturating_add(BESIDE_GIVEN_UP);
            if stands || now >= until {
                let named = match slot.as_ref() {
                    Some(Ok(device)) => holders::named(device),
                    Some(Err(_)) | None => String::new(),
                };
                return Err(format!(
                    "the rt device by {beyond} handles beyond the platform's{named}"
                ));
            }
            drop(slot);
            std::thread::sleep(POLL);
        };
        let facts = device.facts();
        let named = format!("{} (registry ID {:#x})", facts.name, facts.registry_id);
        let counters = device.rt().counters();
        // Its gauges to the counts line's highest while it lives: rt's teardown sets them to
        // zero, and the exit's counts line comes after it.
        device::note_gauges(&counters.gauges());
        let left = until.saturating_duration_since(self.clock.now_mono());
        if !device.rt().quiesce(left) {
            self.unended.lock().push(Unended {
                device: Some(device),
                instance: None,
            });
            return Err(format!(
                "rt's threads or GPU work on {named}, which its quiesce did not see end (its \
                 gauges {:?}),",
                counters.gauges()
            ));
        }
        let instance = device.instance().clone();
        drop(device);
        let left = until.saturating_duration_since(self.clock.now_mono());
        if instance.wait_until_devices_torn_down(left) {
            drop(instance);
            log::debug!(
                target: "reims_vgpu_vulkan::let_go",
                "let go of 1 GPU devices: rt's {named}"
            );
            return Ok(());
        }
        let gauges = counters.gauges();
        self.unended.lock().push(Unended {
            device: None,
            instance: Some(instance),
        });
        Err(format!(
            "rt's objects of {named}, its teardown not ended (its gauges {gauges:?}),"
        ))
    }
}

impl Platform for RtPlatform {
    type Device = RtObj<RtDevice>;
    type Program = RtObj<program::RtProgram>;
    type CommandQueue = RtObj<RtQueue>;
    type CommandBuffer = RtObj<RtCommandBuffer>;
    type BlitEncoder = RtObj<RtBlitEncoder>;
    type ComputeEncoder = RtObj<RtComputeEncoder>;
    type RenderEncoder = RtObj<RtRenderEncoder>;
    type Buffer = RtObj<RtBuffer>;
    type Texture = RtObj<RtTexture>;
    type Heap = RtObj<RtHeap>;
    type SamplerState = RtObj<RtSampler>;
    type DepthStencilState = RtObj<metal2vulkan_runtime::DepthStencilState>;
    type Fence = RtObj<metal2vulkan_runtime::Fence>;
    type Event = RtObj<metal2vulkan_runtime::Event>;
    type SharedEvent = RtObj<metal2vulkan_runtime::SharedEvent>;
    type SharedEventListener = RtObj<Listener>;
    type Library = RtObj<RtLibrary>;
    type Function = RtObj<RtFunction>;
    type ComputePipeline = RtObj<RtComputePipeline>;
    type FunctionHandle = RtObj<RtFunctionHandle>;
    type VisibleFunctionTable = RtObj<RtFunctionTable>;
    type DynamicLibrary = Unmade<kinds::DynamicLibrary>;
    type RenderPipeline = RtObj<RtRenderPipeline>;
    type RateMap = Unmade<kinds::RateMap>;
    type Icb = RtObj<RtIcb>;
    type IndirectRenderCommand<'a> = RtIndirectRenderCommand<'a>;
    type IndirectComputeCommand<'a> = RtIndirectComputeCommand<'a>;
    type TextureDescriptor = RtObj<TextureFields>;
    type RateMapDescriptor = RtObj<RateMapFields>;
    type RateMapLayerDescriptor = Unmade<kinds::RateMapLayerDescriptor>;
    type Clock = OsClock;
    type DispatchVariant = rt::DispatchVariant;

    fn new_shared_event_listener(&self) -> RtObj<Listener> {
        RtObj::new(Listener)
    }

    /// Unbuilt: nil ([`Unbuilt::RateMap`]), as Metal answers for a count it refuses.
    fn new_rate_map_layer(
        &self,
        sample_count: MtlSize,
    ) -> Option<Unmade<kinds::RateMapLayerDescriptor>> {
        recorded!(
            (
                "MTLRasterizationRateLayerDescriptor.initWithSampleCount:",
                self,
                sample_count
            ),
            || -> Option<Unmade<kinds::RateMapLayerDescriptor>> {
                let _ = sample_count;
                refuse(Unbuilt::RateMap, "initWithSampleCount:");
                None
            }
        )
    }

    fn texture_descriptor(&self, desc: &TextureDesc) -> RtObj<TextureFields> {
        recorded!(
            ("m2v.textureDescriptor", self, desc),
            || -> RtObj<TextureFields> { RtObj::new(TextureFields::new(*desc)) }
        )
    }

    /// Unbuilt ([`Unbuilt::RateMap`]): a descriptor that keeps nothing.
    fn rate_map_descriptor(&self, desc: &RateMapDesc) -> RtObj<RateMapFields> {
        recorded!(
            ("m2v.rateMapDescriptor", self, desc),
            || -> RtObj<RateMapFields> {
                let _ = desc;
                refuse(Unbuilt::RateMap, "MTLRasterizationRateMapDescriptor");
                RtObj::new(RateMapFields)
            }
        )
    }

    /// The process's one device ([`RtPlatform::system_default_device`]) where `registry_id` is
    /// its registry ID; `None` for any other, as Metal answers for an ID no device has.
    fn open_device(&self, registry_id: u64) -> Option<RtObj<RtDevice>> {
        recorded!(
            ("MTLCreateSystemDefaultDevice", self, registry_id),
            || -> Option<RtObj<RtDevice>> {
                let device = self.device_at("MTLCopyAllDevices")?;
                (device.facts().registry_id == registry_id).then_some(device)
            }
        )
    }

    fn vm(&self) -> &dyn HostVm {
        &self.vm
    }

    fn clock(&self) -> &OsClock {
        &self.clock
    }

    fn threads(&self) -> &dyn Threads {
        &self.threads
    }

    /// rt's `Device::free_given_back` of the process's device, where one was made: rt frees an
    /// import given back at a moment no command buffer records and no submission is due, up to a
    /// second later, as a driver may hold the device's submissions for the whole of a free.
    fn free_given_back(&self) -> usize {
        let made = match self.device.lock().as_ref() {
            Some(Ok(device)) => Some(device.clone_ref()),
            Some(Err(_)) | None => None,
        };
        made.map_or(0, |device| device.rt().free_given_back())
    }

    /// rt's gauges of its memory and its counts of calls short of it ([`device::memory_held`]).
    fn gpu_memory_held(&self) -> String {
        device::memory_held()
    }

    /// The library's threads first, then rt's: closes the live device's stage fills
    /// ([`stage`]), so that a dispatch held on one is refused at once, its helper killed, and none
    /// starts; closes the exit gate ahead of the exit, so that a thread of the library's parks at
    /// its next step, and waits for the steps in progress on other threads
    /// ([`crate::exit_gate::close_ahead`]); then, where the process's device lives,
    /// rt's `Device::quiesce` of it with what is left of `bound`: rt's submit thread submits what
    /// is ready and ends the rest unrun, the GPU completes what was submitted, and rt's threads
    /// end. Nothing is freed. True where the steps ended in time and no device of rt's lives:
    /// none was made, or the release of the last graphics device let go of it
    /// ([`RtPlatform::let_go_of_device`]). False where one lives, quiesced or not, since rt
    /// supports no `exit()` with a device live (metal2vulkan-runtime's docs, "Quiesce and exit"),
    /// or where a let-go on another thread is still tearing one down, and where a step outlasted
    /// the wait, which it warns of.
    fn quiesce(&self, bound: Duration) -> bool {
        let until = self.clock.now_mono().saturating_add(bound);
        // First, so that no step the close waits for waits out a stage's fill.
        let opened = match self.device.lock().as_ref() {
            Some(Ok(device)) => Some(device.clone_ref()),
            Some(Err(_)) | None => None,
        };
        if let Some(device) = opened {
            device.stage_fills().close();
        }
        let parked = crate::exit_gate::close_ahead(until);
        let live = match self.device.lock().as_ref() {
            Some(Ok(device)) => Some(device.clone_ref()),
            Some(Err(_)) | None => None,
        };
        let stopped = live.as_ref().is_none_or(|device| {
            let left = until.saturating_duration_since(self.clock.now_mono());
            device.rt().quiesce(left)
        });
        if !(parked && stopped) {
            log::warn!(
                target: TARGET,
                "the quiesce ahead of the exit ended after {bound:?} with a thread still in the \
                 GPU's work"
            );
        }
        // The let-gos in progress before the unended, which one adds its device to before it
        // returns: read the other way, a device could go from one to the other unseen.
        let letting_go = self.letting_go.load(Ordering::SeqCst);
        let mut gauges: Vec<rt::Gauges> = (live.iter())
            .map(|device| device.rt().counters().gauges())
            .collect();
        let made = gauges.len();
        let mut unended = 0_usize;
        for kept in (self.unended.lock().iter()).filter(|unended| !unended.ended()) {
            unended = unended.saturating_add(1);
            gauges.extend((kept.device.iter()).map(|device| device.rt().counters().gauges()));
        }
        let live = made.saturating_add(letting_go).saturating_add(unended);
        if live > 0 {
            log::debug!(
                target: "reims_vgpu_vulkan::let_go",
                "{live} GPU devices live at the exit, {letting_go} of them in a let-go and \
                 {unended} kept by one that ran out of its bound: the process ends with _exit; \
                 rt's gauges {gauges:?}"
            );
        }
        parked && live == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::answer::counted;
    use crate::core::platform::descriptor::TextureDescriptor;

    /// The platform installs the trace's clock at its start, so a run with the trace's file
    /// writes events on rt as on the Vulkan platform: an event after the platform's start is a
    /// line of the file, on the clock's time.
    #[test]
    fn a_trace_run_writes_events() {
        use crate::core::trace;
        // nextest runs each test in a process of its own, whose trace file is this one
        let path = std::env::temp_dir().join(format!("rvg-rt-trace-{}.txt", std::process::id()));
        assert!(trace::to_file(&path));
        assert!(!trace::on(), "no clock before the platform's start");
        let _platform = RtPlatform::new();
        assert!(trace::on());
        let before = crate::gpu::timing::trace_clock();
        trace::event("probe", &[7]);
        trace::flush_before_death();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let probe = text.lines().find(|l| l.split(' ').nth(2) == Some("probe"));
        let fields: Vec<&str> = probe.expect("the event's line").split(' ').collect();
        let at: u64 = fields[0].parse().unwrap();
        assert!(at >= before && before > 0, "{text}");
        assert_eq!(fields[3..], ["7"]);
    }

    /// A rate map's layer is refused as nil and counted; its descriptor keeps nothing and reads as
    /// one with no layers.
    #[test]
    fn an_unbuilt_rate_map_is_a_counted_typed_refusal() {
        use crate::core::platform::rate_map::RateMapDescriptor;
        let platform = RtPlatform::new();
        let code = Unbuilt::RateMap.code();
        let before = counted(code);
        let size = MtlSize {
            width: 2,
            height: 2,
            depth: 0,
        };
        assert!(platform.new_rate_map_layer(size).is_none());
        let descriptor = platform.rate_map_descriptor(&RateMapDesc::default());
        assert_eq!(RateMapDescriptor::<RtPlatform>::layer_count(&descriptor), 0);
        assert!(counted(code) >= before + 3, "{code}");
    }

    /// Commits 8 empty command buffers on a queue of `device`'s, each with a completed handler
    /// that counts its run in the answer.
    fn commit_work(
        device: &RtObj<RtDevice>,
    ) -> (RtObj<RtQueue>, Arc<std::sync::atomic::AtomicU32>) {
        use std::sync::atomic::{AtomicU32, Ordering};

        use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use crate::core::platform::device::GpuDevice as _;

        let queue = device.new_command_queue().expect("a command queue");
        let ended = Arc::new(AtomicU32::new(0));
        for _ in 0..8 {
            let buffer = (queue.command_buffer()).expect("a command buffer");
            let ended = Arc::clone(&ended);
            let handler = Box::new(move |_: crate::core::platform::command::CompletedInfo| {
                ended.fetch_add(1, Ordering::SeqCst);
            });

            buffer.add_completed_handler(handler);
            assert_eq!(buffer.commit(), Ok(()));
        }
        (queue, ended)
    }

    /// A traced commit, on the GPU the test holds, writes the Vulkan platform's `cbdone` at its
    /// completion: its commit number, then its commit's time and rt's submission and GPU times
    /// on the trace's clock, in their order (an empty command buffer's GPU times are at its
    /// submission's end or later) and none after the line's own time; and its commit writes
    /// rt's metrics (`command::trace_metrics`), each `rtmetrics` with an `rtcounts` beside it
    /// that holds all its values, the first the wall clock as it was written.
    #[test]
    fn on_vulkan_a_traced_commit_writes_its_cbdone_and_rt_metrics() {
        use std::sync::atomic::Ordering;

        use crate::core::trace;
        // nextest runs each test in a process of its own, whose trace file is this one
        let path = std::env::temp_dir().join(format!("rvg-rt-cbdone-{}.txt", std::process::id()));
        assert!(trace::to_file(&path));
        let clock = crate::os::OsClock::new();
        let wall_before = clock.now_wall().as_nanos();
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU");
        let (_queue, ended) = commit_work(&device);
        let start = clock.now_mono();
        while ended.load(Ordering::SeqCst) < 8 {
            let waited = clock.now_mono().saturating_duration_since(start);
            assert!(waited < Duration::from_secs(10), "8 completions in 10 s");
            std::thread::sleep(Duration::from_millis(1));
        }
        trace::flush_before_death();
        let wall_after = clock.now_wall().as_nanos();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let lines = |kind: &str| -> Vec<Vec<u64>> {
            (text.lines())
                .map(|l| l.split(' ').collect::<Vec<_>>())
                .filter(|f| f.get(2) == Some(&kind))
                .map(|f| {
                    let at = f[0].parse::<u64>().unwrap();
                    let values = f[3..].iter().map(|v| v.parse::<u64>().unwrap());
                    std::iter::once(at).chain(values).collect()
                })
                .collect()
        };
        let done = lines("cbdone");
        assert_eq!(done.len(), 8, "{text}");
        let mut numbers: Vec<u64> = done.iter().map(|f| f[2]).collect();
        numbers.sort_unstable();
        assert_eq!(numbers, (1..=8).collect::<Vec<_>>(), "{text}");
        for f in &done {
            let [
                line,
                _id,
                _n,
                at,
                kernel_start,
                kernel_end,
                gpu_start,
                gpu_end,
            ] = f[..]
            else {
                panic!("cbdone's 7 values: {text}");
            };
            assert!(at > 0, "{text}");
            // rt's clock moved onto the trace's, which drift apart by far less than this
            assert!(at <= kernel_start + 1_000_000, "{text}");
            assert!(kernel_start <= kernel_end, "{text}");
            assert!(kernel_end <= gpu_start && gpu_start <= gpu_end, "{text}");
            assert!(gpu_end <= line, "{text}");
        }
        let metrics = lines("rtmetrics");
        assert!(!metrics.is_empty(), "{text}");
        assert!(metrics.iter().all(|f| f.len() == 19), "{text}");
        let counts = lines("rtcounts");
        assert_eq!(counts.len(), metrics.len(), "{text}");
        assert!(
            counts.iter().all(|f| f.len() == 1 + command::COUNTS),
            "{text}"
        );
        assert!(
            (counts.iter()).all(|f| (wall_before..=wall_after).contains(&f[1])),
            "{text}"
        );
    }

    /// A compute state made and kept, on the GPU the test holds, moves both of rt's kernel
    /// gauges by one, its compiled kernel (`Gauges::kernels`) and its entry in the device's map
    /// of compiled contents (`Gauges::kernel_entries`): the counts line carries each at least at
    /// its value with the state kept (`device::fold_metrics`), and each `rtcounts` the commits
    /// after it write ends with both as they are.
    #[test]
    fn on_vulkan_a_kernel_made_and_kept_moves_both_kernel_gauges() {
        use std::sync::atomic::Ordering;

        use crate::core::platform::device::GpuDevice as _;
        use crate::core::platform::resource::Library as _;
        use crate::core::trace;

        /// `tests/shaders/compute_tgstatic.metal`'s kernel.
        const TGSTATIC: &[u8] = include_bytes!("../../../tests/shaders/compute_tgstatic.metallib");

        // nextest runs each test in a process of its own, whose trace file is this one
        let path = std::env::temp_dir().join(format!("rvg-rt-kernel-{}.txt", std::process::id()));
        assert!(trace::to_file(&path));
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU");
        let counters = device.rt().counters();
        let before = counters.gauges();
        let library = device.new_library(TGSTATIC);
        let library = library.expect("a metallib").expect("a library");
        let made = library.new_function("tg_static");
        let kernel = made.expect("the kernel");
        let made = device.new_compute_pipeline_state_for_function(Some(&kernel));
        let state = made.expect("a compute state").expect("a compute state");
        let kept = counters.gauges();
        assert_eq!(kept.kernels, before.kernels + 1);
        assert_eq!(kept.kernel_entries, before.kernel_entries + 1);
        device::fold_metrics();
        assert!(counted("rt-kernels-most") >= kept.kernels);
        assert!(counted("rt-kernel-entries-most") >= kept.kernel_entries);

        let (_queue, ended) = commit_work(&device);
        let clock = crate::os::OsClock::new();
        let start = clock.now_mono();
        while ended.load(Ordering::SeqCst) < 8 {
            let waited = clock.now_mono().saturating_duration_since(start);
            assert!(waited < Duration::from_secs(10), "8 completions in 10 s");
            std::thread::sleep(Duration::from_millis(1));
        }
        trace::flush_before_death();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let counts: Vec<Vec<u64>> = (text.lines())
            .map(|l| l.split(' ').collect::<Vec<_>>())
            .filter(|f| f.get(2) == Some(&"rtcounts"))
            .map(|f| f[3..].iter().map(|v| v.parse::<u64>().unwrap()).collect())
            .collect();
        assert!(!counts.is_empty(), "{text}");
        for values in &counts {
            assert_eq!(values.len(), command::COUNTS, "{text}");
            let end = &values[command::COUNTS - 2..];
            assert_eq!(end, [kept.kernels, kept.kernel_entries], "{text}");
        }
        drop(state);
    }

    /// Runs the test named `test` again in a child process, with `RVG_QUIESCE_CHILD` naming it:
    /// its exit status and its standard error.
    fn run_child(test: &str) -> (Option<i32>, String) {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture", "--test-threads=1"])
            .env("RVG_QUIESCE_CHILD", test)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        println!("{stderr}");
        (out.status.code(), stderr)
    }

    /// A quiesce ahead of the exit with the device live, on the GPU the test holds, in a child
    /// process: work committed just before it ends, completed or unrun, with its handler run;
    /// rt's quiesce stopped in time, and the answer is false all the same, since rt supports no
    /// `exit()` with a device live; a second call answers false at once; the exit gate is
    /// closed; a command buffer made after it is refused and counted; and the child then ends
    /// with `_exit`, as the host does on false, with status 0.
    #[test]
    fn on_vulkan_a_quiesce_with_the_device_live_stops_it_and_answers_false() {
        use std::sync::atomic::Ordering;

        use crate::core::platform::command::CommandQueue as _;

        const TEST: &str = "rt_platform::tests::\
            on_vulkan_a_quiesce_with_the_device_live_stops_it_and_answers_false";
        unsafe extern "C" {
            /// The C library's `_exit`, which ends the process with no exit handler run.
            safe fn _exit(status: i32) -> !;
        }
        let say = |line: &str| eprintln!("{line}");
        if std::env::var("RVG_QUIESCE_CHILD").as_deref() == Ok(TEST) {
            let platform = RtPlatform::new();
            let device = (platform.system_default_device()).expect("an rt device on the GPU");
            let (queue, ended) = commit_work(&device);
            let clock = crate::os::OsClock::new();
            let start = clock.now_mono();
            let first = platform.quiesce(Duration::from_secs(5));
            let took = clock.now_mono().saturating_duration_since(start);
            say(&format!(
                "quiesce answered {first} in {} ms",
                took.as_millis()
            ));
            say(&format!(
                "rt's quiesce answered {}",
                device.rt().quiesce(Duration::ZERO)
            ));
            say(&format!("handlers run {}", ended.load(Ordering::SeqCst)));
            let start = clock.now_mono();
            let second = platform.quiesce(Duration::from_secs(5));
            let took = clock.now_mono().saturating_duration_since(start);
            say(&format!(
                "a second quiesce answered {second}, at once {}",
                took < Duration::from_millis(100)
            ));
            say(&format!("gate closed {}", crate::exit_gate::closed()));
            let code = RtRefusal::Quiesced.code();
            let before = counted(code);
            let refused = queue.command_buffer().is_none();
            say(&format!(
                "a command buffer after it refused {refused}, counted {}",
                counted(code).saturating_sub(before)
            ));
            _exit(0)
        }
        let (status, stderr) = run_child(TEST);
        assert_eq!(status, Some(0), "{stderr}");
        for line in [
            "quiesce answered false",
            "rt's quiesce answered true",
            "handlers run 8",
            "a second quiesce answered false, at once true",
            "gate closed true",
            "a command buffer after it refused true, counted 1",
        ] {
            assert!(stderr.contains(line), "no {line:?}: {stderr}");
        }
    }

    /// The order the host's quit takes, on the GPU the test holds, in a child process: work
    /// committed, every handle of the device dropped but the platform's, then the let-go, which
    /// waits for the work and tears the device down on this thread (rt's gauges of it all read
    /// zero); then the quiesce ahead of the exit, which finds no device and answers true; then
    /// `exit()`, which runs the exit handlers, the driver's among them, and ends with status 0.
    #[test]
    fn on_vulkan_the_let_go_drops_the_device_so_the_quiesce_answers_true_and_the_exit_runs() {
        use std::sync::atomic::Ordering;

        const TEST: &str = "rt_platform::tests::\
            on_vulkan_the_let_go_drops_the_device_so_the_quiesce_answers_true_and_the_exit_runs";
        unsafe extern "C" {
            /// The C library's `exit`, which runs the exit handlers, as QEMU's exit does.
            fn exit(status: i32) -> !;
        }
        let say = |line: &str| eprintln!("{line}");
        if std::env::var("RVG_QUIESCE_CHILD").as_deref() == Ok(TEST) {
            let platform = RtPlatform::new();
            let device = (platform.system_default_device()).expect("an rt device on the GPU");
            let counters = device.rt().counters();
            let (queue, ended) = commit_work(&device);
            drop((queue, device));
            let let_go = platform.let_go_of_device(Duration::from_secs(5));
            say(&format!("let-go answered {let_go:?}"));
            say(&format!("handlers run {}", ended.load(Ordering::SeqCst)));
            say(&format!(
                "gauges zero {}",
                counters.gauges() == rt::Gauges::default()
            ));
            let clock = crate::os::OsClock::new();
            let start = clock.now_mono();
            let quiesced = platform.quiesce(Duration::from_secs(5));
            let took = clock.now_mono().saturating_duration_since(start);
            say(&format!(
                "quiesce answered {quiesced}, at once {}",
                took < Duration::from_millis(100)
            ));
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let (status, stderr) = run_child(TEST);
        assert_eq!(status, Some(0), "{stderr}");
        for line in [
            "let-go answered Ok(())",
            "handlers run 8",
            "gauges zero true",
            "quiesce answered true, at once true",
        ] {
            assert!(stderr.contains(line), "no {line:?}: {stderr}");
        }
    }

    /// A test that leaves its device live fails, with one line that says so, and its process never
    /// reaches the driver's exit handlers: one whose platform's drop runs out of its bound beside a
    /// handle left, which the line names, on the GPU the test holds. In a child process.
    #[test]
    fn on_vulkan_a_platform_dropped_with_its_device_held_fails_the_test() {
        const TEST: &str =
            "rt_platform::tests::on_vulkan_a_platform_dropped_with_its_device_held_fails_the_test";
        if std::env::var("RVG_QUIESCE_CHILD").as_deref() == Ok(TEST) {
            let platform = RtPlatform::new();
            let device = (platform.system_default_device()).expect("an rt device on the GPU");
            platform.let_go_at_the_drop(Duration::from_millis(50));
            drop(device);
            return;
        }
        let (status, stderr) = run_child(TEST);
        assert_eq!(status, Some(live_at_exit::FAILED), "{stderr}");
        let said = "at its process's end: the platform's drop left its device: after 50ms, the rt \
                    device by 1 handles beyond the platform's";
        assert!(stderr.contains(said), "no {said:?}: {stderr}");
    }

    /// A test whose platform is never dropped fails the same way, at the exit's first handler,
    /// with the device's name, on the GPU the test holds. In a child process.
    #[cfg(unix)]
    #[test]
    fn on_vulkan_a_device_live_at_the_exit_fails_the_test() {
        const TEST: &str = "rt_platform::tests::on_vulkan_a_device_live_at_the_exit_fails_the_test";
        if std::env::var("RVG_QUIESCE_CHILD").as_deref() == Ok(TEST) {
            let platform = RtPlatform::new();
            let device = (platform.system_default_device()).expect("an rt device on the GPU");
            eprintln!("made {}", device.facts().name);
            std::mem::forget(platform);
            return;
        }
        let (status, stderr) = run_child(TEST);
        assert_eq!(status, Some(live_at_exit::FAILED), "{stderr}");
        let made = (stderr.lines()).find_map(|line| line.strip_prefix("made "));
        let said = format!(
            "at its process's end: {} (rt's gauges",
            made.expect("a device")
        );
        assert!(stderr.contains(&said), "no {said:?}: {stderr}");
    }

    /// A let-go that a handle outlives says where the handle was taken, on the GPU the test holds.
    #[cfg(debug_assertions)]
    #[test]
    fn on_vulkan_a_let_go_says_where_a_handle_left_was_taken() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU");
        let left = device.clone_ref();
        drop(device);
        let held = platform.let_go_of_device(Duration::ZERO).unwrap_err();
        let taken = format!("by 1 handles beyond the platform's (1 at {}:", file!());
        assert!(held.contains(&taken), "{held}");
        drop(left);
        assert_eq!(platform.let_go_of_device(Duration::from_secs(10)), Ok(()));
    }

    /// The let-go's wait for the teardown is rt's own (`Instance::wait_until_devices_torn_down`),
    /// bounded, on the GPU the test holds: where a plain handle of rt's device, which the
    /// platform does not count, outlives the platform's, rt tears the device down on the thread
    /// that drops it last. A let-go whose bound that handle outlives answers `Err`, the device's
    /// teardown not ended, and keeps it among the devices the exit's quiesce finds live until the
    /// handle goes; one whose bound it does not outlive answers `Ok` once that thread's teardown
    /// ended, rt's gauges of the device at zero. The next ask after each makes a new device.
    ///
    /// The test ends rt's threads before the let-go, whose own quiesce then answers at once: how
    /// long they take to end on a loaded host is not what the bound is for here. The handle that
    /// outlives the bound goes once the let-go answered.
    #[test]
    fn on_vulkan_the_let_go_waits_for_a_teardown_on_another_thread_within_its_bound() {
        const HELD: Duration = Duration::from_secs(1);
        let platform = RtPlatform::new();
        let clock = OsClock::new();
        let live = || {
            (platform.unended.lock().iter())
                .filter(|unended| !unended.ended())
                .count()
        };
        for (bound, ends) in [
            (Duration::from_millis(200), false),
            (Duration::from_secs(10), true),
        ] {
            let device = (platform.system_default_device()).expect("an rt device on the GPU");
            let counters = device.rt().counters();
            let plain = device.rt().clone();
            assert!(
                plain.quiesce(Duration::from_secs(10)),
                "rt's threads ran on past 10 s"
            );
            drop(device);
            std::thread::scope(|scope| {
                let (answered, answer) = std::sync::mpsc::channel::<()>();
                let start = clock.now_mono();
                let holder = scope.spawn(move || {
                    if ends {
                        std::thread::sleep(HELD);
                    } else {
                        // Ends as the sender goes too, where an assertion below fails.
                        let _ = answer.recv();
                    }
                    drop(plain);
                });
                let let_go = platform.let_go_of_device(bound);
                let took = clock.now_mono().saturating_duration_since(start);
                if ends {
                    assert_eq!(let_go, Ok(()), "the {bound:?} let-go");
                    assert!(
                        took >= HELD,
                        "the let-go took {took:?}, the handle held {HELD:?}"
                    );
                    assert_eq!(counters.gauges(), rt::Gauges::default());
                    assert_eq!(live(), 0);
                } else {
                    assert!(
                        let_go
                            .as_ref()
                            .is_err_and(|held| held.contains("its teardown not ended")),
                        "the {bound:?} let-go: {let_go:?}"
                    );
                    assert_eq!(live(), 1, "the device the let-go did not see torn down");
                }
                drop(answered);
                holder.join().expect("the holder's drop");
            });
            assert_eq!(counters.gauges(), rt::Gauges::default());
            assert_eq!(live(), 0, "the device torn down on the holder's thread");
        }
    }

    /// An ask for the device after its let-go makes a new device, which nothing lets go of: the
    /// exit's quiesce then answers false, as while any device lives, and the host ends with
    /// `_exit`, the device live. A host thread that asks after the release of the last graphics
    /// device let go of the device (reims-vgpu's display window at its next frame,
    /// or a graphics device's start) leaves the process so. In a child
    /// process, on the GPU the test holds, since the quiesce closes the exit gate; it ends with
    /// `_exit`, with status 0.
    #[test]
    fn on_vulkan_an_ask_after_the_let_go_makes_a_device_the_exit_s_quiesce_finds_live() {
        const TEST: &str = "rt_platform::tests::\
            on_vulkan_an_ask_after_the_let_go_makes_a_device_the_exit_s_quiesce_finds_live";
        unsafe extern "C" {
            /// The C library's `_exit`, as the quiesce's test declares it.
            safe fn _exit(status: i32) -> !;
        }
        let say = |line: &str| eprintln!("{line}");
        if std::env::var("RVG_QUIESCE_CHILD").as_deref() == Ok(TEST) {
            let platform = RtPlatform::new();
            let device = (platform.system_default_device()).expect("an rt device on the GPU");
            let first = device.rt().counters();
            drop(device);
            let let_go = platform.let_go_of_device(Duration::from_secs(5));
            say(&format!("let-go answered {let_go:?}"));
            let asked = std::thread::scope(|scope| {
                (scope
                    .spawn(|| platform.system_default_device().is_some())
                    .join())
                .expect("the ask's thread")
            });
            say(&format!("the ask after it made a device {asked}"));
            say(&format!(
                "the first torn down {}",
                first.gauges() == rt::Gauges::default()
            ));
            let quiesced = platform.quiesce(Duration::from_secs(5));
            say(&format!("the exit's quiesce answered {quiesced}"));
            _exit(0)
        }
        let (status, stderr) = run_child(TEST);
        assert_eq!(status, Some(0), "{stderr}");
        for line in [
            "let-go answered Ok(())",
            "the ask after it made a device true",
            "the first torn down true",
            "the exit's quiesce answered false",
        ] {
            assert!(stderr.contains(line), "no {line:?}: {stderr}");
        }
    }

    /// An exit's quiesce beside a let-go on another thread, which took the device and still
    /// waits for its teardown, answers false: the device lives, though the platform's slot no
    /// longer has it, so the host ends with `_exit` rather than racing the teardown. In a child
    /// process, on the GPU the test holds, since the quiesce closes the exit gate; a plain handle
    /// of rt's device, which the platform does not count, keeps the let-go waiting.
    #[test]
    fn on_vulkan_the_exit_s_quiesce_answers_false_beside_a_let_go_in_progress() {
        const TEST: &str = "rt_platform::tests::\
            on_vulkan_the_exit_s_quiesce_answers_false_beside_a_let_go_in_progress";
        unsafe extern "C" {
            /// The C library's `_exit`, as the quiesce's test declares it.
            safe fn _exit(status: i32) -> !;
        }
        let say = |line: &str| eprintln!("{line}");
        if std::env::var("RVG_QUIESCE_CHILD").as_deref() == Ok(TEST) {
            let platform = RtPlatform::new();
            let device = (platform.system_default_device()).expect("an rt device on the GPU");
            let plain = device.rt().clone();
            drop(device);
            std::thread::scope(|scope| {
                let let_go = scope.spawn(|| platform.let_go_of_device(Duration::from_secs(60)));
                while platform.device.lock().is_some() {
                    std::thread::sleep(POLL);
                }
                let quiesced = platform.quiesce(Duration::from_secs(5));
                say(&format!("the let-go in progress {}", !let_go.is_finished()));
                say(&format!("the exit's quiesce answered {quiesced}"));
                drop(plain);
                let let_go = let_go.join().expect("the let-go's thread");
                say(&format!("let-go answered {let_go:?}"));
                let left = platform.letting_go.load(Ordering::SeqCst);
                say(&format!("let-gos in progress after it {left}"));
            });
            _exit(0)
        }
        let (status, stderr) = run_child(TEST);
        assert_eq!(status, Some(0), "{stderr}");
        for line in [
            "the let-go in progress true",
            "the exit's quiesce answered false",
            "let-go answered Ok(())",
            "let-gos in progress after it 0",
        ] {
            assert!(stderr.contains(line), "no {line:?}: {stderr}");
        }
    }

    /// A platform dropped while a shared event's notification, running on rt's thread, still
    /// holds a handle of its device returns once rt tore the device down: rt's gauges of it read
    /// zero right after the drop. Without the let-go of the platform's drop, the notification's
    /// handle is the device's last, and rt tears the device down on its reaper after the drop
    /// returned.
    #[test]
    fn on_vulkan_a_platform_dropped_while_a_listener_holds_a_handle_waits_for_the_teardown() {
        use std::sync::mpsc;

        use crate::core::platform::device::GpuDevice as _;
        use crate::core::platform::event::{Notification, SharedEvent as _};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let counters = device.rt().counters();
        let event = device.new_shared_event().expect("a shared event");
        let listener = platform.new_shared_event_listener();
        let (running, runs) = mpsc::channel::<()>();
        let held = event.clone_ref();
        let notification: Notification = Box::new(move || {
            let _ = running.send(());
            std::thread::sleep(Duration::from_millis(300));
            drop(held);
        });
        event.notify_listener(&listener, 1, notification);
        event.set_signaled_value(1);
        (runs.recv_timeout(Duration::from_secs(10))).expect("the notification runs");
        drop((event, listener, device));
        drop(platform);
        assert_eq!(counters.gauges(), rt::Gauges::default());
    }

    /// A texture descriptor reads back what it was made of, as Metal's does; each made one is an object
    /// of its own.
    #[test]
    fn a_texture_descriptor_reads_back_its_values() {
        type D = RtObj<TextureFields>;
        let platform = RtPlatform::new();
        let d: D = platform.texture_descriptor(&TextureDesc {
            pixel_format: 80,
            texture_type: 3,
            resource_options: Some(0x20),
            ..TextureDesc::default()
        });
        assert_eq!(TextureDescriptor::<RtPlatform>::pixel_format(&d), 80);
        assert_eq!(TextureDescriptor::<RtPlatform>::texture_type(&d), 3);
        assert_eq!(TextureDescriptor::<RtPlatform>::storage_mode(&d), 2);
        assert_eq!(d.clone_ref().id(), d.id());
        let other: D = platform.texture_descriptor(&TextureDesc::default());
        assert_ne!(other.id(), d.id());
    }
}
