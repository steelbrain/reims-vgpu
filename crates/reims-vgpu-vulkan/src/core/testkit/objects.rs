//! Fake: `FakeObj` handles and their small models (architecture 13.2).
//!
//! Every fake platform handle is an [`Fk<K>`]: a counted reference to one shared [`FakeObj`],
//! typed by a [`Kind`] marker so that `FakePlatform`'s associated types stay distinct (a
//! texture cannot be passed where a buffer is expected, as with the real platform). A handle is
//! not `Clone` (D6): `clone_ref()` adds a reference and `Drop` removes one, and the live count is
//! the object's retain count as far as core can observe it ([`Fk::retain_count`]).
//!
//! The shared [`World`] holds what one fake "process" has: the call log, the script, the virtual
//! clock, the address space, the GPU VA allocator, resource-index spaces, and the list of
//! committed command buffers a test completes.
//!
//! Models (deliberately small, and **not** measured Metal behaviour unless a comment says so):
//! - buffers are real memory (or alias a caller's pointer for no-copy buffers);
//! - GPU VAs come from a bump allocator starting at `0x10000090000` (the first buffer VA the
//!   suite's `textures_placement_written` records);
//! - resource indices are the smallest free index from 1 in a space, honouring forced indices
//!   and reservations, freed when the object dies (Metal reuses a released texture's index);
//! - `setPurgeableState:` returns the previous state;
//! - ICB commands are per-index child objects recording what their commands set;
//! - shared events wait on the virtual clock;
//! - command buffers complete only when a test calls [`World::complete`] (or auto-complete), and
//!   the world holds a committed buffer until then, as Metal does;
//! - each kind keeps a typed model of what its setters set and its getters answer, and a test
//!   changes what a getter answers through the model's setters (on the object, or with
//!   [`World::on_new`] for an object core makes).

use std::any::{Any, TypeId};
use std::borrow::BorrowMut;
use std::cell::Cell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use crate::core::platform::values::{BufferDeallocator, PagesInPlace, PagesPlane};
use crate::core::sync::{Condvar, Mutex, MutexGuard};

use super::calllog::{Arg, CallLog, Event, ReleaseContext};
use super::clock::VirtualClock;
use super::guest_ram::{PAGE_SIZE, RawRegion};
use super::impls::descriptor::{PassModel, TextureDescriptorModel};
use super::impls::device::DeviceModel;
use super::impls::encoders::EncoderModel;
use super::impls::function_table::FunctionTableModel;
use super::impls::icb::{IcbCommandModel, IcbModel};
use super::impls::rate_map::{RateMapDescriptorModel, RateMapModel};
use super::impls::resource::PipelineModel;
use super::script::{HeldCall, Script, Step};
use super::stages::FakeStages;
use super::vm::FakeVm;
use crate::core::host::HostPtr;
use crate::core::num;
use crate::core::platform::command::{
    CompletedHandler, CompletedInfo, ScheduledHandler, WorkNames,
};
use crate::core::platform::device::NoCopyDeallocator;
use crate::core::platform::event::Notification;
use crate::core::platform::made_again::ImportCapture;
use crate::core::platform::os::{Clock, Deadline};
use crate::core::platform::types::{CommandBufferStatus, MtlSize, NsErrorText, Swizzle};
use crate::core::platform::{Handle, ObjId, made_again};

/// A handle kind: the Objective-C class the fake stands in for.
pub trait Kind: Send + Sync + 'static {
    /// The class name the call log records.
    const CLASS: &'static str;
}

/// The kind markers, one per associated type of `Platform`.
pub mod kind {
    use super::Kind;

    macro_rules! kinds {
        ($($name:ident => $class:literal),* $(,)?) => {
            $(
                #[doc = concat!("`", $class, "`.")]
                #[derive(Debug)]
                pub struct $name;
                impl Kind for $name {
                    const CLASS: &'static str = $class;
                }
            )*
        };
    }

    kinds! {
        Device => "MTLDevice",
        CommandQueue => "MTLCommandQueue",
        CommandBuffer => "MTLCommandBuffer",
        BlitEncoder => "MTLBlitCommandEncoder",
        ComputeEncoder => "MTLComputeCommandEncoder",
        RenderEncoder => "MTLRenderCommandEncoder",
        Buffer => "MTLBuffer",
        Texture => "MTLTexture",
        Heap => "MTLHeap",
        SamplerState => "MTLSamplerState",
        DepthStencilState => "MTLDepthStencilState",
        Fence => "MTLFence",
        Event => "MTLEvent",
        SharedEvent => "MTLSharedEvent",
        SharedEventListener => "MTLSharedEventListener",
        SharedTextureHandle => "MTLSharedTextureHandle",
        Library => "MTLLibrary",
        Function => "MTLFunction",
        ComputePipeline => "MTLComputePipelineState",
        FunctionHandle => "MTLFunctionHandle",
        VisibleFunctionTable => "MTLVisibleFunctionTable",
        DynamicLibrary => "MTLDynamicLibrary",
        RenderPipeline => "MTLRenderPipelineState",
        RateMap => "MTLRasterizationRateMap",
        Icb => "MTLIndirectCommandBuffer",
        IndirectRenderCommand => "MTLIndirectRenderCommand",
        IndirectComputeCommand => "MTLIndirectComputeCommand",
        TextureDescriptor => "MTLTextureDescriptor",
        RenderPassDescriptor => "MTLRenderPassDescriptor",
        RateMapDescriptor => "MTLRasterizationRateMapDescriptor",
        RateMapLayerDescriptor => "MTLRasterizationRateLayerDescriptor",
    }
}

/// A resource-index space: the reservation type the platform is given. Textures, samplers and
/// ICBs are the product's reservation types 0, 1 and 5; the other spaces are the fake's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Space(pub u64);

impl Space {
    /// Textures (reservation type 0).
    pub const TEXTURE: Space = Space(0);
    /// Sampler states (reservation type 1).
    pub const SAMPLER: Space = Space(1);
    /// Render pipeline states (the fake's space).
    pub const RENDER_PIPELINE: Space = Space(2);
    /// Compute pipeline states (the fake's space).
    pub const COMPUTE_PIPELINE: Space = Space(3);
    /// Depth-stencil states (the fake's space).
    pub const DEPTH_STENCIL: Space = Space(4);
    /// Indirect command buffers (reservation type 5).
    pub const ICB: Space = Space(5);
}

/// The first GPU VA the fake hands out: the first buffer VA the suite's
/// `textures_placement_written` records.
pub const GPU_VA_BASE: u64 = 0x100_0009_0000;

/// The largest allocation the fake backs with real memory; a larger shared buffer is nil.
pub const FAKE_MAX_BYTES: u64 = 1 << 30;

/// `MTLPurgeableStateKeepCurrent`.
pub const PURGEABLE_KEEP_CURRENT: u64 = 1;
/// `MTLPurgeableStateNonVolatile`, every resource's initial state.
pub const PURGEABLE_NON_VOLATILE: u64 = 2;

/// Where [`World::complete`] runs a command buffer's completed handlers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompleteOn {
    /// On the calling thread, as a foreign thread would run them: owning no queue
    /// (`rt::BlockEnv::foreign`), with no handler live and no holder
    /// ([`Hold::NONE`](crate::core::rt::Hold::NONE)), as every completion handler runs, so a raise in a
    /// handler dies as it does on Metal's completion thread. The calling thread's locks stay held,
    /// though, which Metal's thread never holds: use it only where the caller holds no core lock (a
    /// test thread, or `commit` under auto-complete from code that holds none); otherwise use
    /// `Thread`.
    Caller,
    /// On a fresh thread (Metal's completion thread), joined before returning.
    Thread,
    /// On a fresh thread, not joined.
    Detached,
}

/// The common part of a resource or state object.
#[derive(Debug, Default)]
pub struct ResourceCommon {
    /// `setPurgeableState:`'s current state.
    pub purgeable: u64,
    /// The object's resource index, freed with the object.
    pub index: Option<IndexGuard>,
    /// `uniqueIdentifier`.
    pub unique_id: u64,
    /// `gpuResourceID` (its `_impl`).
    pub gpu_resource_id: u64,
    /// `setLabel:`.
    pub label: Option<String>,
}

/// A buffer's model.
#[derive(Default)]
pub struct BufferModel {
    /// Memory the fake owns (none for no-copy or private buffers).
    pub mem: Option<Arc<RawRegion>>,
    /// `contents`.
    pub contents: HostPtr,
    /// `length`.
    pub length: u64,
    /// `resourceOptions`.
    pub options: u64,
    /// `gpuAddress`.
    pub gpu_address: u64,
    /// The heap it was placed in.
    pub heap: Option<AnyHandle>,
    /// A no-copy buffer's deallocator, run when the buffer dies.
    pub deallocator: Option<NoCopyDeallocator>,
    /// A descriptor-made buffer's deallocator `(contents, length)`, run when the buffer dies.
    pub desc_deallocator: Option<DescDeallocator>,
    /// A deferred buffer's ([`GpuDevice::new_deferred_buffer_of_length`]): whether its memory was
    /// made ([`Buffer::make_memory`]); `None` for any other buffer.
    ///
    /// [`GpuDevice::new_deferred_buffer_of_length`]: crate::core::platform::device::GpuDevice::new_deferred_buffer_of_length
    /// [`Buffer::make_memory`]: crate::core::platform::resource::Buffer::make_memory
    pub deferred: Option<bool>,
    /// Whether a test had the GPU write its copy of a `Managed` buffer ([`Buffer::gpu_wrote`]).
    ///
    /// [`Buffer::gpu_wrote`]: crate::core::platform::resource::Buffer::gpu_wrote
    pub gpu_wrote: bool,
    /// Common resource state.
    pub common: ResourceCommon,
}

impl std::fmt::Debug for BufferModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BufferModel")
            .field("contents", &self.contents)
            .field("length", &self.length)
            .field("options", &self.options)
            .field("gpu_address", &self.gpu_address)
            .finish_non_exhaustive()
    }
}

/// A texture descriptor's values (Metal's defaults where nothing was set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TexDesc {
    /// `textureType` (default `MTLTextureType2D`).
    pub texture_type: u64,
    /// `pixelFormat` (default `MTLPixelFormatRGBA8Unorm`).
    pub pixel_format: u64,
    /// `width`.
    pub width: u64,
    /// `height`.
    pub height: u64,
    /// `depth`.
    pub depth: u64,
    /// `mipmapLevelCount`.
    pub mipmap_level_count: u64,
    /// `sampleCount`.
    pub sample_count: u64,
    /// `arrayLength`.
    pub array_length: u64,
    /// `resourceOptions` (storage mode in bits 4-7).
    pub resource_options: u64,
    /// `usage` (default `MTLTextureUsageShaderRead`).
    pub usage: u64,
    /// `swizzle` (default identity).
    pub swizzle: Swizzle,
    /// `rotation` (SPI).
    pub rotation: u64,
    /// `protectionOptions` (SPI).
    pub protection_options: u64,
    /// `resourceIndex` (SPI), if set.
    pub resource_index: Option<u64>,
    /// `forceResourceIndex` (SPI).
    pub force_resource_index: bool,
    /// `framebufferOnly` (SPI).
    pub framebuffer_only: bool,
    /// `isDrawable` (SPI).
    pub is_drawable: bool,
    /// `writeSwizzleEnabled` (SPI).
    pub write_swizzle_enabled: bool,
    /// `allowGPUOptimizedContents`.
    pub allow_gpu_optimized_contents: bool,
}

impl Default for TexDesc {
    fn default() -> Self {
        TexDesc {
            texture_type: 2,
            pixel_format: 70,
            width: 1,
            height: 1,
            depth: 1,
            mipmap_level_count: 1,
            sample_count: 1,
            array_length: 1,
            resource_options: 0,
            usage: 1,
            swizzle: Swizzle {
                red: 2,
                green: 3,
                blue: 4,
                alpha: 5,
            },
            rotation: 0,
            protection_options: 0,
            resource_index: None,
            force_resource_index: false,
            framebuffer_only: false,
            is_drawable: false,
            write_swizzle_enabled: false,
            allow_gpu_optimized_contents: true,
        }
    }
}

impl TexDesc {
    /// `storageMode`: bits 4-7 of the resource options.
    pub fn storage_mode(&self) -> u64 {
        self.resource_options.wrapping_shr(4) & 0xf
    }
}

/// A texture's model.
#[derive(Debug, Default)]
pub struct TextureModel {
    /// The descriptor it was made with (a view's changed fields applied).
    pub desc: TexDesc,
    /// The texture or buffer it is a view of (retained, as Metal's views retain their parent).
    pub parent: Option<AnyHandle>,
    /// The texture a retarget made its views views of (`Texture::retarget_views`), where one did:
    /// a view made of it since is a view of that one, or of the texture a retarget of that one
    /// names in turn; and it is retargeted no more.
    pub onto: Option<ObjId>,
    /// Made shareable (`newSharedTexture…`).
    pub shareable: bool,
    /// Where its memory lies that other resources may share, a texture placed in a heap's or in
    /// place over a buffer's; `None` for any other texture, a view among them.
    pub lies: Option<TextureLies>,
    /// Its texels' bytes, as a test or an import gave them; `None` where it holds nothing.
    pub texels: Option<Vec<u8>>,
    /// Its contents are refused, as the platform's runtime refuses those it has no way to take.
    pub contents_refused: bool,
    /// Common resource state.
    pub common: ResourceCommon,
}

/// Where a texture's memory lies that other resources may share ([`TextureModel::lies`]), as
/// the Vulkan platform's runtime keeps it (its `TextureObject::bound`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureLies {
    /// Placed in its heap, its `parent`, at `offset` (`newTextureWithDescriptor:offset:`).
    InHeap {
        /// The texture's offset in the heap.
        offset: u64,
    },
    /// In place over its buffer, its `parent`, from `offset`, rows `bytes_per_row` apart
    /// (`newTextureWithDescriptor:offset:bytesPerRow:` and its tiled form).
    OverBuffer {
        /// The texture's first byte in the buffer.
        offset: u64,
        /// Its rows' pitch.
        bytes_per_row: u64,
    },
}

/// A heap's model.
#[derive(Default)]
pub struct HeapModel {
    /// `size`.
    pub size: u64,
    /// `type` (`MTLHeapType`): a placement heap (1) places a resource at the offset its make
    /// names; an automatic one (0) places none there.
    pub heap_type: i64,
    /// `resourceOptions`.
    pub options: u64,
    /// `gpuAddress`.
    pub gpu_address: u64,
    /// Memory the fake owns for a CPU-visible heap.
    pub mem: Option<Arc<RawRegion>>,
    /// Whether it lies over the caller's memory.
    pub over_host_memory: bool,
    /// A heap over host memory's deallocator, run when the heap dies.
    pub deallocator: Option<NoCopyDeallocator>,
    /// Common resource state.
    pub common: ResourceCommon,
}

impl std::fmt::Debug for HeapModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeapModel")
            .field("size", &self.size)
            .field("heap_type", &self.heap_type)
            .field("options", &self.options)
            .field("gpu_address", &self.gpu_address)
            .field("mem", &self.mem)
            .field("over_host_memory", &self.over_host_memory)
            .field("deallocator", &self.deallocator.is_some())
            .field("common", &self.common)
            .finish()
    }
}

/// A command buffer's model.
#[derive(Default)]
pub struct CommandBufferModel {
    /// `status`.
    pub status: CommandBufferStatus,
    /// `error`.
    pub error: Option<NsErrorText>,
    /// The completed handlers, in the order added.
    pub handlers: Vec<CompletedHandler>,
    /// The completion-seen handlers, in the order added: run before the completed handlers.
    pub seen: Vec<CompletedHandler>,
    /// The scheduled handlers, in the order added: run at commit, on the committing thread.
    pub scheduled: Vec<ScheduledHandler>,
    /// The submission handlers, in the order added: run at commit, on the committing thread,
    /// before the scheduled handlers.
    pub submission: Vec<ScheduledHandler>,
    /// `encodeSignalEvent:value:`s, applied at completion.
    pub signal_on_complete: Vec<(AnyHandle, u64)>,
    /// The dispatches of its compute encoders that a stand-in runs at its completion, in the
    /// order recorded ([`super::stand_in`]).
    pub(crate) stand_ins: Vec<super::stand_in::Pending>,
    /// `encodeSignalEventScheduled:value:`s, applied at commit.
    pub signal_on_schedule: Vec<(AnyHandle, u64)>,
    /// The detail of the death the platform's read of the buffer dies with as each completed
    /// handler runs ([`World::complete_dying_read`]); `None` for a read that finds what the model
    /// holds.
    pub read_dies: Option<String>,
    /// `GPUStartTime` and `GPUEndTime` in nanoseconds, which its completed handlers learn
    /// ([`World::set_gpu_times`]); `None`, the default, for none.
    pub gpu_times_ns: Option<(u64, u64)>,
    /// Marked to join the next command buffer's completion
    /// (`CommandBuffer::set_completion_joins_next`), as it was last set; read by
    /// [`World::joins_next`]. The fake completes it as told all the same.
    pub joins_next: bool,
    /// The guest's names for its work (`CommandBuffer::names_work`), as its caller named them or
    /// the command buffer it was cut from held them; read by [`World::work_names`].
    pub work_names: Option<Arc<WorkNames>>,
    /// The error a command of it failed it with, the first kept: a dispatch its stage's fill
    /// skipped, as the rt platform fails its command buffer with `Internal` (1). A completion
    /// with no error of its own ends with this one, its status an error ([`complete_obj`]).
    pub failed: Option<NsErrorText>,
    /// The encoder it made last: one of its encoders is open while that one lives and has not
    /// ended, and the Vulkan platform then refuses its next encoder, signal and wait
    /// (`impls::command`).
    pub encoder: Option<Weak<FakeObj>>,
    /// Its place among those its queue holds ([`QueueRoom`]), given back as it completes or, never
    /// committed, as it goes; `None` for one no queue made (a split's, a part's).
    pub place: Option<QueuePlace>,
}

/// How many command buffers made and not completed a queue holds, and holds at most
/// (`maxCommandBufferCount`), as Metal's queue and the Vulkan platform's runtime count them.
#[derive(Debug)]
pub struct QueueRoom {
    most: u32,
    held: Mutex<u32>,
    freed: Condvar,
}

/// The longest a queue's `commandBuffer` waits for a place, in real time, before the test fails:
/// Metal's waits for good, and a test whose code waits for a place only it can give back would
/// hang.
const PLACE_WAIT_MOST: std::time::Duration = std::time::Duration::from_secs(5);

impl QueueRoom {
    /// A queue's room for `most` command buffers.
    pub(crate) fn new(most: u32) -> Arc<QueueRoom> {
        Arc::new(QueueRoom {
            most,
            held: Mutex::new(0),
            freed: Condvar::new(),
        })
    }

    /// A place, waited for while the queue holds its most, as `commandBuffer` waits. Where none is
    /// given back in time ([`PLACE_WAIT_MOST`]) the test's process ends, with a line that says so:
    /// a panic would unwind through the locks the caller holds, and what it drops may take one of
    /// them again.
    pub(crate) fn place(self: &Arc<QueueRoom>) -> QueuePlace {
        let mut held = self.held.lock();
        while *held >= self.most {
            let timed_out = self.freed.wait_for(&mut held, PLACE_WAIT_MOST).timed_out();
            if timed_out && *held >= self.most {
                eprintln!(
                    "commandBuffer waited {PLACE_WAIT_MOST:?} while its queue holds {held} made \
                     and not completed, its most"
                );
                // Not `raise::death::fatal`, which unwinds where a test captures deaths or in a
                // refusal scope.
                #[allow(clippy::disallowed_methods)] // the test process's own end
                std::process::abort();
            }
        }
        *held += 1;
        QueuePlace(Arc::clone(self))
    }
}

/// A command buffer's place in its queue's [`QueueRoom`], given back as it is dropped.
#[derive(Debug)]
pub struct QueuePlace(Arc<QueueRoom>);

impl Drop for QueuePlace {
    fn drop(&mut self) {
        *self.0.held.lock() -= 1;
        self.0.freed.notify_one();
    }
}

impl std::fmt::Debug for CommandBufferModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommandBufferModel")
            .field("status", &self.status)
            .field("error", &self.error)
            .field("handlers", &self.handlers.len())
            .field("seen", &self.seen.len())
            .field("scheduled", &self.scheduled.len())
            .field("submission", &self.submission.len())
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

/// A rasterization-rate layer: its sample count and sample storage.
#[derive(Debug, Default)]
pub struct LayerModel {
    /// `sampleCount`.
    pub sample_count: MtlSize,
    /// `horizontalSampleStorage`: `sample_count.width` floats of `storage` when made.
    pub horizontal: HostPtr,
    /// `verticalSampleStorage`: `sample_count.height` floats of `storage` when made.
    pub vertical: HostPtr,
    /// The float storage the fake made for it.
    pub storage: Vec<Arc<RawRegion>>,
}

/// What an object's model holds.
#[derive(Debug, Default)]
pub enum Model {
    /// Nothing (fences).
    #[default]
    None,
    /// A command queue: the command buffers it holds.
    Queue(Arc<QueueRoom>),
    /// A buffer.
    Buffer(BufferModel),
    /// A texture.
    Texture(TextureModel),
    /// A heap.
    Heap(HeapModel),
    /// A command buffer.
    CommandBuffer(CommandBufferModel),
    /// A compute encoder: the command buffer that made it, and what its commands' refusals read
    /// (`impls::encoders`).
    ComputeEncoder(EncoderModel),
    /// A render encoder: as a compute encoder's.
    RenderEncoder(EncoderModel),
    /// A blit encoder: the command buffer that made it, and whether it ended (`impls::command`).
    BlitEncoder(EncoderModel),
    /// An `MTLEvent` or `MTLSharedEvent`: its signalled value.
    Event {
        /// The signalled value.
        value: u64,
    },
    /// A sampler or depth-stencil state: its common state.
    State(ResourceCommon),
    /// A compute or render pipeline state.
    Pipeline(PipelineModel),
    /// A rasterization rate map.
    RateMap(RateMapModel),
    /// A visible function table.
    FunctionTable(FunctionTableModel),
    /// An indirect command buffer.
    Icb(IcbModel),
    /// An ICB's render or compute command.
    IcbCommand(Box<IcbCommandModel>),
    /// A rasterization-rate layer.
    Layer(LayerModel),
    /// A function's name, or a library's function names.
    Names(Vec<String>),
    /// A library made from bytes: its function names, and the bytes.
    Library {
        /// Its function names, the world's as it was made.
        names: Vec<String>,
        /// The bytes it was made from.
        bytes: Arc<[u8]>,
    },
    /// A handle object's target (shared event handle, shared texture handle).
    Target(AnyHandle),
    /// A device's capabilities.
    Device(DeviceModel),
    /// A texture descriptor.
    TextureDescriptor(TextureDescriptorModel),
    /// A render pass descriptor and its attachments.
    Pass(Box<PassModel>),
    /// A rasterization rate map descriptor.
    RateMapDescriptor(RateMapDescriptorModel),
}

/// A kind's typed model, as a [`Model`] holds it ([`Fk::with_model`], [`Fk::with_model_mut`]).
pub trait ModelOf: Default {
    /// The model `m` holds, if it is one of these.
    fn of(m: &mut Model) -> Option<&mut Self>;
    /// `self` as a [`Model`].
    fn into_model(self) -> Model;
}

/// Implements [`ModelOf`] for each model, held by its variant as is or boxed.
macro_rules! model_of {
    ($($ty:ty => $variant:ident),* $(,)?) => {
        $(
            impl ModelOf for $ty {
                fn of(m: &mut Model) -> Option<&mut Self> {
                    match m {
                        Model::$variant(x) => Some(BorrowMut::<$ty>::borrow_mut(x)),
                        _ => None,
                    }
                }
                fn into_model(self) -> Model {
                    Model::$variant(self.into())
                }
            }
        )*
    };
}

model_of! {
    TextureModel => Texture,
    PipelineModel => Pipeline,
    RateMapModel => RateMap,
    FunctionTableModel => FunctionTable,
    IcbModel => Icb,
    IcbCommandModel => IcbCommand,
    LayerModel => Layer,
    DeviceModel => Device,
    TextureDescriptorModel => TextureDescriptor,
    PassModel => Pass,
    RateMapDescriptorModel => RateMapDescriptor,
}

/// A buffer descriptor's deallocator block `(contents, length)`.
pub struct DescDeallocator(pub Box<dyn FnOnce(HostPtr, u64) + Send>);

impl std::fmt::Debug for DescDeallocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DescDeallocator(..)")
    }
}

/// An object's mutable state.
#[derive(Debug, Default)]
pub struct State {
    /// Child objects (an ICB's commands, a rate-map descriptor's layers), keyed by name and
    /// index.
    pub children: Vec<(&'static str, u64, AnyHandle)>,
    /// The device that made it (its `device` property).
    pub device: Option<AnyHandle>,
    /// The kind-specific model.
    pub model: Model,
}

impl State {
    /// The common resource state, for kinds that have one.
    pub fn common(&mut self) -> Option<&mut ResourceCommon> {
        match &mut self.model {
            Model::Buffer(b) => Some(&mut b.common),
            Model::Texture(t) => Some(&mut t.common),
            Model::Heap(h) => Some(&mut h.common),
            Model::State(c) => Some(c),
            Model::Pipeline(p) => Some(&mut p.common),
            Model::RateMap(r) => Some(&mut r.common),
            Model::FunctionTable(t) => Some(&mut t.common),
            Model::Icb(i) => Some(&mut i.common),
            _ => None,
        }
    }

    /// The common resource state, read-only.
    pub fn common_ref(&self) -> Option<&ResourceCommon> {
        match &self.model {
            Model::Buffer(b) => Some(&b.common),
            Model::Texture(t) => Some(&t.common),
            Model::Heap(h) => Some(&h.common),
            Model::State(c) => Some(c),
            Model::Pipeline(p) => Some(&p.common),
            Model::RateMap(r) => Some(&r.common),
            Model::FunctionTable(t) => Some(&t.common),
            Model::Icb(i) => Some(&i.common),
            _ => None,
        }
    }
}

/// One fake object: identity, class, shared world, live handle count, state.
pub struct FakeObj {
    id: ObjId,
    class: &'static str,
    world: Arc<World>,
    handles: AtomicI64,
    state: Mutex<State>,
    cv: Condvar,
}

impl std::fmt::Debug for FakeObj {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FakeObj")
            .field("id", &self.id)
            .field("class", &self.class)
            .field("handles", &self.handles.load(Ordering::SeqCst))
            .finish_non_exhaustive()
    }
}

impl FakeObj {
    /// The identity.
    pub fn id(&self) -> ObjId {
        self.id
    }

    /// The class name.
    pub fn class(&self) -> &'static str {
        self.class
    }

    /// The world it lives in.
    pub fn world(&self) -> &Arc<World> {
        &self.world
    }

    /// Locks the state.
    pub fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock()
    }

    /// The object's condition variable (command buffer and event waits).
    pub fn cv(&self) -> &Condvar {
        &self.cv
    }

    /// The live handle count.
    pub fn handle_count(&self) -> i64 {
        self.handles.load(Ordering::SeqCst)
    }
}

impl Drop for FakeObj {
    fn drop(&mut self) {
        if self.world.log.recording_events() {
            self.world.log.event(Event::Released {
                obj: self.id,
                class: self.class,
                context: ReleaseContext::here(),
            });
        }
        // A buffer's deallocator runs when Metal destroys the buffer, and so does a heap's over
        // host memory, unless the world runs them late.
        let model = std::mem::take(&mut self.state.get_mut().model);
        match model {
            Model::Buffer(mut b) => {
                if let Some(d) = b.deallocator.take() {
                    self.world.deallocate(d);
                }
                if let Some(d) = b.desc_deallocator.take() {
                    let (contents, length) = (b.contents, b.length);
                    self.world
                        .deallocate(Box::new(move || (d.0)(contents, length)));
                }
            }
            Model::Heap(mut h) => {
                if let Some(d) = h.deallocator.take() {
                    self.world.deallocate(d);
                }
            }
            _ => {}
        }
    }
}

thread_local! {
    /// How many deallocators this thread runs inside each other ([`run_deallocator`]).
    static DEALLOCATING: Cell<usize> = const { Cell::new(0) };
}

/// Runs `deallocator`, counted as running on its thread while it does ([`DEALLOCATING`]), so a
/// handle it lets go of is noted ([`World::handles_dropped_in_deallocators`]): the Vulkan
/// platform runs a no-copy buffer's or heap's deallocator from rt's release of its import of the
/// bytes, which makes no call into rt and drops no handle of rt's (metal2vulkan-runtime's
/// `import.rs`), so what a deallocator holds of the platform's goes elsewhere.
fn run_deallocator(deallocator: NoCopyDeallocator) {
    struct Running;
    impl Drop for Running {
        fn drop(&mut self) {
            DEALLOCATING.set(DEALLOCATING.get() - 1);
        }
    }
    DEALLOCATING.set(DEALLOCATING.get() + 1);
    let _running = Running;
    deallocator();
}

/// A watch on a deallocator handed to a no-copy make, for a test of what a refused make lets go
/// of (core's `NoCopyDeallocator`): whether the deallocator ran, and on which thread what it
/// holds was dropped.
#[derive(Debug, Default)]
pub struct DeallocatorWatch {
    ran: AtomicBool,
    dropped_on: Mutex<Option<std::thread::ThreadId>>,
}

/// What a watched deallocator holds: it notes the thread it is dropped on.
struct Watched(Arc<DeallocatorWatch>);

impl Drop for Watched {
    fn drop(&mut self) {
        *self.0.dropped_on.lock() = Some(std::thread::current().id());
    }
}

impl DeallocatorWatch {
    /// A watch of no deallocator yet.
    pub fn new() -> Arc<DeallocatorWatch> {
        Arc::default()
    }

    /// A deallocator the watch watches: it holds the watch's capture, and notes its run.
    pub fn deallocator(self: &Arc<Self>) -> NoCopyDeallocator {
        let watched = Watched(Arc::clone(self));
        Box::new(move || watched.0.ran.store(true, Ordering::SeqCst))
    }

    /// [`Self::deallocator`] as a buffer descriptor's, which takes the bytes and the length.
    pub fn buffer_deallocator(self: &Arc<Self>) -> BufferDeallocator {
        let watched = Watched(Arc::clone(self));
        Box::new(move |_, _| watched.0.ran.store(true, Ordering::SeqCst))
    }

    /// Whether the deallocator was dropped unrun, and on this thread: it never ran, and what it
    /// holds went here.
    pub fn dropped_unrun_here(&self) -> bool {
        let here = Some(std::thread::current().id());
        !self.ran.load(Ordering::SeqCst) && *self.dropped_on.lock() == here
    }
}

/// A counted, type-erased reference to a fake object (what models hold).
pub struct AnyHandle(Arc<FakeObj>);

impl std::fmt::Debug for AnyHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}#{}", self.0.class, self.0.id.0)
    }
}

impl AnyHandle {
    fn new(obj: Arc<FakeObj>) -> AnyHandle {
        obj.handles.fetch_add(1, Ordering::SeqCst);
        AnyHandle(obj)
    }

    /// One more reference.
    pub fn clone_ref(&self) -> AnyHandle {
        AnyHandle::new(self.0.clone())
    }

    /// The object.
    pub fn obj(&self) -> &Arc<FakeObj> {
        &self.0
    }

    /// The identity.
    pub fn id(&self) -> ObjId {
        self.0.id
    }

    /// A typed handle (retained), if the object is of class `K`.
    pub fn cast<K: Kind>(&self) -> Option<Fk<K>> {
        (self.0.class == K::CLASS).then(|| Fk::from_obj(self.0.clone()))
    }
}

impl Drop for AnyHandle {
    fn drop(&mut self) {
        self.0.handles.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A typed fake handle: `FakePlatform`'s associated types are all `Fk<kind::…>`.
pub struct Fk<K: Kind> {
    h: AnyHandle,
    _k: PhantomData<fn() -> K>,
}

impl<K: Kind> std::fmt::Debug for Fk<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}#{}", K::CLASS, self.h.id().0)
    }
}

impl<K: Kind> Handle for Fk<K> {
    fn clone_ref(&self) -> Self {
        Fk::from_obj(self.h.0.clone())
    }

    fn id(&self) -> ObjId {
        self.h.id()
    }
}

impl<K: Kind> Drop for Fk<K> {
    /// A release: the death [`World::die_at_release`] set for the object and the hold
    /// [`World::hold_at_release`] set for it, where the thread is not unwinding already. One
    /// inside a deallocator is noted ([`World::handles_dropped_in_deallocators`]).
    fn drop(&mut self) {
        if DEALLOCATING.get() > 0 {
            let at = (K::CLASS, self.id());
            self.obj().world.dropped_in_deallocators.lock().push(at);
        }
        if !std::thread::panicking() && self.obj().world.take_release_death(self.id()) {
            crate::core::raise::Raise::platform("release")
                .with_detail("the platform died letting go of the object")
                .fatal();
        }
        if !std::thread::panicking()
            && let Some(held) = self.obj().world.take_release_hold(self.id())
        {
            held.hold();
        }
    }
}

impl<K: Kind> Fk<K> {
    pub(crate) fn from_obj(obj: Arc<FakeObj>) -> Fk<K> {
        Fk {
            h: AnyHandle::new(obj),
            _k: PhantomData,
        }
    }

    /// The object.
    pub fn obj(&self) -> &Arc<FakeObj> {
        self.h.obj()
    }

    /// The world the object lives in.
    pub fn world(&self) -> &Arc<World> {
        &self.h.0.world
    }

    /// The object's retain count as core can observe it: the live handles, including those
    /// models hold.
    pub fn retain_count(&self) -> i64 {
        self.h.0.handle_count()
    }

    /// A retained, erased copy (for a model to hold).
    pub fn erase(&self) -> AnyHandle {
        self.h.clone_ref()
    }

    /// Locks the state.
    pub fn state(&self) -> MutexGuard<'_, State> {
        self.h.0.state.lock()
    }

    /// Logs a call on this object and returns its scripted step: a call whose position is
    /// observable (a creation or release, an aliasing setter, a command, a call with a guest
    /// argument, a getter that can raise). A free call (a getter, a query, a setter no other
    /// property aliases) is neither logged nor scripted: it reads or writes the model.
    pub fn call(&self, sel: &'static str, args: Vec<Arg>) -> Step {
        let w = &self.h.0.world;
        w.log.push(self.id(), K::CLASS, sel, args);
        w.script.next_for(self.id(), K::CLASS, sel)
    }

    /// Reads the object's model of type `M` with `f`. An object that holds none (one a test made
    /// with `Model::None`) reads a default one.
    pub fn with_model<M: ModelOf, T>(&self, f: impl FnOnce(&M) -> T) -> T {
        let mut s = self.state();
        match M::of(&mut s.model) {
            Some(m) => f(m),
            None => f(&M::default()),
        }
    }

    /// Changes the object's model of type `M` with `f`. An object that holds none (one a test
    /// made with `Model::None`) gets a default one first.
    pub fn with_model_mut<M: ModelOf, T>(&self, f: impl FnOnce(&mut M) -> T) -> T {
        let mut s = self.state();
        if let Some(m) = M::of(&mut s.model) {
            return f(m);
        }
        let mut m = M::default();
        let r = f(&mut m);
        s.model = m.into_model();
        r
    }

    /// The child object `key[index]`, made on first use and the same object afterwards (an ICB's
    /// command at an index).
    pub fn child<C: Kind>(
        &self,
        key: &'static str,
        index: u64,
        init: impl FnOnce() -> Model,
    ) -> Fk<C> {
        let mut s = self.state();
        if let Some((_, _, h)) = s.children.iter().find(|(k, i, _)| *k == key && *i == index)
            && let Some(c) = h.cast::<C>()
        {
            return c;
        }
        let c: Fk<C> = self.h.0.world.new_obj(init());
        s.children.retain(|(k, i, _)| !(*k == key && *i == index));
        s.children.push((key, index, c.erase()));
        c
    }

    /// Replaces the child `key[index]` with `h` (`setLayer:atIndex:`).
    pub fn set_child(&self, key: &'static str, index: u64, h: AnyHandle) {
        let mut s = self.state();
        s.children.retain(|(k, i, _)| !(*k == key && *i == index));
        s.children.push((key, index, h));
    }

    /// Every child, its key and index with it, in the order they were made.
    pub fn children(&self) -> Vec<(&'static str, u64, AnyHandle)> {
        self.state()
            .children
            .iter()
            .map(|(k, i, h)| (*k, *i, h.clone_ref()))
            .collect()
    }

    /// The child `key[index]`, if set or made.
    pub fn get_child(&self, key: &'static str, index: u64) -> Option<AnyHandle> {
        self.state()
            .children
            .iter()
            .find(|(k, i, _)| *k == key && *i == index)
            .map(|(_, _, h)| h.clone_ref())
    }

    /// The device that made this object, as a typed handle.
    pub fn device_handle(&self) -> Option<Fk<kind::Device>> {
        self.state()
            .device
            .as_ref()
            .and_then(AnyHandle::cast::<kind::Device>)
    }
}

/// The command buffers committed and not settled ([`World::settle`]).
#[derive(Debug, Default)]
struct Settles {
    /// The last commit's number, 0 before the first.
    last: u64,
    /// The command buffers committed whose completed handlers have not run, by commit number.
    unsettled: std::collections::BTreeMap<u64, ObjId>,
    /// Whether a settle waits for them ([`World::hold_settles`]).
    holds: bool,
    /// How many settles were asked for.
    asked: u64,
    /// How many times a settle waited on the clock, and the deadline of the last such wait
    /// ([`World::settle_waits`]).
    waits: u64,
    until: Option<crate::core::platform::os::MonoTime>,
}

/// Resource indices in use, per space.
#[derive(Debug, Default)]
struct Indices {
    used: Vec<(Space, u64)>,
    // A set: a reservation may hold thousands (the graphics device's texture ids).
    reserved: std::collections::HashSet<(Space, u64)>,
}

/// A resource index held by a live object; freed when the object dies.
#[derive(Debug)]
pub struct IndexGuard {
    world: Weak<World>,
    space: Space,
    index: u64,
}

impl IndexGuard {
    /// The index.
    pub fn index(&self) -> u64 {
        self.index
    }
}

impl Drop for IndexGuard {
    fn drop(&mut self) {
        if let Some(w) = self.world.upgrade() {
            let mut g = w.indices.lock();
            if let Some(p) = g
                .used
                .iter()
                .position(|&(s, i)| s == self.space && i == self.index)
            {
                let _ = g.used.swap_remove(p);
            }
        }
    }
}

/// Everything one fake "process" shares between its objects and services.
pub struct World {
    /// The call log.
    pub log: CallLog,
    /// The script.
    pub script: Script,
    /// Virtual time.
    pub clock: VirtualClock,
    /// The address space.
    pub vm: FakeVm,
    this: Weak<World>,
    next_id: AtomicU64,
    next_unique: AtomicU64,
    gpu_va: Mutex<u64>,
    indices: Mutex<Indices>,
    registry: Mutex<Vec<Weak<FakeObj>>>,
    /// Committed command buffers not yet completed, held strongly: Metal retains a committed
    /// buffer until it completes, whoever else lets it go.
    committed: Mutex<Vec<Arc<FakeObj>>>,
    /// The command buffers committed and not settled, by commit number, for the devices'
    /// `GpuDevice::settle` ([`World::settle`]).
    settles: Mutex<Settles>,
    /// Woken as one settles.
    settled: Condvar,
    auto_complete: Mutex<Option<CompleteOn>>,
    library_functions: Mutex<Vec<String>>,
    /// What [`World::on_new`] runs on the next object of a kind, in the order added.
    on_new: Mutex<Vec<(TypeId, Box<dyn Any + Send>)>>,
    /// The objects whose next release dies ([`World::die_at_release`]).
    release_dies: Mutex<Vec<ObjId>>,
    /// The objects whose next release holds its thread ([`World::hold_at_release`]).
    release_holds: Mutex<Vec<(ObjId, HeldCall)>>,
    /// The deallocators of the objects that died while they run late
    /// ([`World::run_deallocators_late`]), in the order the objects died; `None` while they run at
    /// the death.
    late_deallocators: Mutex<Option<Vec<NoCopyDeallocator>>>,
    /// The handles let go of while a deallocator ran, each its class and object, in the order
    /// they went ([`World::handles_dropped_in_deallocators`]).
    dropped_in_deallocators: Mutex<Vec<(&'static str, ObjId)>>,
    /// Committed command buffers whose work the platform has not taken, in commit order, while
    /// submissions are held ([`World::hold_submissions`]); `None` while they are not.
    held_submissions: Mutex<Option<Vec<Arc<FakeObj>>>>,
    /// Whether the next commit, on whichever thread, first takes the held work
    /// ([`World::release_submissions_at_next_commit`]).
    release_at_commit: AtomicBool,
    /// The shared events' notifications not yet due, each with its event and value
    /// ([`notify_event`]), in the order asked for.
    notifications: Mutex<Vec<(ObjId, u64, Notification)>>,
    /// Whether a command buffer's `split` commits it as a part and answers the next
    /// ([`World::split_command_buffers`]).
    splits: AtomicBool,
    /// What the devices' [`GpuDevice::copies_guest_ram`] answers ([`World::copy_guest_ram`]).
    ///
    /// [`GpuDevice::copies_guest_ram`]: crate::core::platform::device::GpuDevice::copies_guest_ram
    guest_ram_copies: AtomicBool,
    /// The kernels' stand-ins, by function name ([`World::stand_in`]).
    stand_ins: Mutex<Vec<(String, super::stand_in::StandIn)>>,
    /// Whether the devices' dma-buf buffers hold memory their export hands out
    /// ([`World::give_dma_buf_memory`]).
    dma_buf_memory: AtomicBool,
    /// Whether the devices' `GpuDevice::new_exported_surface` makes a surface
    /// ([`World::give_exported_surfaces`]).
    exported_surfaces: AtomicBool,
    /// Whether the surfaces the devices make answer their planes not in place
    /// ([`World::copy_exported_surfaces`]).
    exported_surfaces_copied: AtomicBool,
    /// Whether the devices' `GpuDevice::wait_idle` finds work that does not end
    /// ([`World::keep_gpu_busy`]).
    gpu_busy: AtomicBool,
    /// What the devices' [`GpuDevice::recoveries`] answers ([`World::recover`]).
    ///
    /// [`GpuDevice::recoveries`]: crate::core::platform::device::GpuDevice::recoveries
    recoveries: AtomicU64,
    /// The alignment the devices' [`GpuDevice::linear_rows_pitch`] rounds rows up to, 0 for
    /// none ([`World::lay_linear_rows`]).
    ///
    /// [`GpuDevice::linear_rows_pitch`]: crate::core::platform::device::GpuDevice::linear_rows_pitch
    linear_rows: AtomicU64,
    /// What the devices' [`GpuDevice::surface_pages_in_place`] answers
    /// ([`World::answer_surface_pages`]), and the planes each call was asked of, in order.
    ///
    /// [`GpuDevice::surface_pages_in_place`]: crate::core::platform::device::GpuDevice::surface_pages_in_place
    surface_pages: Mutex<(PagesInPlace, Vec<Vec<PagesPlane>>)>,
    /// What the devices' [`GpuDevice::surface_pages_never_in_place`] answers
    /// ([`World::answer_surface_pages_unmade`]), and the pages each call was asked of, in order.
    ///
    /// [`GpuDevice::surface_pages_never_in_place`]: crate::core::platform::device::GpuDevice::surface_pages_never_in_place
    never_in_place: Mutex<(Option<String>, Vec<PagesRuns>)>,
    /// What the devices' [`GpuDevice::fresh_surface_never_in_place`] answers
    /// ([`World::answer_fresh_surfaces`]), and the planes and length each call was asked of, in
    /// order.
    ///
    /// [`GpuDevice::fresh_surface_never_in_place`]: crate::core::platform::device::GpuDevice::fresh_surface_never_in_place
    fresh_never_in_place: Mutex<(Option<String>, Vec<FreshAsked>)>,
    /// Whether the devices keep no pin of a buffer or heap they make ([`World::drop_pins`]).
    pins_drop: AtomicBool,
    /// Whether the memory over host pages can be taken again at its address
    /// ([`World::give_import_captures`]).
    captures_imports: AtomicBool,
    /// What a buffer answers of whether a texture lies in place over it
    /// ([`World::answer_in_place`]).
    in_place: Mutex<Option<bool>>,
    /// How many pins the devices dropped ([`World::dropped_pins`]).
    pins_dropped: AtomicU64,
    /// Each dispatch made ahead, in the order the calls came ([`World::prepared`]).
    prepared: Mutex<Vec<Prepared>>,
    /// The holds the next makes ahead wait in, one each, in order ([`World::hold_prepare`]).
    prepare_holds: Mutex<std::collections::VecDeque<HeldCall>>,
    /// The keys the compute states answer of their dispatches ([`World::dispatch_variant`]).
    variants: Mutex<Variants>,
    /// The platform's stage fills ([`World::stages`]).
    stages: FakeStages,
    /// Each pipeline state's finish, in the order the calls came ([`World::finished`]).
    finished: Mutex<Vec<Finished>>,
}

/// One call of a pipeline state's finish
/// ([`ComputePipeline::finish`](crate::core::platform::resource::ComputePipeline::finish),
/// [`RenderPipeline::finish`](crate::core::platform::resource::RenderPipeline::finish)): the
/// state, and the name of the thread that made it. Kept beside the call log, not in it, as a
/// make ahead is ([`Prepared`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finished {
    /// The pipeline state.
    pub state: ObjId,
    /// The name of the thread the call was made on, `None` for an unnamed one.
    pub thread: Option<String>,
}

/// The fake's key of the pipeline a compute dispatch runs
/// ([`ComputePipeline::dispatch_variant`](crate::core::platform::resource::ComputePipeline::dispatch_variant)):
/// by default one of each state and dispatch, as a [`Prepared`] holds them, numbered from 0 in
/// the order first asked; where the test gave its keys ([`World::key_dispatches`]), the number
/// it gave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FakeVariant(pub u64);

/// A test's keys of the compute states' dispatches ([`World::key_dispatches`]).
type KeyOf = Box<dyn Fn(&Prepared) -> Option<u64> + Send>;

/// What the compute states answer of their dispatches' keys ([`World::dispatch_variant`]).
#[derive(Default)]
struct Variants {
    /// Each state and dispatch asked of, with its default key's number.
    asked: std::collections::HashMap<Prepared, u64>,
    /// The test's keys, where it gave them.
    given: Option<KeyOf>,
    /// The numbers of the keys answered as made ([`World::variants_made`]).
    made: std::collections::HashSet<u64>,
}

/// One call of a compute state's
/// [`prepare_dispatch`](crate::core::platform::resource::ComputePipeline::prepare_dispatch): the
/// state and the call's arguments. Kept beside the call log, not in it: the call reaches nothing
/// the guest sees, and a pre-pass makes it on a thread of its own, at no fixed place among the
/// logged calls.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Prepared {
    /// The compute state.
    pub state: ObjId,
    /// The dispatch's grid.
    pub dispatch: PreparedGrid,
    /// Its threads per threadgroup.
    pub threads: (u64, u64, u64),
    /// The threadgroup memory lengths, as (index, length) pairs.
    pub lengths: Vec<(u64, u64)>,
    /// The imageblock size, as (width, height).
    pub imageblock: (u64, u64),
}

/// A [`Prepared`] call's dispatch, ordered so a test can sort the calls several threads made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PreparedGrid {
    /// `dispatchThreads:threadsPerThreadgroup:`'s threads per grid.
    Threads(u64, u64, u64),
    /// `dispatchThreadgroups:threadsPerThreadgroup:`'s threadgroups per grid.
    Threadgroups(u64, u64, u64),
    /// An indirect dispatch of threadgroups.
    ThreadgroupsIndirect,
}

/// A surface's pages as host addresses, as runs, in its order.
type PagesRuns = Vec<std::ops::Range<u64>>;

/// What a fresh surface was asked of: its planes and its length.
type FreshAsked = (Vec<PagesPlane>, u64);

/// A test's model setters for the next object of kind `K` ([`World::on_new`]).
type OnNew<K> = Box<dyn FnOnce(&Fk<K>) + Send>;

impl std::fmt::Debug for World {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("World").finish_non_exhaustive()
    }
}

impl World {
    /// A fresh world.
    pub fn new() -> Arc<World> {
        let log = CallLog::new();
        let script = Script::new();
        Arc::new_cyclic(|this| World {
            vm: FakeVm::new(log.clone(), script.clone()),
            log,
            script,
            clock: VirtualClock::new(),
            this: this.clone(),
            next_id: AtomicU64::new(1),
            next_unique: AtomicU64::new(1),
            gpu_va: Mutex::new(GPU_VA_BASE),
            indices: Mutex::new(Indices::default()),
            registry: Mutex::new(Vec::new()),
            committed: Mutex::new(Vec::new()),
            settles: Mutex::new(Settles::default()),
            settled: Condvar::new(),
            auto_complete: Mutex::new(None),
            library_functions: Mutex::new(Vec::new()),
            on_new: Mutex::new(Vec::new()),
            release_dies: Mutex::new(Vec::new()),
            release_holds: Mutex::new(Vec::new()),
            late_deallocators: Mutex::new(None),
            dropped_in_deallocators: Mutex::new(Vec::new()),
            held_submissions: Mutex::new(None),
            release_at_commit: AtomicBool::new(false),
            notifications: Mutex::new(Vec::new()),
            splits: AtomicBool::new(false),
            guest_ram_copies: AtomicBool::new(false),
            stand_ins: Mutex::new(Vec::new()),
            dma_buf_memory: AtomicBool::new(false),
            exported_surfaces: AtomicBool::new(false),
            exported_surfaces_copied: AtomicBool::new(false),
            gpu_busy: AtomicBool::new(false),
            recoveries: AtomicU64::new(0),
            linear_rows: AtomicU64::new(0),
            surface_pages: Mutex::new((PagesInPlace::Yes, Vec::new())),
            never_in_place: Mutex::new((None, Vec::new())),
            fresh_never_in_place: Mutex::new((None, Vec::new())),
            pins_drop: AtomicBool::new(false),
            captures_imports: AtomicBool::new(false),
            in_place: Mutex::new(None),
            pins_dropped: AtomicU64::new(0),
            prepared: Mutex::new(Vec::new()),
            prepare_holds: Mutex::new(std::collections::VecDeque::new()),
            variants: Mutex::new(Variants::default()),
            stages: FakeStages::new(),
            finished: Mutex::new(Vec::new()),
        })
    }

    /// The platform's stage fills: what its refusals of a stage hand the stage to
    /// ([`super::stages`]).
    pub fn stages(&self) -> &FakeStages {
        &self.stages
    }

    /// The compute states' makes ahead so far, in the order the calls came ([`Prepared`]).
    pub fn prepared(&self) -> Vec<Prepared> {
        self.prepared.lock().clone()
    }

    /// The pipeline states' finishes so far, in the order the calls came ([`Finished`]).
    pub fn finished(&self) -> Vec<Finished> {
        self.finished.lock().clone()
    }

    /// Notes a finish of pipeline state `state`, on the calling thread.
    pub(crate) fn note_finished(&self, state: ObjId) {
        let thread = std::thread::current().name().map(str::to_owned);
        self.finished.lock().push(Finished { state, thread });
    }

    /// Holds the next make ahead not held yet in `held`, after it is noted, until the test lets
    /// it go, as a driver's cold pipeline make holds its thread.
    pub fn hold_prepare(&self, held: HeldCall) {
        self.prepare_holds.lock().push_back(held);
    }

    /// Notes a make ahead, then holds its thread where the test asked ([`World::hold_prepare`]).
    pub(crate) fn note_prepared(&self, prepared: Prepared) {
        self.prepared.lock().push(prepared);
        let held = self.prepare_holds.lock().pop_front();
        if let Some(held) = held {
            held.hold();
        }
    }

    /// Has the compute states answer, from now on, the key `key_of` gives of each dispatch, as
    /// a [`Prepared`] holds it, and none where it gives `None`, as a state that would make
    /// nothing for the dispatch answers ([`FakeVariant`]). Until then each state and dispatch
    /// has a key of its own.
    pub fn key_dispatches(&self, key_of: impl Fn(&Prepared) -> Option<u64> + Send + 'static) {
        self.variants.lock().given = Some(Box::new(key_of));
    }

    /// Has the compute states answer the keys numbered `keys` as made from now on, as a platform
    /// answers a key whose pipeline it made ([`World::dispatch_variant`]). The fake's makes
    /// ahead make nothing, so no key is made until then.
    pub fn variants_made(&self, keys: impl IntoIterator<Item = u64>) {
        self.variants.lock().made.extend(keys);
    }

    /// The key a compute state answers of its dispatch `prepared` ([`World::key_dispatches`]),
    /// and whether it is made ([`World::variants_made`]).
    pub(crate) fn dispatch_variant(&self, prepared: Prepared) -> Option<(FakeVariant, bool)> {
        let mut variants = self.variants.lock();
        let key = match &variants.given {
            Some(key_of) => key_of(&prepared)?,
            None => {
                let next = u64::try_from(variants.asked.len()).unwrap_or(u64::MAX);
                *variants.asked.entry(prepared).or_insert(next)
            }
        };
        Some((FakeVariant(key), variants.made.contains(&key)))
    }

    /// Has the devices keep no pin of a buffer or heap they make from now on, where `on`: each
    /// such object lies at an address of the fake's own, and each pin dropped is counted
    /// ([`World::dropped_pins`]), as a platform that keeps a pin only inside a block it knows
    /// places one outside them. Every pin kept at first.
    pub fn drop_pins(&self, on: bool) {
        self.pins_drop.store(on, Ordering::SeqCst);
    }

    /// The pin a device keeps of `pin` for a buffer or heap it makes ([`World::drop_pins`]):
    /// `pin`, or none, counted, while pins are dropped.
    pub fn kept_pin(&self, pin: Option<u64>) -> Option<u64> {
        if pin.is_some() && self.pins_drop.load(Ordering::SeqCst) {
            self.pins_dropped.fetch_add(1, Ordering::SeqCst);
            return None;
        }
        pin
    }

    /// Has the buffers and heaps over host memory, and the buffers in such a heap, answer from now
    /// on, where `on`, what takes that memory at its GPU address again
    /// ([`Buffer::import_capture`]), and none at first.
    ///
    /// [`Buffer::import_capture`]: crate::core::platform::resource::Buffer::import_capture
    pub fn give_import_captures(&self, on: bool) {
        self.captures_imports.store(on, Ordering::SeqCst);
    }

    /// Has the buffers answer `answer` from now on where they are asked whether a texture would
    /// lie in place over them ([`Buffer::texture_lies_in_place`]), and `None` at first.
    ///
    /// [`Buffer::texture_lies_in_place`]: crate::core::platform::resource::Buffer::texture_lies_in_place
    pub fn answer_in_place(&self, answer: Option<bool>) {
        *self.in_place.lock() = answer;
    }

    /// What the buffers answer ([`World::answer_in_place`]).
    pub fn in_place_answer(&self) -> Option<bool> {
        *self.in_place.lock()
    }

    /// What takes `length` bytes over host memory at GPU address `gpu_address` again, where the
    /// devices answer it ([`World::give_import_captures`]).
    pub fn import_capture(&self, gpu_address: u64, length: u64) -> Option<ImportCapture> {
        (self.captures_imports.load(Ordering::SeqCst)).then_some(ImportCapture {
            imported: true,
            alloc_len: length,
            offset: 0,
            len: length,
            gpu_address,
            opaque_buffer_address: gpu_address,
            opaque_memory_address: 0,
        })
    }

    /// The GPU address of a buffer or heap over host memory a device makes, pinned at `pin` or
    /// not: a pin kept ([`World::kept_pin`]), else, for one made again
    /// ([`made_again`]), the address it had, past which the addresses the devices pick go on, as a
    /// driver gives none of a buffer's that lives; `None` where the devices pick one.
    pub fn host_memory_va(&self, pin: Option<u64>) -> Option<u64> {
        let again = made_again::take_import();
        self.kept_pin(pin).or_else(|| {
            let again = again?;
            let past = num::align_up_wrapping(again.gpu_address.wrapping_add(again.len), PAGE_SIZE);
            let mut g = self.gpu_va.lock();
            *g = (*g).max(past);
            Some(again.gpu_address)
        })
    }

    /// How many pins the devices dropped ([`World::drop_pins`]).
    pub fn dropped_pins(&self) -> u64 {
        self.pins_dropped.load(Ordering::SeqCst)
    }

    /// Has the devices answer `answer` to [`GpuDevice::surface_pages_in_place`] from now on;
    /// [`PagesInPlace::Yes`] at first.
    ///
    /// [`GpuDevice::surface_pages_in_place`]: crate::core::platform::device::GpuDevice::surface_pages_in_place
    pub fn answer_surface_pages(&self, answer: PagesInPlace) {
        self.surface_pages.lock().0 = answer;
    }

    /// What the devices answer to [`GpuDevice::surface_pages_in_place`] asked of `planes`, the
    /// call recorded ([`World::surface_pages_asked`]).
    ///
    /// [`GpuDevice::surface_pages_in_place`]: crate::core::platform::device::GpuDevice::surface_pages_in_place
    pub fn surface_pages_in_place(&self, planes: &[PagesPlane]) -> PagesInPlace {
        let mut state = self.surface_pages.lock();
        state.1.push(planes.to_vec());
        state.0.clone()
    }

    /// Has the devices answer `why` to [`GpuDevice::surface_pages_never_in_place`] from now on:
    /// textures over pages no buffer of which is made yet lie in place over none, for that reason;
    /// `None` at first, leaving it to [`GpuDevice::surface_pages_in_place`] over a buffer of them.
    ///
    /// [`GpuDevice::surface_pages_never_in_place`]: crate::core::platform::device::GpuDevice::surface_pages_never_in_place
    /// [`GpuDevice::surface_pages_in_place`]: crate::core::platform::device::GpuDevice::surface_pages_in_place
    pub fn answer_surface_pages_unmade(&self, why: Option<String>) {
        self.never_in_place.lock().0 = why;
    }

    /// What the devices answer to [`GpuDevice::surface_pages_never_in_place`]
    /// ([`World::answer_surface_pages_unmade`]), the pages asked of kept.
    ///
    /// [`GpuDevice::surface_pages_never_in_place`]: crate::core::platform::device::GpuDevice::surface_pages_never_in_place
    pub fn surface_pages_never_in_place(
        &self,
        _planes: &[PagesPlane],
        pages: &[std::ops::Range<u64>],
    ) -> Option<String> {
        let mut state = self.never_in_place.lock();
        state.1.push(pages.to_vec());
        state.0.clone()
    }

    /// Has the devices answer `why` to [`GpuDevice::fresh_surface_never_in_place`] from now on:
    /// textures over a fresh surface's pages, whatever they come to be, lie in place over none,
    /// for that reason; `None` at first, the surface's pages deciding once it has them.
    ///
    /// [`GpuDevice::fresh_surface_never_in_place`]: crate::core::platform::device::GpuDevice::fresh_surface_never_in_place
    pub fn answer_fresh_surfaces(&self, why: Option<String>) {
        self.fresh_never_in_place.lock().0 = why;
    }

    /// What the devices answer to [`GpuDevice::fresh_surface_never_in_place`] asked of `planes`
    /// over `length` bytes ([`World::answer_fresh_surfaces`]), the planes and length asked of
    /// kept.
    ///
    /// [`GpuDevice::fresh_surface_never_in_place`]: crate::core::platform::device::GpuDevice::fresh_surface_never_in_place
    pub fn fresh_surface_never_in_place(
        &self,
        planes: &[PagesPlane],
        length: u64,
    ) -> Option<String> {
        let mut state = self.fresh_never_in_place.lock();
        state.1.push((planes.to_vec(), length));
        state.0.clone()
    }

    /// The planes each call of [`GpuDevice::fresh_surface_never_in_place`] was asked of, in
    /// order.
    ///
    /// [`GpuDevice::fresh_surface_never_in_place`]: crate::core::platform::device::GpuDevice::fresh_surface_never_in_place
    pub fn fresh_surfaces_asked(&self) -> Vec<Vec<PagesPlane>> {
        (self.fresh_never_in_place.lock().1.iter())
            .map(|(planes, _)| planes.clone())
            .collect()
    }

    /// The length each call of [`GpuDevice::fresh_surface_never_in_place`] was asked of, in
    /// order.
    ///
    /// [`GpuDevice::fresh_surface_never_in_place`]: crate::core::platform::device::GpuDevice::fresh_surface_never_in_place
    pub fn fresh_lengths_asked(&self) -> Vec<u64> {
        (self.fresh_never_in_place.lock().1.iter())
            .map(|&(_, length)| length)
            .collect()
    }

    /// The pages, host addresses as runs, each call of [`GpuDevice::surface_pages_never_in_place`]
    /// was asked of, in order.
    ///
    /// [`GpuDevice::surface_pages_never_in_place`]: crate::core::platform::device::GpuDevice::surface_pages_never_in_place
    pub fn surface_pages_unmade_asked(&self) -> Vec<Vec<std::ops::Range<u64>>> {
        self.never_in_place.lock().1.clone()
    }

    /// The planes each call of [`GpuDevice::surface_pages_in_place`] was asked of, in order.
    ///
    /// [`GpuDevice::surface_pages_in_place`]: crate::core::platform::device::GpuDevice::surface_pages_in_place
    pub fn surface_pages_asked(&self) -> Vec<Vec<PagesPlane>> {
        self.surface_pages.lock().1.clone()
    }

    /// From now on a command buffer's `split` commits it as a part of the command buffer, as a
    /// commit does, and answers a new command buffer that goes on from it, as a platform that
    /// splits command buffers does (`CommandBuffer::split`); until then it answers `None`, the
    /// default, as Metal's does, and logs nothing.
    pub fn split_command_buffers(&self) {
        self.splits.store(true, Ordering::SeqCst);
    }

    /// Whether a command buffer's `split` splits it ([`World::split_command_buffers`]).
    pub fn splits(&self) -> bool {
        self.splits.load(Ordering::SeqCst)
    }

    /// Has the devices copy the guest's RAM by its runs ([`GpuDevice::copies_guest_ram`]), or
    /// not, as a device of the Vulkan platform handed the guest's RAM whole does; not at first.
    /// The copies answer as scripted ([`GUEST_RAM_TO_BUFFER`], [`BUFFER_TO_GUEST_RAM`]).
    ///
    /// [`GpuDevice::copies_guest_ram`]: crate::core::platform::device::GpuDevice::copies_guest_ram
    /// [`GUEST_RAM_TO_BUFFER`]: super::impls::blit::GUEST_RAM_TO_BUFFER
    /// [`BUFFER_TO_GUEST_RAM`]: super::impls::blit::BUFFER_TO_GUEST_RAM
    pub fn copy_guest_ram(&self, on: bool) {
        self.guest_ram_copies.store(on, Ordering::SeqCst);
    }

    /// What the devices' [`GpuDevice::copies_guest_ram`] answers.
    ///
    /// [`GpuDevice::copies_guest_ram`]: crate::core::platform::device::GpuDevice::copies_guest_ram
    pub fn copies_guest_ram(&self) -> bool {
        self.guest_ram_copies.load(Ordering::SeqCst)
    }

    /// Has each dispatch of a pipeline of the function named `function` run `run` on the CPU
    /// when its command buffer completes ([`super::stand_in`]), in place of any stand-in the
    /// function had. None at first: a dispatch writes nothing.
    pub fn stand_in(
        &self,
        function: &str,
        run: impl Fn(&super::stand_in::Dispatch) + Send + Sync + 'static,
    ) {
        let mut stand_ins = self.stand_ins.lock();
        stand_ins.retain(|(name, _)| name != function);
        stand_ins.push((function.to_owned(), Arc::new(run)));
    }

    /// The stand-in of the function named `function`, where a test registered one.
    pub(crate) fn stand_in_of(&self, function: &str) -> Option<super::stand_in::StandIn> {
        self.stand_ins
            .lock()
            .iter()
            .find(|(name, _)| name == function)
            .map(|(_, run)| Arc::clone(run))
    }

    /// Whether the committed command buffer `id` holds a dispatch a stand-in runs at its
    /// completion ([`World::stand_in`]); `false` for no such live buffer.
    pub fn runs_stand_in(&self, id: ObjId) -> bool {
        let Some(h) = self.find(id) else {
            return false;
        };
        match &h.obj().state.lock().model {
            Model::CommandBuffer(m) => !m.stand_ins.is_empty(),
            _ => false,
        }
    }

    /// Has the devices' later dma-buf buffers
    /// (`GpuDevice::new_dma_buf_buffer_of_length_padding_unobserved`) hold memory whatever their
    /// storage, on Linux a memfd's shared mapping of their own, which their export
    /// (`Buffer::export_dma_buf`) hands out, so that a write through the export lands in the
    /// bytes the device's work reads (a stand-in's, [`World::stand_in`]); or, off, as at first,
    /// each a buffer as `newBufferWithLength:options:` makes, which exports nothing.
    pub fn give_dma_buf_memory(&self, on: bool) {
        self.dma_buf_memory.store(on, Ordering::SeqCst);
    }

    /// Whether the devices' dma-buf buffers hold memory ([`World::give_dma_buf_memory`]).
    pub fn gives_dma_buf_memory(&self) -> bool {
        self.dma_buf_memory.load(Ordering::SeqCst)
    }

    /// Has the devices make an exported surface (`GpuDevice::new_exported_surface`, on Unix
    /// hosts), each plane a texture logged under `impls::device::EXPORTED_SURFACE_PLANE`, or none,
    /// as the platform's default answers; none at first.
    pub fn give_exported_surfaces(&self, on: bool) {
        self.exported_surfaces.store(on, Ordering::SeqCst);
    }

    /// Whether the devices make an exported surface ([`World::give_exported_surfaces`]).
    pub fn gives_exported_surfaces(&self) -> bool {
        self.exported_surfaces.load(Ordering::SeqCst)
    }

    /// Has the exported surfaces the devices make ([`World::give_exported_surfaces`]) answer
    /// their planes not in place (`SurfaceMemory::in_place`), as a platform that makes a surface
    /// in its copy form, each plane its copy that it moves the bytes into and back; in place at
    /// first.
    pub fn copy_exported_surfaces(&self, on: bool) {
        self.exported_surfaces_copied.store(on, Ordering::SeqCst);
    }

    /// Has the devices' `GpuDevice::wait_idle` answer false at once, as where a command buffer
    /// waits for an event nothing signals; true at first.
    pub fn keep_gpu_busy(&self, on: bool) {
        self.gpu_busy.store(on, Ordering::SeqCst);
    }

    /// Whether the devices' `GpuDevice::wait_idle` answers false ([`World::keep_gpu_busy`]).
    pub fn gpu_is_busy(&self) -> bool {
        self.gpu_busy.load(Ordering::SeqCst)
    }

    /// Whether the devices' exported surfaces answer their planes not in place
    /// ([`World::copy_exported_surfaces`]).
    pub fn copies_exported_surfaces(&self) -> bool {
        self.exported_surfaces_copied.load(Ordering::SeqCst)
    }

    /// Has the devices answer one recovery more ([`GpuDevice::recoveries`]), as a device whose
    /// lost GPU the platform made again behind it does. Nothing else changes: the fake objects
    /// made before it go on, their contents kept, so a test sees what the host does at the count
    /// alone.
    ///
    /// [`GpuDevice::recoveries`]: crate::core::platform::device::GpuDevice::recoveries
    pub fn recover(&self) {
        self.recoveries.fetch_add(1, Ordering::SeqCst);
    }

    /// What the devices' [`GpuDevice::recoveries`] answers ([`World::recover`]).
    ///
    /// [`GpuDevice::recoveries`]: crate::core::platform::device::GpuDevice::recoveries
    pub fn recoveries(&self) -> u64 {
        self.recoveries.load(Ordering::SeqCst)
    }

    /// Has the devices answer [`GpuDevice::linear_rows_pitch`] with a row's bytes rounded up to
    /// `align`, where given, as a device whose linear images lay rows at that alignment whatever
    /// their format; `None` (at first) answers no pitch.
    ///
    /// [`GpuDevice::linear_rows_pitch`]: crate::core::platform::device::GpuDevice::linear_rows_pitch
    pub fn lay_linear_rows(&self, align: Option<u64>) {
        self.linear_rows.store(align.unwrap_or(0), Ordering::SeqCst);
    }

    /// The alignment [`Self::lay_linear_rows`] set, where it set one.
    pub fn linear_rows(&self) -> Option<u64> {
        Some(self.linear_rows.load(Ordering::SeqCst)).filter(|&a| a != 0)
    }

    fn arc(&self) -> Arc<World> {
        // `this` is set at construction and `self` is alive, so the upgrade holds.
        match self.this.upgrade() {
            Some(w) => w,
            None => crate::core::testkit::capture::die(
                crate::core::raise::death::DeathKind::Abort,
                "fake/objects.rs",
            ),
        }
    }

    /// A new object of kind `K` with `model`, registered for lookup. The first of
    /// [`World::on_new`]'s setters for `K` runs on it before it is returned.
    pub fn new_obj<K: Kind>(&self, model: Model) -> Fk<K> {
        let id = ObjId(self.next_id.fetch_add(1, Ordering::SeqCst));
        let obj = Arc::new(FakeObj {
            id,
            class: K::CLASS,
            world: self.arc(),
            handles: AtomicI64::new(0),
            state: Mutex::new(State {
                model,
                ..State::default()
            }),
            cv: Condvar::new(),
        });
        let mut reg = self.registry.lock();
        reg.retain(|w| w.strong_count() > 0);
        reg.push(Arc::downgrade(&obj));
        drop(reg);
        self.log.event(Event::Created {
            obj: id,
            class: K::CLASS,
        });
        let made = Fk::from_obj(obj);
        let hook = {
            let mut g = self.on_new.lock();
            g.iter()
                .position(|(k, _)| *k == TypeId::of::<K>())
                .map(|i| g.remove(i).1)
        };
        if let Some(Ok(set)) = hook.map(|h| h.downcast::<OnNew<K>>()) {
            set(&made);
        }
        made
    }

    /// Runs `set` on the next object of kind `K` this world makes, as it is made: a test's model
    /// setters for an object core makes, such as a texture's `gpuResourceID` or a rate-map
    /// layer's sample storage. Each call is for one object, in the order added.
    pub fn on_new<K: Kind>(&self, set: impl FnOnce(&Fk<K>) + Send + 'static) {
        let set: OnNew<K> = Box::new(set);
        self.on_new.lock().push((TypeId::of::<K>(), Box::new(set)));
    }

    /// Makes the next release of a handle of object `id` die at `release`, as a platform that
    /// dies letting go of an object does (the Vulkan platform's release of a no-copy buffer whose
    /// deallocator the runtime delays): in a refusal scope it is refused, outside every scope it
    /// ends the process.
    pub fn die_at_release(&self, id: ObjId) {
        self.release_dies.lock().push(id);
    }

    /// Whether this release of object `id` dies ([`World::die_at_release`]): once.
    fn take_release_death(&self, id: ObjId) -> bool {
        let mut dies = self.release_dies.lock();
        match dies.iter().position(|d| *d == id) {
            Some(i) => {
                dies.remove(i);
                true
            }
            None => false,
        }
    }

    /// Holds the next release of a handle of object `id` on its thread until the test lets
    /// `held` go, as a platform holds the thread that lets an object go where its driver takes
    /// long to free the object's memory or an import of the guest's pages.
    pub fn hold_at_release(&self, id: ObjId, held: HeldCall) {
        self.release_holds.lock().push((id, held));
    }

    /// Runs the deallocator of each object that dies from now on (a no-copy buffer's, a heap's
    /// over host memory) only at [`World::run_late_deallocators`], not at its death, as a
    /// platform does whose import of the bytes outlives the object: the Vulkan platform runs it
    /// from rt's release of its import, once rt freed it, which may be well after the last
    /// release of the object.
    pub fn run_deallocators_late(&self) {
        let mut late = self.late_deallocators.lock();
        if late.is_none() {
            *late = Some(Vec::new());
        }
    }

    /// Runs the deallocators held since [`World::run_deallocators_late`], in the order their
    /// objects died, with no lock held; how many ran. Later deaths still hold theirs.
    pub fn run_late_deallocators(&self) -> usize {
        let held = self.late_deallocators.lock().as_mut().map(std::mem::take);
        let held = held.unwrap_or_default();
        let ran = held.len();
        for deallocator in held {
            run_deallocator(deallocator);
        }
        ran
    }

    /// The handles let go of while a deallocator ran, on its thread, each its class and object,
    /// in the order they went: what the Vulkan platform's deallocators may not do, as rt runs them
    /// from its release of an import, which drops no handle of rt's ([`run_deallocator`]).
    pub fn handles_dropped_in_deallocators(&self) -> Vec<(&'static str, ObjId)> {
        self.dropped_in_deallocators.lock().clone()
    }

    /// Runs `deallocator` at an object's death, or holds it where deallocators run late
    /// ([`World::run_deallocators_late`]).
    fn deallocate(&self, deallocator: NoCopyDeallocator) {
        let mut late = self.late_deallocators.lock();
        match late.as_mut() {
            Some(held) => held.push(deallocator),
            None => {
                drop(late);
                run_deallocator(deallocator);
            }
        }
    }

    /// The hold this release of object `id` waits in ([`World::hold_at_release`]): once.
    fn take_release_hold(&self, id: ObjId) -> Option<HeldCall> {
        let mut holds = self.release_holds.lock();
        let at = holds.iter().position(|(held, _)| *held == id)?;
        Some(holds.remove(at).1)
    }

    /// A live object by identity (a retained, erased handle).
    pub fn find(&self, id: ObjId) -> Option<AnyHandle> {
        self.registry
            .lock()
            .iter()
            .filter_map(Weak::upgrade)
            .find(|o| o.id == id)
            .map(AnyHandle::new)
    }

    /// The live objects of `class`, in creation order (leak checks).
    pub fn live(&self, class: &str) -> Vec<ObjId> {
        self.registry
            .lock()
            .iter()
            .filter_map(Weak::upgrade)
            .filter(|o| o.class == class)
            .map(|o| o.id)
            .collect()
    }

    /// A fresh `uniqueIdentifier` / `gpuResourceID`.
    pub fn next_unique(&self) -> u64 {
        self.next_unique.fetch_add(1, Ordering::SeqCst)
    }

    /// The next unique number, not taken.
    pub fn unique_so_far(&self) -> u64 {
        self.next_unique.load(Ordering::SeqCst)
    }

    /// Has the unique numbers go on from `next` where they are below it.
    pub fn unique_from(&self, next: u64) {
        self.next_unique.fetch_max(next, Ordering::SeqCst);
    }

    /// A GPU VA range of `len` bytes (page granular; never freed).
    pub fn alloc_gpu_va(&self, len: u64) -> u64 {
        let mut g = self.gpu_va.lock();
        let va = *g;
        let size = num::align_up_wrapping(len.max(1), PAGE_SIZE);
        *g = va.wrapping_add(size);
        va
    }

    /// A resource index in `space`: `forced` as given, else the smallest index from 1 that is
    /// neither in use nor reserved.
    pub fn alloc_index(&self, space: Space, forced: Option<u64>) -> IndexGuard {
        let mut g = self.indices.lock();
        let index = match forced {
            Some(i) => i,
            None => {
                let mut i = 1u64;
                while g.reserved.contains(&(space, i))
                    || g.used.iter().any(|&(s, x)| s == space && x == i)
                {
                    i = i.wrapping_add(1);
                }
                i
            }
        };
        g.used.push((space, index));
        IndexGuard {
            world: self.this.clone(),
            space,
            index,
        }
    }

    /// Marks `indices` of `space` reserved for the life of the process
    /// (`reserveResourceIndicesForResourceType:…`).
    pub fn reserve_indices(&self, space: Space, indices: &[u64]) {
        let mut g = self.indices.lock();
        for &i in indices {
            g.reserved.insert((space, i));
        }
    }

    /// Holds `indices` of `space` for objects made again at them, reserved until
    /// [`World::let_index_go`]: false, holding none, where one is in use or reserved.
    pub fn hold_indices(&self, space: Space, indices: &[u64]) -> bool {
        let mut g = self.indices.lock();
        let free = |i: u64| !g.used.contains(&(space, i)) && !g.reserved.contains(&(space, i));
        if !indices.iter().all(|&i| free(i)) {
            return false;
        }
        g.reserved.extend(indices.iter().map(|&i| (space, i)));
        true
    }

    /// Ends the hold of index `index` of `space`: whether it was held.
    pub fn let_index_go(&self, space: Space, index: u64) -> bool {
        self.indices.lock().reserved.remove(&(space, index))
    }

    /// The indices of `space` in use now (tests).
    pub fn indices_in_use(&self, space: Space) -> Vec<u64> {
        self.indices
            .lock()
            .used
            .iter()
            .filter(|(s, _)| *s == space)
            .map(|(_, i)| *i)
            .collect()
    }

    /// Makes every later `commit` complete at once (status Completed), running the handlers as
    /// `on` says; `None` turns it off (the default: buffers complete only on
    /// [`World::complete`]).
    pub fn set_auto_complete(&self, on: Option<CompleteOn>) {
        *self.auto_complete.lock() = on;
    }

    /// The auto-complete mode.
    pub fn auto_complete(&self) -> Option<CompleteOn> {
        *self.auto_complete.lock()
    }

    /// From now until [`World::release_submissions`], a committed command buffer's work is not
    /// taken at its commit: it stays `Committed`, its submission handlers, scheduled signals and
    /// scheduled handlers wait, as a platform holds a buffer whose wait is not yet satisfied (the
    /// Vulkan platform's wait for a shared event's value). Its completion is listed as at any
    /// commit.
    pub fn hold_submissions(&self) {
        let mut held = self.held_submissions.lock();
        if held.is_none() {
            *held = Some(Vec::new());
        }
    }

    /// Takes the work of every command buffer held since [`World::hold_submissions`], in commit
    /// order, as a commit takes it, and takes each later buffer's at its commit again; how many
    /// there were. One completed meanwhile ([`World::complete`]) was failed before the platform
    /// took it, and runs no submission handler.
    pub fn release_submissions(&self) -> usize {
        let held = self.held_submissions.lock().take().unwrap_or_default();
        for cb in &held {
            let completed = matches!(&cb.state.lock().model, Model::CommandBuffer(m)
                if m.status.raw() >= CommandBufferStatus::COMPLETED.raw());
            if !completed {
                submit_obj(cb);
            }
        }
        held.len()
    }

    /// The next command buffer committed, on whichever thread, first takes the work held since
    /// [`World::hold_submissions`], inside its commit and on its thread, as
    /// [`World::release_submissions`] does, then its own: as the Vulkan platform's runtime
    /// submits, inside a commit, the ready batches committed before it, and runs their submission
    /// handlers there.
    pub fn release_submissions_at_next_commit(&self) {
        self.release_at_commit.store(true, Ordering::Release);
    }

    /// Whether `cb`, just committed, is held ([`World::hold_submissions`]), listed if so.
    fn holds_submission(&self, cb: &Arc<FakeObj>) -> bool {
        match self.held_submissions.lock().as_mut() {
            Some(held) => {
                held.push(Arc::clone(cb));
                true
            }
            None => false,
        }
    }

    /// The names `functionNames` returns and the fake's libraries list.
    pub fn set_library_functions(&self, names: Vec<String>) {
        *self.library_functions.lock() = names;
    }

    /// The configured function names.
    pub fn library_functions(&self) -> Vec<String> {
        self.library_functions.lock().clone()
    }

    /// Keeps `cb` alive until it completes, as Metal retains a committed command buffer: a
    /// caller that drops its handle after `commit` (the GPU task does) still has it completed.
    /// Numbered, and unsettled until its completed handlers have run ([`World::settle`]).
    pub(crate) fn note_committed(&self, cb: &Arc<FakeObj>) {
        let mut g = self.committed.lock();
        if !g.iter().any(|o| Arc::ptr_eq(o, cb)) {
            g.push(cb.clone());
            let mut settles = self.settles.lock();
            settles.last += 1;
            let number = settles.last;
            settles.unsettled.insert(number, cb.id);
        }
    }

    /// `cb` ran its completed handlers ([`complete_obj`]): no settle waits for it any more.
    fn note_settled(&self, cb: ObjId) {
        let mut settles = self.settles.lock();
        let before = settles.unsettled.len();
        settles.unsettled.retain(|_, id| *id != cb);
        if settles.unsettled.len() != before {
            self.settled.notify_all();
        }
    }

    /// From now on the devices' `GpuDevice::settle` waits, on virtual time, for the command
    /// buffers committed before it to complete and run their completed handlers, as a test
    /// completes them ([`World::complete`]), and answers past its bound as the platform does. Until
    /// then a settle answers at once that it waited for none: the fake's GPU runs nothing a test
    /// does not complete, so a test that leaves work committed and resets the device has not
    /// asked for a GPU that runs it.
    pub fn hold_settles(&self) {
        self.settles.lock().holds = true;
    }

    /// How many settles the devices were asked for ([`World::settle`]).
    pub fn settles_asked(&self) -> u64 {
        self.settles.lock().asked
    }

    /// How many times the devices' settles have waited on the clock so far, and until when the
    /// last of them waits or waited ([`World::settle`]). A settle holds the list's lock from its
    /// count to its park, so a settle that is under way waits in the wait counted: a test reads
    /// this before it acts, and waits for the count to grow to know the settle took up what it
    /// did (a completion, or an advance past that deadline) and waits again, or ended.
    pub fn settle_waits(&self) -> (u64, Option<crate::core::platform::os::MonoTime>) {
        let settles = self.settles.lock();
        (settles.waits, settles.until)
    }

    /// The devices' `GpuDevice::settle`: where the world holds settles ([`World::hold_settles`]),
    /// waits on virtual time until every command buffer committed before the call has run its
    /// completed handlers, while they do, each within `bounds.quiet` of the one before or of the
    /// call, and `bounds.ceiling` at most in all, calling `waiting` once with how many are left
    /// `bounds.notice` on, as the platform does: how many it waited for and the longest it waited
    /// with none running them, else how many had not, the oldest, and which bound passed; and
    /// where it does not hold them, answers none at once.
    pub fn settle(
        &self,
        bounds: crate::core::platform::device::SettleBounds,
        waiting: &mut dyn FnMut(usize),
    ) -> Result<crate::core::platform::device::Settled, String> {
        use crate::core::platform::device::Settled;
        use crate::core::platform::os::{Clock as _, Deadline};
        let start = self.clock.now_mono();
        let ceiling = start.saturating_add(bounds.ceiling);
        let notice = start.saturating_add(bounds.notice);
        let mut settles = self.settles.lock();
        settles.asked += 1;
        if !settles.holds {
            return Ok(Settled {
                waited: 0,
                quiet: std::time::Duration::ZERO,
            });
        }
        let through = settles.last;
        let waited = settles.unsettled.range(..=through).count();
        let (mut last, mut before, mut quiet, mut told) =
            (start, waited, std::time::Duration::ZERO, false);
        loop {
            let now = self.clock.now_mono();
            let left: Vec<ObjId> = (settles.unsettled.range(..=through))
                .map(|(_, &id)| id)
                .collect();
            if left.len() < before {
                quiet = quiet.max(now.saturating_duration_since(last));
                (last, before) = (now, left.len());
            }
            let Some(oldest) = left.first() else {
                return Ok(Settled { waited, quiet });
            };
            if !told && now >= notice {
                told = true;
                waiting(left.len());
            }
            let quiet_end = last.saturating_add(bounds.quiet);
            if now >= quiet_end || now >= ceiling {
                let past = match now >= ceiling && quiet_end > ceiling {
                    true => format!(
                        "past the most it waits, {:?}, with command buffers settling",
                        bounds.ceiling
                    ),
                    false => format!(
                        "{:?} with none settling, {:.1} s in all",
                        bounds.quiet,
                        now.saturating_duration_since(start).as_secs_f64()
                    ),
                };
                return Err(format!(
                    "{} command buffers committed before it had not completed and run their \
                     completed handlers: the oldest, {oldest:?} ({past})",
                    left.len()
                ));
            }
            let until = match told {
                true => quiet_end.min(ceiling),
                false => quiet_end.min(ceiling).min(notice),
            };
            settles.waits += 1;
            settles.until = Some(until);
            let _ = (self.clock).wait_until(&self.settled, &mut settles, Deadline::Mono(until));
        }
    }

    /// Lets a completed buffer go (outside the list's lock: the last release may drop it).
    fn note_completed(&self, cb: &Arc<FakeObj>) {
        let released = {
            let mut g = self.committed.lock();
            g.iter()
                .position(|o| Arc::ptr_eq(o, cb))
                .map(|i| g.remove(i))
        };
        drop(released);
    }

    /// The committed command buffers not yet completed, in commit order.
    pub fn committed(&self) -> Vec<ObjId> {
        self.committed
            .lock()
            .iter()
            .filter(|o| {
                matches!(&o.state.lock().model, Model::CommandBuffer(c)
                    if c.status.raw() < CommandBufferStatus::COMPLETED.raw())
            })
            .map(|o| o.id)
            .collect()
    }

    /// Completes the committed command buffer `id` with `status` and `error`: applies its
    /// `encodeSignalEvent:value:`s, wakes `waitUntilCompleted`, then runs its completed handlers
    /// in order as `on` says. `false` if no such live buffer.
    pub fn complete(
        &self,
        id: ObjId,
        status: CommandBufferStatus,
        error: Option<NsErrorText>,
        on: CompleteOn,
    ) -> bool {
        let Some(h) = self.find(id) else {
            return false;
        };
        complete_obj(h.obj(), status, error, on);
        true
    }

    /// Completes the committed command buffer `id` with status Error, as [`World::complete`]
    /// does, where the platform's read of it, as each completed handler runs, dies with `detail`
    /// (a failure the platform has no answer of Metal's for, which the Vulkan platform dies at on
    /// the runtime's thread): a handler added in a refusal scope (the graphics lane's) is handed
    /// the buffer refused ([`CompletedInfo::refused`]), and one added outside every scope dies
    /// with it. `false` if no such live buffer.
    pub fn complete_dying_read(&self, id: ObjId, detail: &str, on: CompleteOn) -> bool {
        let Some(h) = self.find(id) else {
            return false;
        };
        if let Model::CommandBuffer(m) = &mut h.obj().state.lock().model {
            m.read_dies = Some(detail.to_owned());
        }
        complete_obj(h.obj(), CommandBufferStatus::ERROR, None, on);
        true
    }

    /// Sets the GPU times the command buffer `id`'s completed handlers learn when it completes
    /// ([`CompletedInfo::gpu_times_ns`]). `false` if no such live buffer.
    pub fn set_gpu_times(&self, id: ObjId, start_ns: u64, end_ns: u64) -> bool {
        let Some(h) = self.find(id) else {
            return false;
        };
        if let Model::CommandBuffer(m) = &mut h.obj().state.lock().model {
            m.gpu_times_ns = Some((start_ns, end_ns));
        }
        true
    }

    /// Whether the command buffer `id` is marked to join the next one's completion
    /// ([`CommandBufferModel::joins_next`]); `None` if no such live buffer.
    pub fn joins_next(&self, id: ObjId) -> Option<bool> {
        let h = self.find(id)?;
        match &h.obj().state.lock().model {
            Model::CommandBuffer(m) => Some(m.joins_next),
            _ => None,
        }
    }

    /// The guest's names for the work of command buffer `id` ([`CommandBufferModel::work_names`]);
    /// `None` where it holds none, or for no such live buffer.
    pub fn work_names(&self, id: ObjId) -> Option<Arc<WorkNames>> {
        let h = self.find(id)?;
        match &h.obj().state.lock().model {
            Model::CommandBuffer(m) => m.work_names.clone(),
            _ => None,
        }
    }

    /// Completes every committed buffer successfully, in commit order.
    pub fn complete_all(&self, on: CompleteOn) -> usize {
        let ids = self.committed();
        for id in &ids {
            let _ = self.complete(*id, CommandBufferStatus::COMPLETED, None, on);
        }
        ids.len()
    }
}

/// Sets an event's value, wakes its waiters, then runs the notifications it reached, on this
/// thread, in the order they were asked for ([`notify_event`]).
pub fn signal_event(ev: &Arc<FakeObj>, v: u64) {
    if let Model::Event { value } = &mut ev.state.lock().model {
        *value = v;
    }
    ev.cv.notify_all();
    run_due(ev);
}

/// Runs `block` once the event `ev` reaches `v`: at once, on this thread, where it has, else on
/// the thread whose signal or set raises it there ([`signal_event`]). One never reached stays
/// with the world.
pub fn notify_event(ev: &Arc<FakeObj>, v: u64, block: Notification) {
    ev.world.notifications.lock().push((ev.id, v, block));
    run_due(ev);
}

/// Runs the notifications of the event `target` whose value it reached, with no lock held.
fn run_due(target: &Arc<FakeObj>) {
    let value = event_value(target);
    let due: Vec<(ObjId, u64, Notification)> = {
        let mut pending = target.world.notifications.lock();
        let (due, kept) = std::mem::take(&mut *pending)
            .into_iter()
            .partition(|&(id, at, _)| id == target.id && at <= value);
        *pending = kept;
        due
    };
    for (_, _, block) in due {
        block();
    }
}

/// An event's value.
pub fn event_value(ev: &Arc<FakeObj>) -> u64 {
    match &ev.state.lock().model {
        Model::Event { value } => *value,
        _ => 0,
    }
}

/// Waits on the virtual clock until `ev` reaches `v` or `ms` virtual milliseconds pass.
pub fn wait_event(ev: &Arc<FakeObj>, v: u64, ms: u64) -> bool {
    let target = ev;
    let clock = &target.world.clock;
    let deadline = Deadline::Mono(
        clock
            .now_mono()
            .saturating_add(std::time::Duration::from_millis(ms)),
    );
    let mut g = target.state.lock();
    loop {
        let cur = match &g.model {
            Model::Event { value } => *value,
            _ => 0,
        };
        if cur >= v {
            return true;
        }
        if clock.wait_until(&target.cv, &mut g, deadline).timed_out() {
            let cur = match &g.model {
                Model::Event { value } => *value,
                _ => 0,
            };
            return cur >= v;
        }
    }
}

thread_local! {
    /// The detail of the death the platform's read of the command buffer whose completed handlers
    /// this thread runs dies with ([`World::complete_dying_read`]).
    static READ_DIES: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f`, the completed handlers of a command buffer whose read dies with `detail` where it is
/// `Some` ([`completion_read`]).
fn with_read_death<R>(detail: Option<String>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<String>);
    impl Drop for Restore {
        fn drop(&mut self) {
            READ_DIES.with(|d| *d.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(READ_DIES.with(|d| d.replace(detail)));
    f()
}

/// The platform's read of a command buffer as its completed handler runs: `info`, what the model
/// holds, or the death [`World::complete_dying_read`] set for it, at `commit`, the selector the
/// Vulkan platform dies at for a failure it reads there.
pub(crate) fn completion_read(info: CompletedInfo) -> CompletedInfo {
    if let Some(detail) = READ_DIES.with(|d| d.borrow().clone()) {
        crate::core::raise::Raise::platform("commit")
            .with_detail(detail)
            .fatal();
    }
    info
}

/// [`World::complete`]'s body. A buffer a command of it failed ([`CommandBufferModel::failed`])
/// and completed with no error ends with that one, its status an error.
pub fn complete_obj(
    cb: &Arc<FakeObj>,
    status: CommandBufferStatus,
    error: Option<NsErrorText>,
    on: CompleteOn,
) {
    // The stand-ins' writes land before anything can learn of the completion: its status, its
    // events, its waiters and its completed handlers; none where it ends in an error.
    let (stand_ins, ends_completed) = {
        let mut s = cb.state.lock();
        let Model::CommandBuffer(m) = &mut s.model else {
            return;
        };
        let fails = m.failed.is_some() && error.is_none();
        (
            std::mem::take(&mut m.stand_ins),
            status == CommandBufferStatus::COMPLETED && !fails,
        )
    };
    if ends_completed {
        for pending in stand_ins {
            pending.run();
        }
    }
    let (handlers, signals, read_dies, gpu_times_ns, status, error) = {
        let mut s = cb.state.lock();
        let Model::CommandBuffer(m) = &mut s.model else {
            return;
        };
        let (status, error) = match (&m.failed, error) {
            (Some(failed), None) if status == CommandBufferStatus::COMPLETED => {
                (CommandBufferStatus::ERROR, Some(failed.clone()))
            }
            (_, error) => (status, error),
        };
        m.status = status;
        m.error = error.clone();
        // Before its handlers, as the Vulkan platform's runtime gives it back.
        drop(m.place.take());
        let mut handlers = std::mem::take(&mut m.seen);
        handlers.append(&mut m.handlers);
        (
            handlers,
            std::mem::take(&mut m.signal_on_complete),
            m.read_dies.take(),
            m.gpu_times_ns,
            status,
            error,
        )
    };
    for (ev, v) in &signals {
        signal_event(ev.obj(), *v);
    }
    cb.cv.notify_all();
    cb.world.note_completed(cb);
    let info = CompletedInfo {
        status,
        error,
        gpu_times_ns,
    };
    let (world, id) = (Arc::clone(&cb.world), cb.id);
    let run = move || {
        super::calllog::as_completion_thread(|| {
            with_read_death(read_dies, || {
                for h in handlers {
                    h(info.clone());
                }
            })
        });
        world.note_settled(id);
    };
    match on {
        CompleteOn::Caller => {
            let _env = crate::core::rt::BlockEnv::foreign();
            run()
        }
        CompleteOn::Thread | CompleteOn::Detached => {
            let slot = crate::core::testkit::capture::current_slot();
            let spawned = std::thread::Builder::new()
                .name("com.Metal.CompletionQueueDispatch".into())
                .spawn(move || crate::core::testkit::capture::with_slot(slot, run));
            if on == CompleteOn::Thread
                && let Ok(j) = spawned
            {
                let _ = j.join();
            }
        }
    }
}

/// `commit`'s model: its submission handlers run, then Scheduled at once, the scheduled signals
/// applied, the buffer listed for completion (or completed at once under auto-complete). While
/// submissions are held ([`World::hold_submissions`]) it is only listed for completion, and the
/// rest waits for [`World::release_submissions`].
pub fn commit_obj(cb: &Arc<FakeObj>) {
    if cb.world.release_at_commit.swap(false, Ordering::AcqRel) {
        cb.world.release_submissions();
    }
    if cb.world.holds_submission(cb) {
        cb.world.note_committed(cb);
        return;
    }
    submit_obj(cb);
    cb.world.note_committed(cb);
    if let Some(on) = cb.world.auto_complete() {
        complete_obj(cb, CommandBufferStatus::COMPLETED, None, on);
    }
}

/// The platform takes a committed buffer's work: its submission handlers run, then Scheduled, the
/// scheduled signals applied and its scheduled handlers run.
fn submit_obj(cb: &Arc<FakeObj>) {
    // Its submission handlers, before it reads `Scheduled`.
    let submission = {
        let mut s = cb.state.lock();
        let Model::CommandBuffer(m) = &mut s.model else {
            return;
        };
        std::mem::take(&mut m.submission)
    };
    for h in submission {
        h();
    }
    let (signals, scheduled) = {
        let mut s = cb.state.lock();
        let Model::CommandBuffer(m) = &mut s.model else {
            return;
        };
        m.status = CommandBufferStatus::SCHEDULED;
        (
            std::mem::take(&mut m.signal_on_schedule),
            std::mem::take(&mut m.scheduled),
        )
    };
    for (ev, v) in &signals {
        signal_event(ev.obj(), *v);
    }
    for h in scheduled {
        h();
    }
    cb.cv.notify_all();
}

/// Blocks (on the virtual clock's untimed wait) until the buffer's status reaches `at_least`.
pub fn wait_status(cb: &Arc<FakeObj>, at_least: CommandBufferStatus) {
    let mut g = cb.state.lock();
    loop {
        let st = match &g.model {
            Model::CommandBuffer(m) => m.status,
            _ => return,
        };
        if st.raw() >= at_least.raw() {
            return;
        }
        cb.world.clock.wait(&cb.cv, &mut g);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::num::ToU64;

    /// Handles count retains; erase and cast keep the object
    #[test]
    fn handle_counting() {
        let w = World::new();
        let b: Fk<kind::Buffer> = w.new_obj(Model::None);
        assert_eq!(b.retain_count(), 1);
        let b2 = b.clone_ref();
        assert_eq!(b.retain_count(), 2);
        assert_eq!(b2.id(), b.id());
        let e = b.erase();
        assert_eq!(b.retain_count(), 3);
        assert!(e.cast::<kind::Texture>().is_none());
        let back = e.cast::<kind::Buffer>().unwrap();
        assert_eq!(back.id(), b.id());
        drop((b2, e, back));
        assert_eq!(b.retain_count(), 1);
        assert_eq!(format!("{b:?}"), format!("MTLBuffer#{}", b.id().0));
    }

    /// Lookup by id and live lists follow object lifetime
    #[test]
    fn registry() {
        let w = World::new();
        let a: Fk<kind::Fence> = w.new_obj(Model::None);
        let id = a.id();
        assert_eq!(w.live("MTLFence"), vec![id]);
        assert_eq!(w.find(id).map(|h| h.id()), Some(id));
        drop(a);
        assert!(w.find(id).is_none());
        assert!(w.live("MTLFence").is_empty());
    }

    /// Resource indices: smallest free from 1, reservations skipped, forced honoured, freed with
    /// the object
    #[test]
    fn resource_indices() {
        let w = World::new();
        w.reserve_indices(Space::TEXTURE, &[2]);
        let a = w.alloc_index(Space::TEXTURE, None);
        let b = w.alloc_index(Space::TEXTURE, None);
        assert_eq!((a.index(), b.index()), (1, 3));
        let f = w.alloc_index(Space::TEXTURE, Some(9));
        assert_eq!(f.index(), 9);
        let s = w.alloc_index(Space::SAMPLER, None);
        assert_eq!(s.index(), 1);
        drop(a);
        assert_eq!(w.alloc_index(Space::TEXTURE, None).index(), 1);
        let used = w.indices_in_use(Space::TEXTURE);
        assert_eq!(used.len(), 2);
        assert!(used.contains(&3) && used.contains(&9));
    }

    /// GPU VAs are page granular from the fake's base
    #[test]
    fn gpu_vas() {
        let w = World::new();
        assert_eq!(w.alloc_gpu_va(1), GPU_VA_BASE);
        assert_eq!(w.alloc_gpu_va(PAGE_SIZE + 1), GPU_VA_BASE + PAGE_SIZE);
        assert_eq!(w.alloc_gpu_va(0), GPU_VA_BASE + 3 * PAGE_SIZE);
        assert!(w.next_unique() < w.next_unique());
    }

    /// Children are made once and replaced by set_child
    #[test]
    fn children() {
        let w = World::new();
        let icb: Fk<kind::Icb> = w.new_obj(Model::None);
        let c1: Fk<kind::IndirectRenderCommand> = icb.child("render", 0, || Model::None);
        let c2: Fk<kind::IndirectRenderCommand> = icb.child("render", 0, || Model::None);
        assert_eq!(c1.id(), c2.id());
        let other: Fk<kind::IndirectRenderCommand> = w.new_obj(Model::None);
        icb.set_child("render", 0, other.erase());
        assert_eq!(icb.get_child("render", 0).map(|h| h.id()), Some(other.id()));
        assert!(icb.get_child("x", 0).is_none());
    }

    /// A typed model reads as its default until the first write installs it; the texture
    /// descriptor's defaults
    #[test]
    fn typed_models() {
        use super::super::impls::descriptor::TextureDescriptorModel;
        let w = World::new();
        let d: Fk<kind::TextureDescriptor> = w.new_obj(Model::None);
        assert_eq!(d.desc(), TexDesc::default());
        assert!(matches!(d.state().model, Model::None));
        d.with_model_mut(|m: &mut TextureDescriptorModel| {
            m.desc.width = 64;
            m.desc.resource_options = 0x20;
            m.desc.resource_index = Some(7);
        });
        assert!(matches!(d.state().model, Model::TextureDescriptor(_)));
        let t = d.desc();
        assert_eq!(
            (t.width, t.storage_mode(), t.resource_index),
            (64, 2, Some(7))
        );
        assert_eq!(t.height, 1);
    }

    /// `on_new` runs once, on the next object of its kind as it is made, in the order added
    #[test]
    fn on_new_sets_the_next_object_of_its_kind() {
        let w = World::new();
        w.on_new::<kind::Texture>(|t| t.set_gpu_resource_id(5));
        w.on_new::<kind::Texture>(|t| t.set_gpu_resource_id(6));
        let texture =
            || -> Fk<kind::Texture> { w.new_obj(Model::Texture(TextureModel::default())) };
        let b: Fk<kind::Buffer> = w.new_obj(Model::Buffer(BufferModel::default()));
        let made = [texture(), texture(), texture()];
        assert_eq!(made.map(|t| t.gpu_resource_id_value()), [5, 6, 0]);
        assert_eq!(b.gpu_resource_id_value(), 0);
    }

    /// Commit, complete with handlers on the caller and on a thread, and the waits
    #[test]
    fn command_buffer_lifecycle() {
        let w = World::new();
        let cb: Fk<kind::CommandBuffer> =
            w.new_obj(Model::CommandBuffer(CommandBufferModel::default()));
        let ev: Fk<kind::SharedEvent> = w.new_obj(Model::Event { value: 0 });
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s2 = seen.clone();
        if let Model::CommandBuffer(m) = &mut cb.state().model {
            m.handlers.push(Box::new(move |i| {
                s2.lock()
                    .push((i.status, std::thread::current().name().map(str::to_owned)))
            }));
            m.signal_on_complete.push((ev.erase(), 5));
            m.signal_on_schedule.push((ev.erase(), 2));
        }
        commit_obj(cb.obj());
        assert_eq!(event_value(ev.obj()), 2);
        wait_status(cb.obj(), CommandBufferStatus::SCHEDULED);
        assert_eq!(w.committed(), vec![cb.id()]);
        assert!(w.complete(
            cb.id(),
            CommandBufferStatus::ERROR,
            None,
            CompleteOn::Thread
        ));
        assert_eq!(event_value(ev.obj()), 5);
        wait_status(cb.obj(), CommandBufferStatus::COMPLETED);
        assert_eq!(
            *seen.lock(),
            vec![(
                CommandBufferStatus::ERROR,
                Some("com.Metal.CompletionQueueDispatch".to_string())
            )]
        );
        assert!(w.committed().is_empty());
        assert!(!w.complete(
            ObjId(999),
            CommandBufferStatus::COMPLETED,
            None,
            CompleteOn::Caller
        ));
    }

    /// A committed buffer stays alive, and completable, after its last handle goes, until it
    /// completes (Metal's retain of an in-flight buffer)
    #[test]
    fn committed_buffers_live_until_completed() {
        let w = World::new();
        let cb: Fk<kind::CommandBuffer> =
            w.new_obj(Model::CommandBuffer(CommandBufferModel::default()));
        let id = cb.id();
        let weak = Arc::downgrade(cb.obj());
        commit_obj(cb.obj());
        drop(cb);
        assert!(weak.upgrade().is_some());
        assert_eq!(w.committed(), vec![id]);
        assert_eq!(w.complete_all(CompleteOn::Caller), 1);
        assert!(w.committed().is_empty());
        assert!(weak.upgrade().is_none());
    }

    /// Caller-mode handlers run owning no queue and marked ours, as on Metal's completion thread;
    /// the caller's mark is restored after
    #[test]
    fn caller_mode_handlers_run_as_foreign_thread() {
        use crate::core::rt::block_env::current_label;
        use crate::core::rt::is_our_thread;
        let w = World::new();
        let cb: Fk<kind::CommandBuffer> =
            w.new_obj(Model::CommandBuffer(CommandBufferModel::default()));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s2 = seen.clone();
        if let Model::CommandBuffer(m) = &mut cb.state().model {
            m.handlers.push(Box::new(move |_| {
                s2.lock().push((current_label(), is_our_thread()));
            }));
        }
        commit_obj(cb.obj());
        assert!(w.complete(
            cb.id(),
            CommandBufferStatus::COMPLETED,
            None,
            CompleteOn::Caller
        ));
        assert_eq!(*seen.lock(), vec![(None, true)]);
        assert!(!is_our_thread());
    }

    /// Auto-complete completes at commit
    #[test]
    fn auto_complete() {
        let w = World::new();
        w.set_auto_complete(Some(CompleteOn::Caller));
        assert_eq!(w.auto_complete(), Some(CompleteOn::Caller));
        let cb: Fk<kind::CommandBuffer> =
            w.new_obj(Model::CommandBuffer(CommandBufferModel::default()));
        commit_obj(cb.obj());
        let st = match &cb.state().model {
            Model::CommandBuffer(m) => m.status,
            _ => CommandBufferStatus(0),
        };
        assert_eq!(st, CommandBufferStatus::COMPLETED);
        assert_eq!(w.complete_all(CompleteOn::Caller), 0);
    }

    /// Event waits on virtual time
    #[test]
    fn event_waits() {
        let w = World::new();
        let ev: Fk<kind::SharedEvent> = w.new_obj(Model::Event { value: 0 });
        signal_event(ev.obj(), 3);
        assert_eq!(event_value(ev.obj()), 3);
        assert!(wait_event(ev.obj(), 3, 5000));
        let o = ev.obj().clone();
        let h = std::thread::Builder::new()
            .spawn(move || wait_event(&o, 4, 5000))
            .unwrap();
        assert!(
            w.clock
                .wait_for_waiters(1, std::time::Duration::from_secs(10))
        );
        w.clock.advance(std::time::Duration::from_millis(5000));
        assert!(!h.join().unwrap());
    }

    /// A buffer's deallocators run when it dies
    #[test]
    fn deallocators_run_at_death() {
        let w = World::new();
        let hits = Arc::new(Mutex::new(Vec::new()));
        let (h1, h2) = (hits.clone(), hits.clone());
        let b: Fk<kind::Buffer> = w.new_obj(Model::Buffer(BufferModel {
            contents: HostPtr::from_addr(0x1000),
            length: 16,
            deallocator: Some(Box::new(move || h1.lock().push(0))),
            desc_deallocator: Some(DescDeallocator(Box::new(move |p, n| {
                h2.lock().push(p.addr().to_u64() + n)
            }))),
            ..BufferModel::default()
        }));
        drop(b);
        assert_eq!(*hits.lock(), vec![0, 0x1010]);
    }

    /// The events of `w`'s log: object lifetimes.
    fn lifetimes(w: &World) -> Vec<Event> {
        w.log
            .events()
            .into_iter()
            .map(|r| r.event)
            .filter(|e| matches!(e, Event::Created { .. } | Event::Released { .. }))
            .collect()
    }

    fn released(obj: ObjId, class: &'static str, context: ReleaseContext) -> Event {
        Event::Released {
            obj,
            class,
            context,
        }
    }

    fn ctx(thread: ThreadClass) -> ReleaseContext {
        ReleaseContext { thread }
    }

    use super::super::calllog::ThreadClass;

    /// With events off a world records none; with them on, each object's creation and last release
    /// (not a handle's drop), with the release context of the releasing thread
    #[test]
    fn creation_and_last_release_are_recorded_with_their_context() {
        let w = World::new();
        let quiet: Fk<kind::Buffer> = w.new_obj(Model::None);
        drop(quiet);
        assert!(w.log.events().is_empty());

        w.log.record_events(true);
        let b: Fk<kind::Buffer> = w.new_obj(Model::None);
        let b2 = b.clone_ref();
        drop(b);
        assert_eq!(
            lifetimes(&w),
            vec![Event::Created {
                obj: b2.id(),
                class: "MTLBuffer"
            }]
        );
        let id = b2.id();
        drop(b2);
        assert_eq!(
            lifetimes(&w)[1..],
            [released(id, "MTLBuffer", ctx(ThreadClass::Other))]
        );
        // Recorded after no call: `at` is the next call's seq.
        let last = w
            .log
            .events()
            .into_iter()
            .rfind(|r| matches!(r.event, Event::Released { .. }))
            .unwrap();
        assert_eq!(last.at, w.log.mark());
        assert_eq!(
            last.thread_name,
            std::thread::current().name().map(str::to_owned)
        );
    }

    /// The release context carries the completion thread
    #[test]
    fn release_context_reads_the_thread() {
        let w = World::new();
        w.log.record_events(true);
        let mut want = Vec::new();

        // On the test's thread.
        let t: Fk<kind::Texture> = w.new_obj(Model::None);
        want.push(released(t.id(), "MTLTexture", ctx(ThreadClass::Other)));
        drop(t);

        // On the completion thread.
        let f: Fk<kind::Fence> = w.new_obj(Model::None);
        want.push(released(f.id(), "MTLFence", ctx(ThreadClass::Completion)));
        super::super::calllog::as_completion_thread(|| drop(f));

        // In a sync block of a queue, on the caller's thread.
        let p = super::super::platform::FakePlatform::new();
        let q = crate::core::rt::queue::SerialQueue::new(
            crate::core::platform::Platform::threads(&p),
            "test.events.sync",
        );
        let h: Fk<kind::Heap> = w.new_obj(Model::None);
        want.push(released(h.id(), "MTLHeap", ctx(ThreadClass::Other)));
        q.sync(move || drop(h));

        let got: Vec<Event> = lifetimes(&w)
            .into_iter()
            .filter(|e| matches!(e, Event::Released { .. }))
            .collect();
        assert_eq!(got, want);
    }

    /// A release in an async block runs on a dispatch worker; one on a thread core started runs on
    /// a Core thread
    #[test]
    fn release_context_names_worker_and_core_threads() {
        let p = super::super::platform::FakePlatform::new();
        let w = p.world().clone();
        p.record_events(true);
        let threads = crate::core::platform::Platform::threads(&p);
        let q = crate::core::rt::queue::SerialQueue::new(threads, "test.events.async");
        let a: Fk<kind::Buffer> = w.new_obj(Model::None);
        let a_id = a.id();
        let (tx, rx) = std::sync::mpsc::channel();
        let tx2 = tx.clone();
        q.exec_async(move || {
            drop(a);
            let _ = tx2.send(());
        });
        rx.recv().unwrap();
        let c: Fk<kind::Buffer> = w.new_obj(Model::None);
        let c_id = c.id();
        crate::core::rt::thread::spawn_named(
            threads,
            "test.events.thread",
            1 << 20,
            Box::new(()),
            move || {
                drop(c);
                let _ = tx.send(());
            },
        );
        rx.recv().unwrap();
        let recs: Vec<_> = p
            .events()
            .into_iter()
            .filter(|r| matches!(r.event, Event::Released { .. }))
            .collect();
        assert_eq!(recs.len(), 2);
        assert_eq!(
            recs[0].event,
            released(a_id, "MTLBuffer", ctx(ThreadClass::Worker))
        );
        assert_eq!(recs[0].thread_name, None);
        assert_eq!(
            recs[1].event,
            released(c_id, "MTLBuffer", ctx(ThreadClass::Core))
        );
        assert_eq!(recs[1].thread_name.as_deref(), Some("test.events.thread"));
        assert_ne!(recs[0].thread, recs[1].thread);
    }
}
