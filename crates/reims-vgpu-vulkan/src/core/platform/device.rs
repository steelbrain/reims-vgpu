//! Platform trait: `GpuDevice`: MTLDevice selectors, SPI included, and the two Metal C SPI
//! functions that take a device.
//!
//! Conventions (architecture 4.2): a platform dies at a send Metal raises at, but
//! `heap_texture_size_and_align`'s, whose raise is answered; creators return `Option` because
//! Metal can return nil whether or not core checks.
//!
//! Creators and encoders hand Metal much of what the guest sends as it is, so Metal's own
//! validation, or the driver, ends the process at the op whose input breaks Metal's rules: a
//! pipeline made from a nil or invalid function or with an unspecialized function constant, a
//! texture descriptor Metal refuses, a second encoder over an open one, an encoder open at the
//! commit, a nil indirect buffer. A method whose input can do so
//! says it on an `aborts:` line.

use std::sync::Arc;

use super::caps::{DeviceCaps, IdentityCaps};
use super::host_range::HostRange;
use super::icb::{KeptCommands, LiveStates};
use super::types::{ArgumentLayout, NsErrorText, PixelFormatInfo, SizeAndAlign};
use super::values::{
    ArgumentDesc, BufferDesc, DepthStencilDesc, FullComputePipelineDesc,
    FullMeshRenderPipelineDesc, FullRenderPipelineDesc, HeapDesc, HeapMade, IcbDesc, NilCause,
    RenderPipelineDesc, SamplerDesc,
};
use super::{Handle, Platform};
use crate::core::raise::RaiseResult;

/// A deallocator Metal calls once when a no-copy buffer is freed (the
/// `newBufferWithBytesNoCopy:…deallocator:` block), and the one a heap over host memory takes
/// ([`GpuDevice::new_heap_over_host_memory`]): it runs once the platform no longer reads or
/// writes the bytes, which may be well after the object went (the Vulkan platform runs it from
/// rt's release of its import of them), so it holds what keeps them mapped. `None` is a nil block.
/// Where a buffer's or a heap's make answers nil, the platform drops its deallocator unrun before
/// the make returns, on the caller's thread, as Metal runs none for an object it does not make:
/// what it holds goes then, as had the make never been asked. Its captures are the host's holds
/// (the guest's own deallocator never reaches the host), so a caller hands it none whose drop
/// takes a lock the caller holds across the make.
pub type NoCopyDeallocator = Box<dyn FnOnce() + Send>;

/// How long a device's settle waits ([`GpuDevice::settle`]): while the command buffers it waits
/// for settle, one after another, each within `quiet` of the one before (or of the settle's
/// start), and `ceiling` at most in all. `notice` on, it tells its caller once how many are left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SettleBounds {
    /// The longest it waits with none of the command buffers it waits for settling.
    pub quiet: std::time::Duration,
    /// The longest it waits in all.
    pub ceiling: std::time::Duration,
    /// How long it waits before it tells its caller how many it still waits for, once.
    pub notice: std::time::Duration,
}

/// What a device's settle that ended waited for ([`GpuDevice::settle`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settled {
    /// How many command buffers it waited for.
    pub waited: usize,
    /// The longest it waited with none of them settling, the last stretch, to the settle's end,
    /// among them.
    pub quiet: std::time::Duration,
}

/// Metal's `maxCommandBufferCount` of a queue made by `newCommandQueue`: 64.
pub const METAL_MAX_COMMAND_BUFFER_COUNT: u32 = 64;

/// Who a texture, a texture view, a pipeline state or a command queue is made for, which every call
/// that makes one takes, so that none is made without saying it.
///
/// A shader that reads textures it finds in an argument buffer is compiled for the kinds of
/// textures it may find there: a two-plane or an sRGB-decoded one, among others, takes code of its
/// own. Metal's processes hold no textures in common, so what one program's shaders may find are
/// that program's textures alone, and a video wallpaper's or a browser's does not make a game's
/// shaders longer. The platform counts such textures by the program they were made for, and
/// compiles a state for those its own program has.
///
/// A texture two programs reach, as an IOSurface's, is a view of each program's own: the view's
/// maker is its owner, whoever made the memory under it.
pub enum Owner<'a, P: Platform> {
    /// A guest's context, one Metal process: what the guest asked for in it.
    Program(&'a P::Program),
    /// The host's own: the display's, the surface caches', the video's. Its shaders find no texture
    /// in an argument buffer, and no guest's shader finds one of its textures.
    Host,
    /// The device's own program, which a test's calls are of where they name no owner.
    #[cfg(any(test, feature = "testkit"))]
    Device,
}

impl<P: Platform> Clone for Owner<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: Platform> Copy for Owner<'_, P> {}

impl<P: Platform> std::fmt::Debug for Owner<'_, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Owner::Program(program) => write!(f, "program {:#x}", program.id().0),
            Owner::Host => f.write_str("the host"),
            #[cfg(any(test, feature = "testkit"))]
            Owner::Device => f.write_str("the device"),
        }
    }
}

/// `id<MTLDevice>` (`id<MTLDeviceSPI>`).
pub trait GpuDevice<P: Platform>: Handle {
    /// No Metal counterpart: a new program ([`Owner`]), which has made nothing yet. One is made for
    /// each of the guest's contexts, and dropped as the context closes; what was made for it
    /// outlives it.
    fn new_program(&self) -> P::Program;
    /// sel: newArgumentEncoderWithArguments: — the layout of the encoder Metal makes of
    /// `arguments`, in their order: its `encodedLength`, its `alignment` and where each argument
    /// lands. Nothing is kept. `None` where Metal makes no encoder (nil, or a raise a handler
    /// catches: no arguments, a data type no argument has).
    fn argument_layout(&self, arguments: &[ArgumentDesc]) -> Option<ArgumentLayout>;
    /// sel: -[MTLFunction newArgumentEncoderWithBufferIndex:] — the layout of the encoder Metal
    /// makes of the argument buffer `function` takes at `buffer_index`, its nested argument
    /// buffers' layouts with it (`newArgumentEncoderForBufferAtIndex:`). Nothing is kept. `None`
    /// where Metal makes none (no argument buffer at the index).
    fn function_argument_layout(
        &self,
        function: &P::Function,
        buffer_index: u64,
    ) -> Option<ArgumentLayout>;
    /// sel: heapTextureSizeAndAlignWithDescriptor:
    /// The result reaches the guest (opcode 64, info 451/469).
    fn heap_texture_size_and_align(&self, desc: &P::TextureDescriptor)
    -> RaiseResult<SizeAndAlign>;
    /// sel: newBufferWithBytesNoCopy:length:options:deallocator: — (nil
    /// deallocator),. Wraps host memory with no copy: `bytes` is the pointer and the length, and
    /// its constructor's contract keeps it mapped until the platform runs `deallocator`, which may
    /// be well after the buffer went, or, with no deallocator, for the rest of the process.
    fn new_buffer_over_host_memory(
        &self,
        bytes: HostRange<'_>,
        options: u64,
        deallocator: Option<NoCopyDeallocator>,
    ) -> Option<P::Buffer>;
    /// sel: newBufferWithLength:options:
    /// nil means the resource is refused. Its bytes are zeros, as Metal's are, before any work
    /// of the platform's reads them: the graphics lane's device caches take them as made
    /// (`decode::surface_cache`, "Fill").
    fn new_buffer_of_length(&self, length: u64, options: u64) -> Option<P::Buffer>;
    /// No Metal counterpart: the texture
    /// [`new_tiled_texture`](super::resource::Buffer::new_tiled_texture) makes over a Shared buffer
    /// over `pages`, with no such buffer: the pages are mapped and read as each take of their bytes
    /// runs, and let go of after it. `None` where the platform makes none of the descriptor or
    /// layout so (the default), nothing made or counted: the caller makes the buffer, whose texture
    /// answers as it does.
    fn new_tiled_texture_over_pages_for(
        &self,
        by: Owner<'_, P>,
        descriptor: &P::TextureDescriptor,
        pages: &Arc<super::resource::HostPages>,
        offset: u64,
        bytes_per_row: u64,
    ) -> Option<P::Texture> {
        let _ = (by, descriptor, pages, offset, bytes_per_row);
        None
    }
    /// [`Self::new_tiled_texture_over_pages_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_tiled_texture_over_pages(
        &self,
        descriptor: &P::TextureDescriptor,
        pages: &Arc<super::resource::HostPages>,
        offset: u64,
        bytes_per_row: u64,
    ) -> Option<P::Texture> {
        self.new_tiled_texture_over_pages_for(
            Owner::Device,
            descriptor,
            pages,
            offset,
            bytes_per_row,
        )
    }
    /// No Metal counterpart: whether
    /// [`new_tiled_texture_over_pages`](GpuDevice::new_tiled_texture_over_pages) makes any now.
    /// Where not, the default, nothing is gained by leaving a small no-copy buffer unmade until it
    /// is used.
    fn tiles_over_pages(&self) -> bool {
        false
    }
    /// No Metal counterpart: a buffer as [`new_buffer_of_length`](GpuDevice::new_buffer_of_length)'s,
    /// the host's own, whose bytes its maker writes before anything reads them: the platform need
    /// not zero them. The graphics lane's staged copies of the IOSurface device caches stage
    /// through one (`decode::surface_cache`, "Staged copies"); nothing the guest names is made
    /// so. The default makes the buffer as `new_buffer_of_length` does.
    fn new_scratch_buffer_of_length(&self, length: u64, options: u64) -> Option<P::Buffer> {
        self.new_buffer_of_length(length, options)
    }
    /// No Metal counterpart: a Private buffer as [`new_buffer_of_length`](GpuDevice::new_buffer_of_length)'s,
    /// the host's own, whose memory the platform may make only at its first use, as zeros
    /// ([`Buffer::make_memory`](super::resource::Buffer::make_memory)): the graphics lane's
    /// device caches, whose bytes the guest's textures hold in images of
    /// their own, so that a cache no copy reaches holds no memory of it (`decode::surface_cache`,
    /// "Deferred memory"). Until then its length and options are its own, its contents NULL and
    /// its GPU address 0; nothing the guest names lies at that address. The default makes the
    /// buffer as `new_buffer_of_length` does.
    fn new_deferred_buffer_of_length(&self, length: u64, options: u64) -> Option<P::Buffer> {
        self.new_buffer_of_length(length, options)
    }
    /// No Metal counterpart: a buffer as [`new_buffer_of_length`](GpuDevice::new_buffer_of_length)'s,
    /// in an allocation of its own whose memory another API imports through `handle`
    /// ([`Buffer::export_memory`](super::resource::Buffer::export_memory) for an opaque one,
    /// [`Buffer::export_dma_buf`](super::resource::Buffer::export_dma_buf) for a dma-buf): the
    /// host's video writes its pictures into the IOSurface device caches so, on its own GPU work.
    /// `Ok(None)` where the platform makes none (the default, and a device that exports no
    /// buffer's memory so), and the caller makes the buffer as any other. Where `aligned_byte` is
    /// given, that byte of the buffer lies on a multiple of 256 bytes of its memory, its export's
    /// offset ([`ExportedMemory::offset`](super::resource::ExportedMemory::offset)) the buffer's
    /// first byte as for any.
    ///
    /// Where `deferred`, the platform may make the memory only at the buffer's first use, as a
    /// deferred buffer's
    /// ([`new_deferred_buffer_of_length`](GpuDevice::new_deferred_buffer_of_length)): the graphics
    /// lane's device caches for the host's video, whose pictures land in a
    /// surface of their own as a rule, so that a cache whose buffer no decode and no copy reaches
    /// holds no memory of it (`decode::surface_cache`, "Deferred memory"). Its memory is zeros as
    /// the platform makes it, ahead of the platform's next work; another API's write ahead of
    /// that work is the caller's to order after zeros of its own. An export of it makes it where
    /// it is not made. Where the platform refuses the export as it makes the memory, the memory is
    /// made as a deferred buffer's, counted, and the buffer exports nothing. Until then its length
    /// and options are its own, its contents NULL and its GPU address 0.
    fn new_exportable_buffer_of_length(
        &self,
        length: u64,
        options: u64,
        aligned_byte: Option<u64>,
        handle: super::resource::SurfaceHandle,
        deferred: bool,
    ) -> Option<P::Buffer> {
        let _ = (length, options, aligned_byte, handle, deferred);
        None
    }
    /// No Metal counterpart: a surface of `desc`'s planes, each a texture of the platform's,
    /// whose memory another API imports through `desc.handle`
    /// ([`ExportedSurface`](super::resource::ExportedSurface)): the host's video writes its
    /// pictures into the IOSurface device caches' plane images so. The memory's bytes are
    /// undefined. `Ok(None)` where the platform makes none (the default, and a device that
    /// exports no such memory or makes no such plane), and the caller keeps the planes in images
    /// of its own.
    fn new_exported_surface(
        &self,
        desc: &super::resource::SurfaceDesc<'_>,
    ) -> Option<super::resource::ExportedSurface<P>> {
        let _ = desc;
        None
    }
    /// No Metal counterpart: a surface of `planes`, each plane a texture of the platform's over
    /// the shared Direct3D 11 texture its handle names, which another API writes
    /// ([`ImportedSurface`](super::resource::ImportedSurface)). The host's video on Windows
    /// draws its pictures into the IOSurface device caches' plane images this way. The answer is
    /// `Ok(None)` where the platform makes none: the default, and a device that imports no such
    /// texture. The caller then keeps the planes in images of its own.
    #[cfg(windows)]
    fn import_d3d11_surface(
        &self,
        planes: &[super::resource::D3d11PlaneDesc<'_>],
    ) -> Option<super::resource::ImportedSurface<P>> {
        let _ = planes;
        None
    }
    /// sel: newCommandQueue
    /// Never nil-checked. No path reaches it under a handler: a raise inside it dies at the send.
    fn new_command_queue_for(&self, by: Owner<'_, P>) -> Option<P::CommandQueue>;
    /// [`Self::new_command_queue_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_command_queue(&self) -> Option<P::CommandQueue> {
        self.new_command_queue_for(Owner::Device)
    }
    /// sel: newCommandQueueWithMaxCommandBufferCount:
    /// A queue that holds `max_command_buffer_count` command buffers made and not completed, where
    /// [`new_command_queue`](GpuDevice::new_command_queue)'s holds
    /// [`METAL_MAX_COMMAND_BUFFER_COUNT`]: its `commandBuffer` waits while it holds that many. Nil
    /// where the platform refuses the count, as the Vulkan platform's runtime refuses 0. Made so:
    /// each of the guest's queues, which holds the count the guest's queue holds and room for the
    /// host's own command buffers on it besides, and the IOSurface device caches' own queues, of a
    /// count no make reaches, as they are made under the caches' lock. Never nil-checked; a raise
    /// inside it dies at the call, as one inside `newCommandQueue` does.
    fn new_command_queue_with_max_command_buffer_count_for(
        &self,
        by: Owner<'_, P>,
        max_command_buffer_count: u32,
    ) -> Option<P::CommandQueue>;
    /// [`Self::new_command_queue_with_max_command_buffer_count_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_command_queue_with_max_command_buffer_count(
        &self,
        max_command_buffer_count: u32,
    ) -> Option<P::CommandQueue> {
        self.new_command_queue_with_max_command_buffer_count_for(
            Owner::Device,
            max_command_buffer_count,
        )
    }
    /// No Metal counterpart: how many times the platform recovered the device's GPU so far, its
    /// lost device made again behind the same device object (a new `VkDevice` on Vulkan). The
    /// textures, pipelines and pooled buffers made before a recovery do not carry the host's own
    /// work on: the host makes those it keeps for its own draws (a display's ramps, tables and
    /// pipelines) again once this changes. A `Private` buffer's contents are lost (it reads zero),
    /// but a `Private` one made for another API's import (`Self::new_exportable_buffer_of_length`)
    /// is carried over its own memory, which that API's imports reach still, and keeps what the
    /// memory holds; one the runtime cannot carry so (an opaque descriptor's dedicated allocation)
    /// is refused where used. 0, never changing, on a platform whose device is not recovered (the
    /// default): on the Vulkan platform today, as metal2vulkan's runtime makes its `VkDevice` once
    /// and has no way to make it again behind the same objects after its loss. The callers' work
    /// once this changes is for a runtime that has.
    fn recoveries(&self) -> u64 {
        0
    }
    /// No Metal counterpart: whether the device's GPU is lost for good, so that no work of it runs
    /// any more and none made again behind it ([`Self::recoveries`]).
    fn is_lost(&self) -> bool;
    /// No Metal counterpart: the host's reset of the device begins, and waits for the work of the
    /// guest's that began before it (`reims-vgpu`'s graphics device's reset). The platform ends at
    /// once every wait of a call of the device's for a compile that runs outside the process (a
    /// stage's fill, [`stage`](super::stage)), cancels what runs it, and starts none until
    /// [`Self::reset_ends`]: a dispatch held on one is refused, so the reset waits for no compile.
    /// The control thread's reset and the host's settle at the reset each begin and end one, which
    /// may overlap: they nest. A command buffer made before a begin or an end whose completion
    /// comes after it writes nothing of the GPU's back into the guest's pages the platform copied
    /// (the rt platform's copies, "Not after a reset"). Nothing by default, where no call waits so
    /// and the platform copies no pages.
    fn reset_begins(&self) {}
    /// No Metal counterpart: a reset [`Self::reset_begins`] began has ended: once each begun has,
    /// a compile outside the process starts again where a call asks for one. Nothing by default.
    fn reset_ends(&self) {}
    /// No Metal counterpart: waits until every command buffer committed on the device before the
    /// call has completed and run all its completed handlers, or had its commit refused: so no
    /// work of theirs, on the GPU or in a handler (a copy of host pages merged back into its pages
    /// among them), writes memory after it returns. The set it waits for is fixed as it begins:
    /// command buffers committed after are not waited for. It waits while they settle, each
    /// within `bounds.quiet` of the one before or of its start, and `bounds.ceiling` at most in
    /// all; `bounds.notice` on, it calls `waiting` once with how many are left. How many it waited
    /// for, and the longest it waited with none settling; else `Err` saying which bound it passed,
    /// how many had not settled, and what the oldest of those is. The host's reset of the device
    /// waits so (`reims-vgpu`'s graphics device's reset).
    fn settle(
        &self,
        bounds: SettleBounds,
        waiting: &mut dyn FnMut(usize),
    ) -> Result<Settled, String>;
    /// No Metal counterpart: the bytes the device aligns the offset and rows of a linear BGRA8
    /// image to, to make one over host pages in place there, as the platform answers; 0 where it
    /// does not. The graphics lane has the guest align its surfaces' rows and plane offsets to
    /// it, on a GPU of any memory. The default is 0.
    fn linear_row_alignment(&self) -> u64 {
        0
    }
    /// No Metal counterpart: whether the host's GPU is an integrated one, as the platform
    /// answers: on the Vulkan platform, whether its driver reports the physical device's type as
    /// `INTEGRATED_GPU`, and no for every other type (discrete, virtual, CPU, other). The graphics
    /// lane tells the guest in the device info (`integrated`), which nothing in the guest reads.
    /// The default is no.
    fn is_integrated(&self) -> bool {
        false
    }
    /// sel: newComputePipelineStateWithFunction:error:
    /// The function may be nil (a library with no such function); core asserts on nil in the
    /// service. No path reaches it under a handler: a raise inside it dies at the send.
    fn new_compute_pipeline_state_for_function_for(
        &self,
        by: Owner<'_, P>,
        compute_function: Option<&P::Function>,
    ) -> Result<Option<P::ComputePipeline>, NsErrorText>;
    /// [`Self::new_compute_pipeline_state_for_function_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_compute_pipeline_state_for_function(
        &self,
        compute_function: Option<&P::Function>,
    ) -> Result<Option<P::ComputePipeline>, NsErrorText> {
        self.new_compute_pipeline_state_for_function_for(Owner::Device, compute_function)
    }
    /// sel: newLibraryWithSource:options:error:
    /// The library of our own shaders: the display's present functions and the XR10 blit
    /// kernels, from the Metal Shading Language the platform embeds. It is compiled once per
    /// Metal device, and each call answers a new reference to it; `Err` is the compiler's
    /// `NSError`. No path reaches it under a handler: a raise inside it dies at the send.
    fn new_shader_library(&self) -> Result<Option<P::Library>, NsErrorText>;
    /// sel: newEvent
    fn new_event(&self) -> Option<P::Event>;
    /// sel: newFence
    fn new_fence(&self) -> Option<P::Fence>;
    /// sel: newLibraryWithData:error: — `data` becomes a
    /// `dispatch_data_t`; `Err` is the `NSError`, whose description core logs.
    fn new_library(&self, data: &[u8]) -> Result<Option<P::Library>, NsErrorText>;
    /// sel: newDynamicLibrary:error:
    /// `library` as a dynamic library; `Err` is the `NSError` of a library Metal refuses as one
    /// (one of another type, of no install name, or whose code reads a function constant).
    fn new_dynamic_library(
        &self,
        library: &P::Library,
    ) -> Result<Option<P::DynamicLibrary>, NsErrorText>;
    /// sel: newRasterizationRateMapWithDescriptor:
    /// aborts: the third layer on the suite's host (render_ratemap_three_layers).
    fn new_rate_map(&self, descriptor: &P::RateMapDescriptor) -> Option<P::RateMap>;
    /// sel: newSharedEvent — No path reaches it under a handler: a raise inside it dies at the
    /// send.
    fn new_shared_event(&self) -> Option<P::SharedEvent>;
    /// sel: newTextureWithDescriptor:
    fn new_texture_for(
        &self,
        by: Owner<'_, P>,
        descriptor: &P::TextureDescriptor,
    ) -> Option<P::Texture>;
    /// [`Self::new_texture_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_texture(&self, descriptor: &P::TextureDescriptor) -> Option<P::Texture> {
        self.new_texture_for(Owner::Device, descriptor)
    }
    /// No Metal counterpart: [`new_texture`](GpuDevice::new_texture), with what a nil was for
    /// ([`NilCause`]). The default answers every nil as [`NilCause::Other`].
    fn new_texture_or_cause_for(
        &self,
        by: Owner<'_, P>,
        descriptor: &P::TextureDescriptor,
    ) -> Result<P::Texture, NilCause> {
        self.new_texture_for(by, descriptor).ok_or(NilCause::Other)
    }
    /// [`Self::new_texture_or_cause_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_texture_or_cause(
        &self,
        descriptor: &P::TextureDescriptor,
    ) -> Result<P::Texture, NilCause> {
        self.new_texture_or_cause_for(Owner::Device, descriptor)
    }
    /// sel: reserveResourceIndicesForResourceType:indices:indexCount: SPI
    /// (types 0, 1 and 5). `indexCount` is `indices.len()`.
    fn reserve_resource_indices(&self, resource_type: u64, indices: &[u64]);
    /// C SPI `MTLPixelFormatGetInfoForDevice(device, format)`
    /// 0x38 bytes, copied out whole.
    fn pixel_format_info(&self, format: u64) -> PixelFormatInfo;

    // Capabilities and creators from values.
    /// The device's capabilities: read in full on the first call for this device, then shared.
    fn caps(&self) -> Arc<DeviceCaps>;
    /// The device's identity and the capability answers beyond [`caps`](GpuDevice::caps): every
    /// family and feature set of the SDK, and the identity and capability getters. Read on each
    /// call; only the graphics lane asks it, once per device.
    fn identity_caps(&self) -> IdentityCaps;
    /// Whether the device makes render pipelines with the private state Apple's OpenGL renderer
    /// sets ([`RenderFields::private_state`](super::values::RenderFields::private_state)): on the
    /// Vulkan platform, always. The graphics lane offers `PRIVATE_RENDER_STATE` where it does.
    fn takes_private_render_state(&self) -> bool;
    /// The bytes of the GPU's own memory the process may hold, as the platform answers at the
    /// call: Metal's `recommendedMaxWorkingSetSize`; on the Vulkan platform the budget of the
    /// device-local heaps (`VK_EXT_memory_budget`) where the device has the extension, else their
    /// size. The graphics lane's deferred surfaces take a quarter of it, read once at its device's
    /// start, and its surfaces' caches a share of it, read again while the device runs.
    fn own_memory_budget(&self) -> u64;
    /// The bytes of the GPU's memory heaps, every one of them summed, as the platform answers: on
    /// the Vulkan platform their sizes, not their budgets, whatever memory lies under each. The
    /// graphics lane sizes the guest's Shared pool's range of guest physical addresses from it,
    /// once at its device's start.
    fn memory_heaps_total(&self) -> u64;
    /// Whether the device makes compute pipelines of OpenCL mode
    /// ([`ComputeFields::open_cl_mode`](super::values::ComputeFields::open_cl_mode)): on the
    /// Vulkan platform, whose runtime links such a kernel as Metal does. The graphics lane offers
    /// `OPENCL_MODE` where it does.
    fn makes_opencl_mode_pipelines(&self) -> bool;
    /// sel: newBufferWithDescriptor: SPI — from a private `MTLBufferDescriptor` made from
    /// `desc`.
    fn new_buffer(&self, desc: BufferDesc<'_>) -> Option<P::Buffer>;
    /// No Metal counterpart: [`new_buffer`](GpuDevice::new_buffer), with what a nil was for
    /// ([`NilCause`]). The default answers every nil as [`NilCause::Other`].
    fn new_buffer_or_cause(&self, desc: BufferDesc<'_>) -> Result<P::Buffer, NilCause> {
        self.new_buffer(desc).ok_or(NilCause::Other)
    }
    /// sel: newHeapWithDescriptor: — from a heap descriptor made from `desc`.
    fn new_heap(&self, desc: &HeapDesc) -> HeapMade<P>;
    /// sel: newHeapWithDescriptor: over `bytes` in place — a Shared heap of `desc` with `bytes`
    /// as its memory, zero-copy, as Metal makes one over one address range (`setAddressRanges:`
    /// SPI): a resource placed at an offset lies in `bytes` from that offset, and the CPU's and
    /// the GPU's writes there are each other's. `bytes` starts on a page and covers the heap's
    /// size rounded up to Metal's 16 KiB page, and its constructor's contract keeps it mapped
    /// until the platform runs `deallocator`, once it reads and writes them no more: as the heap
    /// goes, or later, where its import of their pages outlives the heap (the Vulkan platform's).
    /// With no deallocator, `bytes` stays mapped for the rest of the process. Nil where the
    /// platform makes no heap over it, as for `new_heap`, `deallocator` then dropped unrun.
    fn new_heap_over_host_memory(
        &self,
        bytes: HostRange<'_>,
        desc: &HeapDesc,
        deallocator: Option<NoCopyDeallocator>,
    ) -> HeapMade<P>;
    /// sel: newSamplerStateWithDescriptor: — from a sampler descriptor made from `desc`.
    fn new_sampler_state_for(
        &self,
        by: Owner<'_, P>,
        desc: &SamplerDesc,
    ) -> Option<P::SamplerState>;
    /// [`Self::new_sampler_state_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_sampler_state(&self, desc: &SamplerDesc) -> Option<P::SamplerState> {
        self.new_sampler_state_for(Owner::Device, desc)
    }
    /// sel: newDepthStencilStateWithDescriptor: — from a depth-stencil descriptor made from
    /// `desc`.
    fn new_depth_stencil_state(&self, desc: &DepthStencilDesc) -> Option<P::DepthStencilState>;
    /// sel: newIndirectCommandBufferWithDescriptor:maxCommandCount:options: — from an ICB
    /// descriptor made from `desc`.
    fn new_indirect_command_buffer(
        &self,
        desc: &IcbDesc,
        max_count: u64,
        options: u64,
    ) -> Option<P::Icb>;
    /// No Metal counterpart: the bytes the commands of an indirect command buffer of `desc` and
    /// `max_count` take in a Private block of the host's, for the host to have it made in one, its
    /// first byte the block's: with the block's GPU address as the create's number
    /// ([`Number::Place`](super::made_again::Number::Place)). `None` where the platform makes no
    /// such buffer or places none, whose memory is then its own.
    fn indirect_command_buffer_length(&self, _desc: &IcbDesc, _max_count: u64) -> Option<u64> {
        None
    }
    /// No Metal counterpart: what the CPU set of `icb`'s commands that the bytes of its block
    /// don't hold, in runs of commands alike, in their order, those it set nothing of left out: for
    /// a save of a device whose GPU work is done. `live` answers the guest's live pipeline states.
    /// Err, in words for the VM's user: why it can't be saved, a command that sets a state the
    /// guest let go of among the reasons.
    fn kept_commands(
        &self,
        _icb: &P::Icb,
        _live: &LiveStates<'_, P>,
    ) -> Result<Vec<KeptCommands>, String> {
        Ok(Vec::new())
    }
    /// No Metal counterpart: sets `kept` of `icb`'s commands again, as
    /// [`kept_commands`](Self::kept_commands) read it of the buffer `icb` is made again of. The
    /// block's bytes come after it: until then each command draws nothing. Err: what the platform
    /// refused.
    fn keep_commands_again(
        &self,
        _icb: &P::Icb,
        _kept: &[KeptCommands],
        _live: &LiveStates<'_, P>,
    ) -> Result<(), String> {
        Ok(())
    }
    /// sel: newRenderPipelineStateWithDescriptor:error: — from a render pipeline descriptor
    /// made from `desc` (a raise from its colour attachment lookup comes first). No path reaches
    /// it under a handler: either raise dies at its send.
    fn new_render_pipeline_state_for(
        &self,
        by: Owner<'_, P>,
        desc: &RenderPipelineDesc<'_, P>,
    ) -> Result<Option<P::RenderPipeline>, NsErrorText>;
    /// [`Self::new_render_pipeline_state_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_render_pipeline_state(
        &self,
        desc: &RenderPipelineDesc<'_, P>,
    ) -> Result<Option<P::RenderPipeline>, NsErrorText> {
        self.new_render_pipeline_state_for(Owner::Device, desc)
    }
    /// sel: newRenderPipelineStateWithDescriptor:error: — from a render pipeline descriptor made
    /// from the whole value `desc`, the graphics lane's. A raise inside it, and a refusal Metal
    /// answers with no `NSError`, die at the send: the lane calls it inside its refusal scope.
    fn new_render_pipeline_state_full_for(
        &self,
        by: Owner<'_, P>,
        desc: &FullRenderPipelineDesc<'_, P>,
    ) -> Result<Option<P::RenderPipeline>, NsErrorText>;
    /// [`Self::new_render_pipeline_state_full_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_render_pipeline_state_full(
        &self,
        desc: &FullRenderPipelineDesc<'_, P>,
    ) -> Result<Option<P::RenderPipeline>, NsErrorText> {
        self.new_render_pipeline_state_full_for(Owner::Device, desc)
    }
    /// sel: newRenderPipelineStateWithMeshDescriptor:options:reflection:error: — from a mesh
    /// render pipeline descriptor made from the whole value `desc`, the graphics lane's, with no
    /// options and a nil reflection. A raise inside it, and a refusal Metal answers with no
    /// `NSError`, die at the send: the lane calls it inside its refusal scope. A platform whose
    /// device makes no mesh pipeline answers the `NSError` Metal would.
    fn new_mesh_render_pipeline_state_full_for(
        &self,
        by: Owner<'_, P>,
        desc: &FullMeshRenderPipelineDesc<'_, P>,
    ) -> Result<Option<P::RenderPipeline>, NsErrorText>;
    /// [`Self::new_mesh_render_pipeline_state_full_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_mesh_render_pipeline_state_full(
        &self,
        desc: &FullMeshRenderPipelineDesc<'_, P>,
    ) -> Result<Option<P::RenderPipeline>, NsErrorText> {
        self.new_mesh_render_pipeline_state_full_for(Owner::Device, desc)
    }
    /// sel: newComputePipelineStateWithDescriptor:options:reflection:error: — from a compute
    /// pipeline descriptor made from the whole value `desc`, the graphics lane's, with no options
    /// and a nil reflection. A raise inside it, and a refusal Metal answers with no `NSError`, die
    /// at the send: the lane calls it inside its refusal scope.
    fn new_compute_pipeline_state_full_for(
        &self,
        by: Owner<'_, P>,
        desc: &FullComputePipelineDesc<'_, P>,
    ) -> Result<Option<P::ComputePipeline>, NsErrorText>;
    /// [`Self::new_compute_pipeline_state_full_for`] by [`Owner::Device`], a test's.
    #[cfg(any(test, feature = "testkit"))]
    fn new_compute_pipeline_state_full(
        &self,
        desc: &FullComputePipelineDesc<'_, P>,
    ) -> Result<Option<P::ComputePipeline>, NsErrorText> {
        self.new_compute_pipeline_state_full_for(Owner::Device, desc)
    }

    /// Waits, at most `within`, until the GPU has completed everything submitted to this device,
    /// its writes to host memory done, stopping nothing. False where work is still under way then
    /// (a command buffer that waits for an event the guest has not signalled among it), or where
    /// the device is lost. True at once on a platform whose work ends as it is submitted.
    #[must_use]
    fn wait_idle(&self, _within: std::time::Duration) -> bool {
        true
    }

    /// No Metal counterpart: waits, at most `within`, until the platform has the Shared memory ready
    /// that it makes ahead of the next take, so that none of it is being made as the caller goes
    /// on: a driver may hold every submission for the whole of such a make. For a load of the VM,
    /// whose guest runs next. Whether it is ready: `false` where `within` went by first, and it may
    /// still be being made. Nothing to wait for on a platform that makes none ahead.
    fn wait_shared_ready(&self, _within: std::time::Duration) -> bool {
        true
    }

    /// Brings the GPU's copy of every live `Managed` buffer that has one up to what the first
    /// command buffer that names it would, the ranges the CPU said it changed
    /// (`didModifyRange:`) and what the GPU wrote to a texture over it, and waits for that: for a
    /// save that reads the copies' bytes with none of the GPU's work under way. Err: why one may
    /// lack some.
    fn settle_managed_copies(&self) -> Result<(), String>;

    /// Reads the current timeline value of a non-shared `MTLEvent` (0 if unsupported).
    fn event_signaled_value(&self, _event: &P::Event) -> u64 {
        0
    }

    /// Restores a non-shared `MTLEvent`'s timeline value across host process restart.
    #[must_use]
    fn event_restore_signaled_value(&self, _event: &P::Event, _value: u64) -> bool {
        true
    }

    /// Keeps the sampler indices `indices`, those a suspended guest's sampler states had, for the
    /// states made again at them ([`made_again`](super::made_again)): no other state takes one
    /// meanwhile, and each is any state's again once the state at it goes. False where one is
    /// held already, or is none of the platform's own.
    fn hold_sampler_indices(&self, _indices: &[u32]) -> bool {
        true
    }

    /// Keeps `numbers` for the pipeline states made again ([`made_again`](super::made_again)): a
    /// suspended guest's, each the `uniqueIdentifier` a state had and its `gpuResourceID`, which
    /// the guest's argument buffers hold and no other state takes. The state made at the first
    /// has the second. False where one of the second is taken, or is none of the platform's own.
    fn hold_pipeline_ids(&self, _numbers: &[(u64, u64)]) -> bool {
        true
    }

    /// The `uniqueIdentifier` the process's next pipeline state takes.
    fn next_unique_identifier(&self) -> u64 {
        0
    }

    /// Has the pipeline states made from now on take `uniqueIdentifier`s from `next` on, where
    /// they would take lower ones: those below are a suspended guest's.
    fn unique_identifiers_from(&self, _next: u64) {}

    /// Reads the contents of a standalone GPU buffer (Shared/Managed/Private) for snapshotting.
    /// Returns `Ok(None)` if the buffer has no backed contents or this platform does not support
    /// readback; returns `Err(...)` if a GPU transfer fails.
    fn read_standalone_buffer(&self, _buffer: &P::Buffer) -> Result<Option<Vec<u8>>, &'static str> {
        Ok(None)
    }

    /// Restores the contents of a standalone GPU buffer from snapshot bytes.
    #[must_use]
    fn write_standalone_buffer(&self, _buffer: &P::Buffer, _data: &[u8]) -> bool {
        false
    }
}
