//! Platform trait: `GpuDevice`: MTLDevice selectors, SPI included, and the two Metal C SPI
//! functions that take a device.
//!
//! Conventions (architecture 4.2): zero-argument getters return `T` (a platform dies at the
//! send on a raise); every method with arguments and every creator returns `RaiseResult<T>`;
//! creators return `Option` because Metal can return nil whether or not core checks.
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
use super::types::{
    ArgumentLayout, NsErrorText, PixelFormatInfo, SizeAndAlign, TextureLevelInfo, TextureLevelQuery,
};
use super::values::{
    ArgumentDesc, BufferDesc, DepthStencilDesc, FullComputePipelineDesc,
    FullMeshRenderPipelineDesc, FullRenderPipelineDesc, HeapDesc, HeapMade, IcbDesc, NilCause,
    PagesInPlace, PagesPlane, RenderPipelineDesc, SamplerDesc,
};
use super::{Handle, Platform};
use crate::core::raise::{OnFault, RaiseResult};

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

thread_local! {
    /// Whether the platform relayed a gap at a creator this thread called inside the innermost
    /// [`relaying_gaps`] ([`note_relayed_gap`]).
    static RELAYED_GAP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Notes that the creator running on this thread answers nil, or an `NSError` where it has an
/// `error:` out-parameter, for a gap of the platform's own or of its device's, where Metal makes
/// the object: a platform over a translation runtime relays such a refusal and goes on (the
/// Vulkan platform's creators call it where they answer one, `rt_platform::unbuilt`'s
/// `refuse_create`, `rt_refused_create` and `refused_error_as` among them). The platform calls
/// it inside the creator, on the creator's thread; Metal's never does. Core reads it around the
/// creators whose nil Metal ends the process at, so it can fault the work instead
/// ([`relaying_gaps`]).
pub fn note_relayed_gap() {
    RELAYED_GAP.with(|r| r.set(true));
}

/// Runs `create`, a call to a platform creator on this thread, and says whether the platform
/// relayed a gap inside it ([`note_relayed_gap`]). A gap relayed inside it is also one of the
/// enclosing call's, where calls nest.
pub fn relaying_gaps<R>(create: impl FnOnce() -> R) -> (R, bool) {
    let outer = RELAYED_GAP.with(|r| r.replace(false));
    let made = create();
    let relayed = RELAYED_GAP.with(|r| r.replace(outer | r.get()));
    (made, relayed)
}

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

/// `id<MTLDevice>` (`id<MTLDeviceSPI>`).
pub trait GpuDevice<P: Platform>: Handle {
    /// sel: allowLibrariesFromOtherPlatforms SPI
    /// Side effect only; sent once per device, where no handler is live: a raise inside it dies
    /// at the send.
    fn allow_foreign_libraries(&self);
    /// sel: newArgumentEncoderWithArguments: — the layout of the encoder Metal makes of
    /// `arguments`, in their order: its `encodedLength`, its `alignment` and where each argument
    /// lands. Nothing is kept. `None` where Metal makes no encoder (nil, or a raise a handler
    /// catches: no arguments, a data type no argument has).
    fn argument_layout(&self, arguments: &[ArgumentDesc]) -> RaiseResult<Option<ArgumentLayout>>;
    /// sel: -[MTLFunction newArgumentEncoderWithBufferIndex:] — the layout of the encoder Metal
    /// makes of the argument buffer `function` takes at `buffer_index`, its nested argument
    /// buffers' layouts with it (`newArgumentEncoderForBufferAtIndex:`). Nothing is kept. `None`
    /// where Metal makes none (no argument buffer at the index).
    fn function_argument_layout(
        &self,
        function: &P::Function,
        buffer_index: u64,
    ) -> RaiseResult<Option<ArgumentLayout>>;
    /// sel: heapTextureSizeAndAlignWithDescriptor:
    /// The result reaches the guest (opcode 64, info 451/469).
    fn heap_texture_size_and_align(&self, desc: &P::TextureDescriptor)
    -> RaiseResult<SizeAndAlign>;
    /// sel: newBufferWithBytesNoCopy:length:options:deallocator: — (nil
    /// deallocator),. Wraps host memory with no copy: `bytes` is the pointer and the length, and
    /// its constructor's contract keeps it mapped until the platform runs `deallocator`, which may
    /// be well after the buffer went, or, with no deallocator, for the rest of the process.
    /// Reached both under a handler and with none: `on` says which this call is.
    fn new_buffer_over_host_memory(
        &self,
        on: OnFault,
        bytes: HostRange<'_>,
        options: u64,
        deallocator: Option<NoCopyDeallocator>,
    ) -> RaiseResult<Option<P::Buffer>>;
    /// sel: newBufferWithLength:options:
    /// nil means the resource is refused. Its bytes are zeros, as Metal's are, before any work
    /// of the platform's reads them: the graphics lane's device caches take them as made
    /// (`decode::surface_cache`, "Fill").
    /// Reached both under a handler and with none: `on` says which this call is.
    fn new_buffer_of_length(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
    ) -> RaiseResult<Option<P::Buffer>>;
    /// No Metal counterpart: a buffer as [`new_buffer_of_length`](GpuDevice::new_buffer_of_length)'s,
    /// the host's own, whose bytes its maker writes before anything reads them: the platform need
    /// not zero them. The graphics lane's staged copies of the IOSurface device caches stage
    /// through one (`decode::surface_cache`, "Staged copies"); nothing the guest names is made
    /// so. The default makes the buffer as `new_buffer_of_length` does. Reached both under a
    /// handler and with none: `on` says which this call is.
    fn new_scratch_buffer_of_length(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
    ) -> RaiseResult<Option<P::Buffer>> {
        self.new_buffer_of_length(on, length, options)
    }
    /// No Metal counterpart: a Private buffer as [`new_buffer_of_length`](GpuDevice::new_buffer_of_length)'s,
    /// the host's own, whose memory the platform may make only at its first use, as zeros
    /// ([`Buffer::make_memory`](super::resource::Buffer::make_memory)): the graphics lane's
    /// device caches in the per-shape form, whose bytes the guest's textures hold in images of
    /// their own, so that a cache no copy reaches holds no memory of it (`decode::surface_cache`,
    /// "Deferred memory"). Until then its length and options are its own, its contents NULL and
    /// its GPU address 0; nothing the guest names lies at that address. The default makes the
    /// buffer as `new_buffer_of_length` does. Reached both under a handler and with none: `on`
    /// says which this call is.
    fn new_deferred_buffer_of_length(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
    ) -> RaiseResult<Option<P::Buffer>> {
        self.new_buffer_of_length(on, length, options)
    }
    /// No Metal counterpart: a buffer as [`new_buffer_of_length`](GpuDevice::new_buffer_of_length)'s,
    /// in an allocation of its own whose memory another API imports
    /// ([`Buffer::export_memory`](super::resource::Buffer::export_memory)): the host's video
    /// writes its pictures into the IOSurface device caches so, on its own GPU work. `Ok(None)`
    /// where the platform makes none (the default, and a device that exports no buffer's memory),
    /// and the caller makes the buffer as any other. Where `aligned_byte` is given, that byte of
    /// the buffer lies on a multiple of 256 bytes of its memory, as
    /// [`new_buffer_of_length_padding_unobserved`](GpuDevice::new_buffer_of_length_padding_unobserved)'s
    /// does, its export's offset
    /// ([`ExportedMemory::offset`](super::resource::ExportedMemory::offset)) the buffer's first
    /// byte as for any. Reached both under a handler and with none: `on` says
    /// which this call is.
    fn new_exportable_buffer_of_length(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
        aligned_byte: Option<u64>,
    ) -> RaiseResult<Option<P::Buffer>> {
        let _ = (on, length, options, aligned_byte);
        Ok(None)
    }
    /// No Metal counterpart: a buffer as [`new_buffer_of_length`](GpuDevice::new_buffer_of_length)'s,
    /// that declares the bytes between the rows (and slices) of a texture over it unobserved: a
    /// texture whose rows lie with bytes of the buffer between them may hold those bytes in its
    /// memory, and change them, and so lies over the buffer's memory where the platform would
    /// otherwise make it a copy of its own. The graphics lane makes a device cache so where the
    /// kext gave its surface's layout, as its copies into the pages take the surface's texels
    /// alone (`decode::surface_cache`). Where `aligned_byte` is given, that byte of the
    /// buffer lies on a multiple of 256 bytes of its memory, so that a texture whose texels start
    /// there, or a multiple of 256 bytes past it, lies in its memory as one over its first byte
    /// does: for a cache whose surface's planes start off such a multiple, as CoreVideo's start
    /// 32 bytes into their surface. Its length and the answers of its own are
    /// `new_buffer_of_length`'s. The default, for a platform with neither declaration, makes the
    /// buffer as `new_buffer_of_length` does. Reached both under a handler and with none: `on`
    /// says which this call is.
    fn new_buffer_of_length_padding_unobserved(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
        aligned_byte: Option<u64>,
    ) -> RaiseResult<Option<P::Buffer>> {
        let _ = aligned_byte;
        self.new_buffer_of_length(on, length, options)
    }
    /// No Metal counterpart: a buffer as
    /// [`new_buffer_of_length_padding_unobserved`](GpuDevice::new_buffer_of_length_padding_unobserved)'s,
    /// whose memory the platform also exports as a dma-buf
    /// ([`Buffer::export_dma_buf`](super::resource::Buffer::export_dma_buf)): the host's video
    /// decodes its pictures into the IOSurface device caches so, its hardware writing the cache's
    /// memory. `Ok(None)` where the platform makes none (the default, and a device that exports no
    /// dma-buf of a buffer's memory), and the caller makes the buffer as before. Reached both under
    /// a handler and with none: `on` says which this call is.
    fn new_dma_buf_buffer_of_length_padding_unobserved(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
        aligned_byte: Option<u64>,
    ) -> RaiseResult<Option<P::Buffer>> {
        let _ = (on, length, options, aligned_byte);
        Ok(None)
    }
    /// No Metal counterpart: a buffer as
    /// [`new_exportable_buffer_of_length`](GpuDevice::new_exportable_buffer_of_length)'s, for
    /// `handle` [`SurfaceHandle::DmaBuf`](super::resource::SurfaceHandle::DmaBuf) as
    /// [`new_dma_buf_buffer_of_length_padding_unobserved`](GpuDevice::new_dma_buf_buffer_of_length_padding_unobserved)'s,
    /// whose memory the platform may make only at its first use, as a deferred buffer's
    /// ([`new_deferred_buffer_of_length`](GpuDevice::new_deferred_buffer_of_length)): the graphics
    /// lane's device caches for the host's video in the per-shape form, whose pictures land in a
    /// surface of their own as a rule, so that a cache whose buffer no decode and no copy reaches
    /// holds no memory of it (`decode::surface_cache`, "Deferred memory"). Its memory is zeros as
    /// the platform makes it, ahead of the platform's next work; another API's write ahead of
    /// that work is the caller's to order after zeros of its own. An export of it
    /// ([`Buffer::export_memory`](super::resource::Buffer::export_memory),
    /// [`Buffer::export_dma_buf`](super::resource::Buffer::export_dma_buf)) makes it where it is
    /// not made. Where the platform refuses the export as it makes the memory, the memory is made
    /// as a deferred buffer's, counted, and the buffer exports nothing. Until then its length and
    /// options are its own, its contents NULL and its GPU address 0. `Ok(None)` where the platform
    /// makes none, and the caller makes the buffer as any other. The default makes the buffer as
    /// the make for `handle` does, its memory at once. Reached both under a handler and with
    /// none: `on` says which this call is.
    fn new_deferred_exportable_buffer_of_length(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
        aligned_byte: Option<u64>,
        handle: super::resource::SurfaceHandle,
    ) -> RaiseResult<Option<P::Buffer>> {
        match handle {
            super::resource::SurfaceHandle::Opaque => {
                self.new_exportable_buffer_of_length(on, length, options, aligned_byte)
            }
            super::resource::SurfaceHandle::DmaBuf => self
                .new_dma_buf_buffer_of_length_padding_unobserved(on, length, options, aligned_byte),
        }
    }
    /// No Metal counterpart: a surface of `desc`'s planes, each a texture of the platform's,
    /// whose memory another API imports through `desc.handle`
    /// ([`ExportedSurface`](super::resource::ExportedSurface)): the host's video writes its
    /// pictures into the IOSurface device caches' plane images so. The memory's bytes are
    /// undefined. `Ok(None)` where the platform makes none (the default, and a device that
    /// exports no such memory or makes no such plane), and the caller keeps the planes in images
    /// of its own. Reached both under a handler and with none: `on` says which this call is.
    fn new_exported_surface(
        &self,
        on: OnFault,
        desc: &super::resource::SurfaceDesc<'_>,
    ) -> RaiseResult<Option<super::resource::ExportedSurface<P>>> {
        let _ = (on, desc);
        Ok(None)
    }
    /// No Metal counterpart: a surface of `planes`, each plane a texture of the platform's over
    /// the shared Direct3D 11 texture its handle names, which another API writes
    /// ([`ImportedSurface`](super::resource::ImportedSurface)). The host's video on Windows
    /// draws its pictures into the IOSurface device caches' plane images this way. The answer is
    /// `Ok(None)` where the platform makes none: the default, and a device that imports no such
    /// texture. The caller then keeps the planes in images of its own. Reached both under a
    /// handler and with none: `on` says which this call is.
    #[cfg(windows)]
    fn import_d3d11_surface(
        &self,
        on: OnFault,
        planes: &[super::resource::D3d11PlaneDesc<'_>],
    ) -> RaiseResult<Option<super::resource::ImportedSurface<P>>> {
        let _ = (on, planes);
        Ok(None)
    }
    /// sel: newCommandQueue
    /// Never nil-checked. No path reaches it under a handler: a raise inside it dies at the send.
    fn new_command_queue(&self) -> Option<P::CommandQueue>;
    /// No Metal counterpart: a queue as [`new_command_queue`](GpuDevice::new_command_queue)'s,
    /// which shares the GPU queue it submits to with no other command queue for its life, where the
    /// platform would otherwise share one between command queues, lest another queue's long command
    /// buffer hold theirs back. Made so: WindowServer's in the graphics lane
    /// (`RGFX_QUEUE_UNSHARED`), so that no other process's work queues on the GPU ahead of its
    /// frames; and the host's own: a graphics display's window sink's, whose draws are on a
    /// present's path; the IOSurface device caches' transfer queue, whose fills
    /// a present of a surface and a frame drawn from a cache wait for, and those caches' rounds'
    /// queue, on which the later rounds of a copy out longer than the two pieces it circulates go,
    /// each once the host has moved the round before it out of its piece, both with a count
    /// ([`new_command_queue_unshared_with_max_command_buffer_count`](GpuDevice::new_command_queue_unshared_with_max_command_buffer_count));
    /// and the decoder's release
    /// queue, which signals a closed context's plain events, so that no command buffer of the
    /// guest's, nor one waiting on another GPU queue, holds it up. A platform that shares no GPU
    /// queue between command queues answers `new_command_queue`'s queue. Never nil-checked; a raise
    /// inside it dies at the call, as one inside `newCommandQueue` does.
    fn new_command_queue_unshared(&self) -> Option<P::CommandQueue>;
    /// sel: newCommandQueueWithMaxCommandBufferCount:
    /// A queue that holds `max_command_buffer_count` command buffers made and not completed, where
    /// [`new_command_queue`](GpuDevice::new_command_queue)'s holds
    /// [`METAL_MAX_COMMAND_BUFFER_COUNT`]: its `commandBuffer` waits while it holds that many. Nil
    /// where the platform refuses the count, as the Vulkan platform's runtime refuses 0. Made so:
    /// each of the guest's queues, which holds the count the guest's queue holds and room for the
    /// host's own command buffers on it besides, and the IOSurface device caches' read-back queue,
    /// of a count no make reaches, as it is made under their lock. Never nil-checked; a raise
    /// inside it dies at the call, as one inside `newCommandQueue` does.
    fn new_command_queue_with_max_command_buffer_count(
        &self,
        max_command_buffer_count: u32,
    ) -> Option<P::CommandQueue>;
    /// No Metal counterpart: a queue as
    /// [`new_command_queue_unshared`](GpuDevice::new_command_queue_unshared)'s, which holds
    /// `max_command_buffer_count` command buffers as
    /// [`new_command_queue_with_max_command_buffer_count`](GpuDevice::new_command_queue_with_max_command_buffer_count)'s
    /// does. Made so: WindowServer's in the graphics lane (`RGFX_QUEUE_UNSHARED`), and the
    /// IOSurface device caches' transfer and rounds' queues, of a count no make reaches. Never
    /// nil-checked; a raise inside it dies at the call.
    fn new_command_queue_unshared_with_max_command_buffer_count(
        &self,
        max_command_buffer_count: u32,
    ) -> Option<P::CommandQueue>;
    /// No Metal counterpart: how many times the platform recovered the device's GPU so far, its
    /// lost device made again behind the same device object (the Vulkan platform's runtime makes
    /// a new `VkDevice`, `device-recovered`). The textures, pipelines and pooled buffers made
    /// before a recovery do not carry the host's own work on: the host makes those it keeps for
    /// its own draws (a display's ramps, tables and pipelines) again once this changes. A
    /// `Private` buffer's contents are lost (it reads zero), but a `Private` one made for
    /// another API's import (`Self::new_exportable_buffer_of_length`,
    /// `Self::new_dma_buf_buffer_of_length_padding_unobserved`) is carried over its own memory,
    /// which that API's imports reach still, and keeps what the memory holds; one the runtime
    /// cannot carry so (an opaque descriptor's dedicated allocation) is refused where used. 0,
    /// never changing, on a platform whose device is not recovered (the default).
    fn recoveries(&self) -> u64 {
        0
    }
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
    /// No Metal counterpart: whether the device copies between its buffers and the guest's RAM
    /// by the RAM's host addresses ([`BlitEncoder::copy_from_guest_ram`],
    /// [`BlitEncoder::copy_to_guest_ram`]), so a copy of guest pages needs no view of them.
    /// False where the platform has no such copy; where true, a copy may still be refused, and
    /// the caller copies another way.
    ///
    /// [`BlitEncoder::copy_from_guest_ram`]: super::blit::BlitEncoder::copy_from_guest_ram
    /// [`BlitEncoder::copy_to_guest_ram`]: super::blit::BlitEncoder::copy_to_guest_ram
    fn copies_guest_ram(&self) -> bool;
    /// No Metal counterpart: whether textures over an IOSurface's own pages, which `pages`, a
    /// no-copy buffer of this device over all of them from the surface's first byte, lies over,
    /// its planes laid out as `planes` gives, lie in place in those pages for every access a
    /// texture over the surface may take (sampled or read, rendered, written by a shader), as the
    /// platform makes a texture over such a buffer; where one would be the platform's copy of
    /// them instead (a shadow) that a texture over a device cache of the surface would not be,
    /// why. Yes too where such a texture would be a shadow over any memory, a cache's included.
    /// Asked only of a device whose GPU shares the CPU's memory, where the graphics lane gives a
    /// surface a device cache only where its textures cannot lie in place. The default is yes.
    fn surface_pages_in_place(&self, pages: &P::Buffer, planes: &[PagesPlane]) -> PagesInPlace {
        let _ = (pages, planes);
        PagesInPlace::Yes
    }
    /// No Metal counterpart: why textures over an IOSurface's own pages, laid out as `planes`
    /// from a page's first byte, would lie in place over no buffer of them this device makes,
    /// asked before any is made: whatever the platform imports them as,
    /// [`Self::surface_pages_in_place`] would answer no over a buffer over a view of them.
    /// `pages` are the surface's pages as host addresses in the host's mapping of the guest's RAM,
    /// in the surface's order, as runs: what a view of them would map. `None` where that answer
    /// may be other than no, and so is asked over the view. Asked only of a device whose GPU
    /// shares the CPU's memory, as that is. The default is `None`.
    fn surface_pages_never_in_place(
        &self,
        planes: &[PagesPlane],
        pages: &[std::ops::Range<u64>],
    ) -> Option<String> {
        let _ = (planes, pages);
        None
    }
    /// No Metal counterpart: why textures over a fresh IOSurface's pages, `length` bytes laid out
    /// as `planes` from a page's first byte, would lie in place over no buffer of them this device
    /// makes, whatever pages the surface comes to have, asked before it has any: as
    /// [`Self::surface_pages_never_in_place`] answers over pages each of which is a piece of its
    /// own, as a fresh surface's pages come in the guest. `None` where textures over some such
    /// pages may lie in place. Asked only of a device whose GPU shares the CPU's memory, as that
    /// is. The default is `None`.
    fn fresh_surface_never_in_place(&self, planes: &[PagesPlane], length: u64) -> Option<String> {
        let _ = (planes, length);
        None
    }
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
    /// No Metal counterpart: the bytes apart the device's own linear 2D images of one level lay
    /// `rows` rows of `row_bytes` bytes of texels each, as the platform answers, where it lays
    /// them alike for every format a buffer backs whose texel size divides `row_bytes`: a texture
    /// over a buffer of the device's own memory whose rows lie that far apart is the device's
    /// image over the buffer, not a copy of its own. Where Metal makes no texture over a buffer
    /// with rows that far apart (a pitch off its linear alignment), that pitch rounded up to the
    /// device's line of memory and to Metal's alignment, at which rows to their pitch fill whole
    /// lines and the texture lies over the buffer's memory at that pitch. `None` where two such
    /// formats' images lay them apart otherwise, the device makes no linear image of any of them,
    /// or the platform does not know. The default is `None`.
    fn linear_rows_pitch(&self, row_bytes: u64, rows: u64) -> Option<u64> {
        let _ = (row_bytes, rows);
        None
    }
    /// sel: newComputePipelineStateWithFunction:error:
    /// The function may be nil (a library with no such function); core asserts on nil in the
    /// service. No path reaches it under a handler: a raise inside it dies at the send.
    fn new_compute_pipeline_state_for_function(
        &self,
        compute_function: Option<&P::Function>,
    ) -> Result<Option<P::ComputePipeline>, NsErrorText>;
    /// sel: newLibraryWithSource:options:error:
    /// The library of our own shaders: the display's present functions and the XR10 blit
    /// kernels, from the Metal Shading Language the platform embeds. It is compiled once per
    /// Metal device, and each call answers a new reference to it; `Err` is the compiler's
    /// `NSError`. No path reaches it under a handler: a raise inside it dies at the send.
    fn new_shader_library(&self) -> Result<Option<P::Library>, NsErrorText>;
    /// sel: newEvent
    /// Reached both under a handler and with none: `on` says which this call is.
    fn new_event(&self, on: OnFault) -> RaiseResult<Option<P::Event>>;
    /// sel: newFence
    fn new_fence(&self) -> RaiseResult<Option<P::Fence>>;
    /// sel: newLibraryWithData:error: — `data` becomes a
    /// `dispatch_data_t`; `Err` is the `NSError`, whose description core logs.
    fn new_library(&self, data: &[u8]) -> RaiseResult<Result<Option<P::Library>, NsErrorText>>;
    /// sel: newDynamicLibrary:error:
    /// `library` as a dynamic library; `Err` is the `NSError` of a library Metal refuses as one
    /// (one of another type, of no install name, or whose code reads a function constant).
    fn new_dynamic_library(
        &self,
        library: &P::Library,
    ) -> RaiseResult<Result<Option<P::DynamicLibrary>, NsErrorText>>;
    /// sel: newRasterizationRateMapWithDescriptor:
    /// aborts: the third layer on the suite's host (render_ratemap_three_layers).
    fn new_rate_map(&self, descriptor: &P::RateMapDescriptor) -> RaiseResult<Option<P::RateMap>>;
    /// sel: newSharedEvent — No path reaches it under a handler: a raise inside it dies at the
    /// send.
    fn new_shared_event(&self) -> Option<P::SharedEvent>;
    /// sel: newSharedTextureWithDescriptor:
    fn new_shared_texture(
        &self,
        descriptor: &P::TextureDescriptor,
    ) -> RaiseResult<Option<P::Texture>>;
    /// sel: newSharedTextureWithHandle:withResourceIndex: SPI
    /// The index is the guest's placement word, unverified.
    fn open_shared_texture(
        &self,
        handle: Option<&P::SharedTextureHandle>,
        resource_index: u64,
    ) -> RaiseResult<Option<P::Texture>>;
    /// sel: newTextureWithDescriptor:
    /// Reached both under a handler and with none: `on` says which this call is.
    fn new_texture(
        &self,
        on: OnFault,
        descriptor: &P::TextureDescriptor,
    ) -> RaiseResult<Option<P::Texture>>;
    /// No Metal counterpart: [`new_texture`](GpuDevice::new_texture), with what a nil was for
    /// ([`NilCause`]). The default answers every nil as [`NilCause::Other`].
    fn new_texture_or_cause(
        &self,
        on: OnFault,
        descriptor: &P::TextureDescriptor,
    ) -> RaiseResult<Result<P::Texture, NilCause>> {
        Ok(self.new_texture(on, descriptor)?.ok_or(NilCause::Other))
    }
    /// sel: reserveResourceIndicesForResourceType:indices:indexCount: SPI
    /// (types 0, 1 and 5). `indexCount` is `indices.len()`.
    fn reserve_resource_indices(&self, resource_type: u64, indices: &[u64]) -> RaiseResult<()>;
    /// C SPI `MTLPixelFormatGetInfoForDevice(device, format)`
    /// 0x38 bytes, copied out whole.
    fn pixel_format_info(&self, format: u64) -> PixelFormatInfo;
    /// C SPI `MTLGetTextureLevelInfoForDeviceWithOptions(device, …)`
    /// 0x68 bytes.
    fn texture_level_info(&self, q: &TextureLevelQuery) -> TextureLevelInfo;

    // Capabilities and creators from values.
    /// The device's capabilities: read in full on the first call for this device, then shared.
    fn caps(&self) -> Arc<DeviceCaps>;
    /// The device's identity and the capability answers beyond [`caps`](GpuDevice::caps): every
    /// family and feature set of the SDK, and the identity and capability getters. Read on each
    /// call; only the graphics lane asks it, once per device.
    fn identity_caps(&self) -> IdentityCaps;
    /// Whether the device makes render pipelines with the private state Apple's OpenGL renderer
    /// sets ([`FullRenderPipelineDesc::private_state`]): on the Vulkan platform, always. The
    /// graphics lane offers `PRIVATE_RENDER_STATE` where it does.
    fn takes_private_render_state(&self) -> bool;
    /// The bytes of the GPU's own memory the process may hold, as the platform answers at the
    /// call: Metal's `recommendedMaxWorkingSetSize`; on the Vulkan platform the budget of the
    /// device-local heaps (`VK_EXT_memory_budget`) where the device has the extension, else their
    /// size. The graphics lane's deferred surfaces take a quarter of it, read once at its device's
    /// start.
    fn own_memory_budget(&self) -> u64;
    /// The bytes of the GPU's memory heaps, every one of them summed, as the platform answers: on
    /// the Vulkan platform their sizes, not their budgets, whatever memory lies under each. The
    /// graphics lane sizes the guest's Shared pool's range of guest physical addresses from it,
    /// once at its device's start.
    fn memory_heaps_total(&self) -> u64;
    /// Whether the device makes compute pipelines of OpenCL mode
    /// ([`FullComputePipelineDesc::open_cl_mode`]): on the Vulkan platform, whose runtime links
    /// such a kernel as Metal does. The graphics lane offers `OPENCL_MODE` where it does.
    fn makes_opencl_mode_pipelines(&self) -> bool;
    /// The bytes that decide the platform's answers to a pipeline create of an unchanged
    /// descriptor and unchanged functions: the identity the graphics lane keeps its pipeline
    /// answers from one run of the host to the next under (`RGFX_FEATURE_PIPELINE_ANSWERS`), so
    /// an answer kept under them is the one the platform gives such a create again. On the
    /// Vulkan platform the runtime's translation profile's fingerprint, its semantics, artifact
    /// and runtime versions, and the driver's version. `None` where the platform gives none: the
    /// lane then keeps no answer past the device's life. The default gives none.
    fn pipeline_answers_identity(&self) -> Option<Vec<u8>> {
        None
    }
    /// sel: newBufferWithDescriptor: SPI — from a private `MTLBufferDescriptor` made from
    /// `desc`.
    fn new_buffer(&self, desc: BufferDesc<'_>) -> RaiseResult<Option<P::Buffer>>;
    /// No Metal counterpart: [`new_buffer`](GpuDevice::new_buffer), with what a nil was for
    /// ([`NilCause`]). The default answers every nil as [`NilCause::Other`].
    fn new_buffer_or_cause(
        &self,
        desc: BufferDesc<'_>,
    ) -> RaiseResult<Result<P::Buffer, NilCause>> {
        Ok(self.new_buffer(desc)?.ok_or(NilCause::Other))
    }
    /// sel: newHeapWithDescriptor: — from a heap descriptor made from `desc`, and that
    /// descriptor's `resourceOptions` read after the creation.
    fn new_heap(&self, desc: &HeapDesc) -> RaiseResult<HeapMade<P>>;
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
    ) -> RaiseResult<HeapMade<P>>;
    /// sel: newSamplerStateWithDescriptor: — from a sampler descriptor made from `desc`.
    fn new_sampler_state(&self, desc: &SamplerDesc) -> RaiseResult<Option<P::SamplerState>>;
    /// sel: newDepthStencilStateWithDescriptor: — from a depth-stencil descriptor made from
    /// `desc`.
    fn new_depth_stencil_state(
        &self,
        desc: &DepthStencilDesc,
    ) -> RaiseResult<Option<P::DepthStencilState>>;
    /// sel: newIndirectCommandBufferWithDescriptor:maxCommandCount:options: — from an ICB
    /// descriptor made from `desc`.
    fn new_indirect_command_buffer(
        &self,
        desc: &IcbDesc,
        max_count: u64,
        options: u64,
    ) -> RaiseResult<Option<P::Icb>>;
    /// No Metal counterpart: the bytes the commands of an indirect command buffer of `desc` and
    /// `max_count` take in a Private block of the host's, for the host to have it made in one, its
    /// first byte the block's: with the block's GPU address as the create's number
    /// ([`Number::Place`](super::made_again::Number::Place)). `None` where the platform makes no
    /// such buffer or places none, whose memory is then its own.
    fn indirect_command_buffer_length(&self, _desc: &IcbDesc, _max_count: u64) -> Option<u64> {
        None
    }
    /// sel: newRenderPipelineStateWithDescriptor:error: — from a render pipeline descriptor
    /// made from `desc` (a raise from its colour attachment lookup comes first). No path reaches
    /// it under a handler: either raise dies at its send.
    fn new_render_pipeline_state(
        &self,
        desc: &RenderPipelineDesc<'_, P>,
    ) -> Result<Option<P::RenderPipeline>, NsErrorText>;
    /// sel: newRenderPipelineStateWithDescriptor:error: — from a render pipeline descriptor made
    /// from the whole value `desc`, the graphics lane's. A raise inside it, and a refusal Metal
    /// answers with no `NSError`, die at the send: the lane calls it inside its refusal scope.
    fn new_render_pipeline_state_full(
        &self,
        desc: &FullRenderPipelineDesc<'_, P>,
    ) -> Result<Option<P::RenderPipeline>, NsErrorText>;
    /// sel: newRenderPipelineStateWithMeshDescriptor:options:reflection:error: — from a mesh
    /// render pipeline descriptor made from the whole value `desc`, the graphics lane's, with no
    /// options and a nil reflection. A raise inside it, and a refusal Metal answers with no
    /// `NSError`, die at the send: the lane calls it inside its refusal scope. A platform whose
    /// device makes no mesh pipeline answers the `NSError` Metal would.
    fn new_mesh_render_pipeline_state_full(
        &self,
        desc: &FullMeshRenderPipelineDesc<'_, P>,
    ) -> Result<Option<P::RenderPipeline>, NsErrorText>;
    /// sel: newComputePipelineStateWithDescriptor:options:reflection:error: — from a compute
    /// pipeline descriptor made from the whole value `desc`, the graphics lane's, with no options
    /// and a nil reflection. A raise inside it, and a refusal Metal answers with no `NSError`, die
    /// at the send: the lane calls it inside its refusal scope.
    fn new_compute_pipeline_state_full(
        &self,
        desc: &FullComputePipelineDesc<'_, P>,
    ) -> Result<Option<P::ComputePipeline>, NsErrorText>;

    /// Waits, at most `within`, until the GPU has completed everything submitted to this device,
    /// its writes to host memory done, stopping nothing. False where work is still under way then
    /// (a command buffer that waits for an event the guest has not signalled among it), or where
    /// the device is lost. True at once on a platform whose work ends as it is submitted.
    fn wait_idle(&self, _within: std::time::Duration) -> bool {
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
    fn write_standalone_buffer(&self, _buffer: &P::Buffer, _data: &[u8]) -> bool {
        false
    }
}
